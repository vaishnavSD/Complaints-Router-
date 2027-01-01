"""Compare the three standalone models and the real hybrid cascade.

The same labeled complaints are passed to every method. Evaluation does not
train models or alter thresholds. Only aggregate metrics are written to disk.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import platform
import random
import re
from statistics import mean
from time import perf_counter

from prompt import LABELS

METHODS = ("XGBoost", "BERT", "Qwen", "Hybrid")
REVIEW = -1
WARMUP = "Fictional complaint: my savings account deposit was not credited."
ALIASES = {label.casefold(): i for i, label in enumerate(LABELS)}
ALIASES.update({
    "bank account or service": 0,
    "credit card or prepaid card": 1,
    "credit reporting or other personal consumer reports": 2,
    "credit reporting, credit repair services, or other personal consumer reports": 2,
    "money transfer, virtual currency, or money service": 4,
    "money transfers": 4,
    "vehicle loan or lease": 7,
})


def label_id(value):
    value = str(value).strip()
    if value in map(str, range(len(LABELS))):
        return int(value)
    if value.casefold() in ALIASES:
        return ALIASES[value.casefold()]
    raise ValueError("Unrecognized or unsupported department label")


def _argmax(scores):
    return max(range(len(scores)), key=lambda i: scores[i])


def predict_method(router, name, text, limits):
    if name == "XGBoost":
        return _argmax(router.classic(text)), "XGBoost", None
    if name == "BERT":
        return _argmax(router.small(text)), "BERT", None
    if name == "Qwen":
        label = router.ensure_prompt().predict(text)
        return label, "Qwen", None if label >= 0 else "Unclear or unrelated"
    if name == "Hybrid":
        result = router.route(text, limits)
        label = LABELS.index(result["department"]) if result["department"] is not None else REVIEW
        if (result.get("reason") or "").startswith("LLM unavailable"):
            raise RuntimeError("Hybrid prompt unavailable")
        return label, result["stage"], result.get("reason")
    raise ValueError("Unknown method")


def measure_method(router, name, text, limits, expected=None):
    start = perf_counter()
    label, stage, reason = predict_method(router, name, text, limits)
    elapsed_ms = (perf_counter() - start) * 1000
    if not REVIEW <= label < len(LABELS):
        raise ValueError("Invalid prediction")
    return {
        "model": name, "label": int(label),
        "department": LABELS[label] if label >= 0 else None,
        "stage": stage, "reason": reason, "status": "routed" if label >= 0 else "review",
        "ms": elapsed_ms,
        "correct": (label == expected) if expected is not None else None,
    }


def compare_one(router, text, limits, expected=None):
    """Individual inference calls, including a fresh hybrid decision.

    Initialize Qwen outside the timing window. Report it as unavailable when
    its dependency/weight file is missing; do not substitute another model.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Complaint must be non-empty")
    if expected is not None:
        expected = label_id(expected)
    llm_error, initialization_ms = None, None
    if getattr(router, "llm", None) is None:
        start = perf_counter()
        try:
            router.ensure_prompt()
            initialization_ms = (perf_counter() - start) * 1000
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            llm_error = type(exc).__name__
    results = []
    for name in METHODS:
        try:
            if name == "Qwen" and llm_error:
                raise RuntimeError("Qwen unavailable: " + llm_error)
            results.append(measure_method(router, name, text, limits, expected))
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            results.append({"model": name, "label": None, "department": None,
                            "stage": None, "reason": "Model unavailable: " + type(exc).__name__,
                            "status": "unavailable", "ms": None, "correct": None})
    return {"results": results, "expected": LABELS[expected] if expected is not None else None,
            "qwen_initialization_ms": initialization_ms}


def percentile(values, fraction):
    ordered = sorted(values)
    i = (len(ordered) - 1) * fraction
    lo, hi = math.floor(i), math.ceil(i)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)


def summarize(name, truth, outcomes, rate):
    if not truth or len(truth) != len(outcomes):
        raise ValueError("Expected one outcome for every labeled complaint")
    predicted = [r["label"] for r in outcomes]
    times = [r["ms"] for r in outcomes]
    correct = sum(y == p for y, p in zip(truth, predicted))
    accepted = sum(p >= 0 for p in predicted)
    f1 = []
    for i in range(len(LABELS)):
        tp = sum(y == i and p == i for y, p in zip(truth, predicted))
        fp = sum(y != i and p == i for y, p in zip(truth, predicted))
        fn = sum(y == i and p != i for y, p in zip(truth, predicted))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    average = mean(times)
    return {
        "model": name, "n": len(truth), "correct": correct, "accuracy": correct / len(truth),
        "macro_f1": mean(f1), "mean_ms": average, "p95_ms": percentile(times, .95),
        "coverage": accepted / len(truth), "accepted_accuracy": correct / accepted if accepted else None,
        "reviews": len(truth) - accepted, "estimated_usd_each": average * rate / 3_600_000,
        "stage_counts": dict(Counter(r["stage"] for r in outcomes)),
        "department_f1": {label: score for label, score in zip(LABELS, f1)},
    }


def read_samples(path, manifest=None):
    """Accept a held-out CSV or filter a CFPB extract using the old test manifest.

    The manifest is read only; neither complaints nor IDs are returned in reports.
    """
    target = None
    if manifest:
        with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
            target = {r["id"].strip(): label_id(r["y"]) for r in csv.DictReader(f)
                      if r["split"] == "test"}
        if not target:
            raise ValueError("Manifest contains no test rows")
    samples, seen_ids, seen_text = [], set(), set()
    # Long complaint text can exceed the stdlib default CSV field size.
    csv.field_size_limit(10_000_000)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        text_key = next((k for k in ("text", "Consumer complaint narrative", "consumer_complaint_narrative") if k in fields), None)
        label_key = next((k for k in ("y", "department", "label", "Product", "product") if k in fields), None)
        id_key = next((k for k in ("id", "Complaint ID", "complaint_id") if k in fields), None)
        if not text_key or not label_key or (target is not None and not id_key):
            raise ValueError("CSV needs text and label columns (and complaint ID when using a manifest)")
        for row in reader:
            cid = (row.get(id_key) or "").strip() if id_key else ""
            if target is not None and cid not in target:
                continue
            text = re.sub(r"\s+", " ", row.get(text_key) or "").strip()
            if not text:
                raise ValueError("Evaluation contains an empty complaint")
            label = label_id(row.get(label_key, ""))
            if target is not None and label != target[cid]:
                raise ValueError("A test label differs from the original manifest")
            if (cid and cid in seen_ids) or text.casefold() in seen_text:
                raise ValueError("Duplicate complaint ID or narrative in evaluation data")
            if cid:
                seen_ids.add(cid)
            seen_text.add(text.casefold())
            samples.append((text, label))
    if target is not None and seen_ids != set(target):
        raise ValueError("CSV is missing one or more original held-out complaints")
    if not samples:
        raise ValueError("Empty evaluation sample")
    return samples


def run_benchmark(router, samples, limits, rate):
    # Model loading excluded. Warm each method once using fictional text.
    router.ensure_prompt()
    truth = [label for _, label in samples]
    summary = []
    for name in METHODS:
        predict_method(router, name, WARMUP, limits)
        outcomes = []
        for i, (text, _) in enumerate(samples, 1):
            outcomes.append(measure_method(router, name, text, limits))
            if i % 50 == 0 or i == len(samples):
                print(f"{name}: {i}/{len(samples)}", flush=True)
        summary.append(summarize(name, truth, outcomes, rate))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Independent labeled test CSV or CFPB CSV")
    parser.add_argument("--split-manifest", help="Original split CSV (id,y,split); evaluates only test IDs")
    parser.add_argument("--confirm-held-out", action="store_true",
                        help="Confirm supplied CSV is independent of training and threshold tuning")
    parser.add_argument("--limit", type=int, help="Optional seeded subsample size (omit for all test rows)")
    parser.add_argument("--usd-per-hour", type=float, default=1.0,
                        help="Illustrative machine rate in USD/hour; default 1.00")
    parser.add_argument("--out", default="private/benchmark.json")
    args = parser.parse_args()
    if not args.split_manifest and not args.confirm_held_out:
        parser.error("Supply --split-manifest or --confirm-held-out for an independent test CSV")
    if not math.isfinite(args.usd_per_hour) or args.usd_per_hour < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Cost rate must be nonnegative; limit must be positive")
    samples = read_samples(args.csv, args.split_manifest)
    if args.limit is not None and args.limit < len(samples):
        samples = random.Random(42).sample(samples, args.limit)
    if len({label for _, label in samples}) != len(LABELS):
        parser.error("A fair eight-department benchmark needs examples of every department")
    from route import Router
    limits = json.loads(Path("models/thresholds.json").read_text())
    router = Router()
    results = run_benchmark(router, samples, limits, args.usd_per_hour)
    report = {
        "kind": "new", "n": len(samples), "mode": "direct independent model calls",
        "dataset_basis": "original manifest test IDs" if args.split_manifest else "user-confirmed independent test CSV",
        "system": platform.platform(), "thresholds": limits,
        "label_support": dict(Counter(LABELS[label] for _, label in samples)),
        "usd_per_hour": args.usd_per_hour,
        "timing_note": "Warm single-complaint inference; model loading excluded. Hybrid calls the actual cascade.",
        "cost_note": "Illustrative compute cost; excludes training, startup, review and operating overhead.",
        "results": results,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write only aggregate data; preserve previous report if a model fails mid-run.
    tmp = output.with_suffix(output.suffix + ".part")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(output)
    fields = ["model", "n", "correct", "accuracy", "macro_f1", "mean_ms", "p95_ms",
              "coverage", "accepted_accuracy", "reviews", "estimated_usd_each"]
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print("\nModel      Accuracy    Macro F1      Mean ms       P95 ms     Coverage    USD/complaint")
    for r in results:
        print(f"{r['model']:10} {r['accuracy']:8.2%} {r['macro_f1']:11.3f} {r['mean_ms']:12.3f}"
              f" {r['p95_ms']:12.3f} {r['coverage']:11.2%} {r['estimated_usd_each']:15.9f}")
    print("Aggregate report:", output)


if __name__ == "__main__":
    main()
