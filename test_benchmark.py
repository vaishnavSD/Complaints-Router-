"""Fast comparison/benchmark tests without dependency or model downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import csv

from benchmark import compare_one, read_samples, run_benchmark, summarize, METHODS
from prompt import LABELS


class FakePrompt:
    def predict(self, text):
        return int(text[-1]) if text[-1].isdigit() else 0


class FakeRouter:
    def __init__(self):
        self.llm = None
        self.calls = []

    def ensure_prompt(self):
        if self.llm is None:
            self.llm = FakePrompt()
        return self.llm

    def classic(self, text):
        self.calls.append("classic")
        label = int(text[-1]) if text[-1].isdigit() else 0
        return [1.0 if i == label else 0.0 for i in range(8)]

    def small(self, text):
        self.calls.append("small")
        return self.classic(text)

    def route(self, text, limits):
        self.calls.append("hybrid")
        p = self.classic(text)
        return {"department": LABELS[p.index(max(p))], "stage": "XGBoost", "reason": None}


class BenchmarkTests(unittest.TestCase):
    def test_live_comparison_all_models_and_independent_hybrid(self):
        router = FakeRouter()
        r = compare_one(router, "Fictional complaint 3", [.96, .62], 3)
        self.assertEqual([v["model"] for v in r["results"]], list(METHODS))
        self.assertTrue(all(v["correct"] for v in r["results"]))
        self.assertTrue(all(v["ms"] >= 0 for v in r["results"]))
        self.assertEqual(router.calls.count("hybrid"), 1)
        self.assertEqual(router.calls.count("classic"), 3)

    def test_missing_llm_preserves_other_models(self):
        class NoLLM(FakeRouter):
            def ensure_prompt(self):
                raise FileNotFoundError("missing")
        r = compare_one(NoLLM(), "Fictional complaint 1", [.96, .62], 1)
        self.assertEqual(r["results"][2]["status"], "unavailable")
        self.assertIsNone(r["results"][2]["ms"])
        self.assertTrue(r["results"][3]["correct"])

    def test_reviews_penalize_accuracy_and_recall(self):
        labels = list(range(8))
        outcomes = [{"label": i if i != 7 else -1, "ms": 10, "stage": "Review" if i == 7 else "BERT"}
                    for i in labels]
        s = summarize("Hybrid", labels, outcomes, 3.6)
        self.assertEqual(s["accuracy"], .875)
        self.assertEqual(s["macro_f1"], .875)
        self.assertEqual(s["coverage"], .875)
        self.assertEqual(s["accepted_accuracy"], 1)
        self.assertAlmostEqual(s["estimated_usd_each"], .00001)
        self.assertEqual(s["reviews"], 1)

    def test_csv_with_original_manifest(self):
        with TemporaryDirectory() as d:
            src, split = Path(d) / "complaints.csv", Path(d) / "split.csv"
            with src.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Complaint ID", "Consumer complaint narrative", "Product"])
                w.writerow(["10", "Fictional example checking fee", "Checking or savings account"])
                w.writerow(["20", "Fictional report error", "Credit reporting or other personal consumer reports"])
                w.writerow(["30", "Fictional training row", "Mortgage"])
            split.write_text("id,y,split\n10,0,test\n20,2,test\n30,5,train\n")
            samples = read_samples(src, split)
            self.assertEqual([label for _, label in samples], [0, 2])

    def test_all_methods_same_labeled_test_sample(self):
        router = FakeRouter()
        samples = [(f"Fictional test complaint {i}", i) for i in range(8)]
        results = run_benchmark(router, samples, [.96, .62], 1.0)
        self.assertEqual([r["model"] for r in results], list(METHODS))
        self.assertTrue(all(r["n"] == 8 and r["accuracy"] == 1 for r in results))

    def test_empty_complaint(self):
        with self.assertRaises(ValueError):
            compare_one(FakeRouter(), " ", [.96, .62])


if __name__ == "__main__":
    unittest.main()
