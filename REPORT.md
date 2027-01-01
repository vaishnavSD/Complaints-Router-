# Bank Complaint Router — Model Comparison

## Research design

Classify spoken/written consumer-finance complaint narratives into eight product
queues. Compare TF-IDF + XGBoost, a fine-tuned two-layer BERT classifier, Qwen 1.5B
with constrained zero-shot prompting, and the confidence-based hybrid cascade.
The standalone models predict independently; the hybrid can defer a complaint
to human review. Its thresholds remain 0.96 (XGBoost) and 0.62 (BERT).

## Historical held-out benchmark

The following data were recovered and independently recalculated from the
[original saved predictions and timings](https://github.com/vaishnavSD/Complaints-Router-/blob/a0724455f158e20006055e59a997b5b549110f82/predictions.csv)
on the same 450 held-out examples. Only aggregated statistics are retained here.
No fresh full-model run was performed for this update.

| Model | Correct / 450 | Accuracy | Macro F1 | Mean ms | p95 ms | Estimated USD / 10,000 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + XGBoost | 345 | 76.7% | .719 | .84 | 1.22 | .00234 |
| Two-layer BERT | 327 | 72.7% | .713 | 3.63 | 5.71 | .01007 |
| Qwen 1.5B prompt | 72 | 16.0% | .163 | 1219.02 | 1567.64 | 3.38617 |
| Hybrid cascade | 316 | 70.2% | .733 | 202.25 | 1287.80 | .56181 |

The historical standalone latencies were measured; the hybrid latency was a
replay that added measured stage timings, not direct end-to-end inference. Some
CPU runs overlapped other processing. Cost estimates assume USD 1/hour
machine cost, excluding training, startup, review labor and operational overhead.

Hybrid made 394 automated decisions (87.6% coverage), of which 316 were correct
(80.2% accepted accuracy). The remaining 56 were referred to review and counted
as unresolved in the overall test accuracy. XGBoost was fastest and had the best
overall accuracy. Hybrid had the highest observed Macro F1, but its improvement
over XGBoost was only 0.0133 and does not establish statistical superiority.
Qwen performed poorly when deployed alone.

The new benchmark runner measures actual inference calls for all four methods,
including the real hybrid cascade, on a user-supplied independent labeled test
set. It reports fresh statistics in private/benchmark.json and
private/benchmark.csv. The browser displays these if available; otherwise it
shows the historical reference, clearly marked.

## Metric formulas

- Accuracy = correct predictions / all labeled complaints.
- Precision = TP / (TP + FP); recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall); Macro F1 = mean of
  per-department F1 across all eight departments.
- Mean time = sum of single-complaint inference times / number of complaints.
  p95 is the 95th percentile using linear interpolation.
- Estimated USD per complaint = mean milliseconds × hourly compute rate / 3,600,000.
- Coverage = automatically routed complaints / all complaints.
- Accepted accuracy = correct automatically routed / automatically routed.
  Referred-for-review complaints reduce overall accuracy and class recall.

## Business recommendation and limitations

Pilot XGBoost as a fast standalone comparator and consider a confidence-based
cascade only if additional independently measured performance justifies its
latency, complexity and reviewer cost. Keep uncertain cases in a human workflow.
The original evaluation used a single stratified sample of 3,000 complaints,
with 2,100 training, 450 validation and 450 test examples. Thresholds were selected
on validation data. This repository does not package the test narratives.
The labels approximate product departments, some classes have small support,
and similar complaints may occur in different splits. Model scores are not
calibrated and agreement does not guarantee correctness. Validate against
time-separated bank-specific complaints before automatic dispatch, monitor
drift and class-specific errors, enforce privacy controls and include review
costs in business decisions.

The application runs locally, performs no actual dispatch and does not store
complaint text. See [README.md](README.md) for setup and fresh evaluation.
