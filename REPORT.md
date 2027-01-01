# Bank Complaint Router - Project Report

## Summary

This local demonstration routes a complaint to one of eight approximate financial-product queues or recommends human review. It runs XGBoost and fine-tuned BERT locally, then uses a constrained Qwen prompt only when the earlier classifiers do not meet their thresholds. It does not create tickets, forward complaints, or persist an operator review queue.

## Held-out benchmark

The following results are from the project's saved predictions on 450 held-out examples. Accuracy and Macro F1 were independently recomputed from those predictions.

| Model | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| TF-IDF + XGBoost | 345/450 | 76.7% | 0.719 |
| Two-layer BERT | 327/450 | 72.7% | 0.713 |
| Qwen 1.5B prompt | 72/450 | 16.0% | 0.163 |
| Hybrid cascade | 316/450 | 70.2% | 0.733 |

The hybrid made 394 automated decisions (87.6% coverage). Accuracy among those decisions was 80.2%; the remaining 56 examples were referred for review and counted as incorrect in the overall accuracy. The hybrid had the highest Macro F1, while XGBoost had the highest overall accuracy. Qwen's standalone result was poor.

## Method and limitations

The benchmark used one stratified split of 3,000 complaints from a single public-data shard, with 450 examples in the test set. The test set is not included in this demo package, so the benchmark cannot be freshly reproduced from the remaining files. The thresholds were selected on validation data. The labels approximate product departments, and some classes have little test support.

These are research results from one sample, not evidence of production performance or statistical superiority. Similar complaints may occur across splits; the data does not represent every bank, future complaints, or unrelated products. Model outputs are not calibrated probabilities, and agreement does not guarantee correctness. Keep human review available and validate on independent, time-separated data before operational use.

The application binds to loopback, uses local models, and does not store complaint text. See [README.md](README.md) for setup, routing behavior, and test commands.
