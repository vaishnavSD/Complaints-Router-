# Results on 450 held-out complaints

| Model | Correct out of 450 | Macro F1 | Mean ms | P95 ms | Estimated USD per 10,000 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + XGBoost | 345 | 0.719 | 0.84 | 1.22 | 0.00234 |
| Two-layer BERT | 327 | 0.713 | 3.63 | 5.71 | 0.01007 |
| Qwen 1.5B prompt | 72 | 0.163 | 1219.02 | 1567.64 | 3.38617 |
| Hybrid | 316 | 0.733 | 202.25 | 1287.80 | 0.56181 |

The cascade accepted 158 complaints at XGBoost (155 correct), 217 at BERT (149 correct), and 19 through Qwen agreement (12 correct). Qwen saw 75 cases and the remaining 56 needed review. That means 394 automated decisions with 80.2% accuracy and 87.6% coverage. Counting unresolved cases as misses yields 70.2% accuracy.

The hybrid approach had the highest observed Macro F1, improving credit reporting F1 from 0.345 to 0.512 versus XGBoost. Money transfer F1 fell from 0.712 to 0.594. This was a single split with just 13 student loan examples. The small overall difference does not establish statistical superiority.

XGBoost is the practical baseline for fast routing. The tested Qwen prompt performed poorly, particularly on student and vehicle loans. Its agreement gate still made seven errors in 19 accepted cases. Check prompt formatting, label bias and model size on a separate validation set before trusting this stage. Avoid automatic dispatch in a real bank without additional testing.

Hybrid time is a replay using measured stage timings, not direct server latency. Some CPU runs overlapped other processing. The USD 1/hour compute scenario excludes human review, training, idle capacity and startup. Read README.md for the exact protocol.
