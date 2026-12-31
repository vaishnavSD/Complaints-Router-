# How a complaint reaches a department

A customer writes “My mortgage servicer paid property taxes twice from escrow.” The demo sends that text to the local server. The trained XGBoost classifier routed this example to Mortgage in the smoke test. It did not have to start the prompt model.

## Inference

```mermaid
flowchart TD
    A[Complaint] --> B{Operator requests review or blank text?}
    B -->|Yes| R[Human review]
    B -->|No| C[TF-IDF and XGBoost]
    C --> D{Score at least 0.96?}
    D -->|Yes| Q[Return product queue]
    D -->|No| E[Two-layer BERT]
    E --> F{Score at least 0.62?}
    F -->|Yes| Q
    F -->|No| G[Local Qwen prompt]
    G --> H{Valid choice matching either classifier?}
    H -->|Yes| Q
    H -->|No| R
```

The operator opens index.html through app.py. The server receives a JSON object at POST /route, validates the text and returns a department, deciding stage, optional reason and latency. Review is a recommendation only. A production system would need an authenticated ticket queue and an audit trail.

| ID | Product queue | Example issue |
|---|---|---|
| 0 | Checking or savings account | Missing deposit |
| 1 | Credit card | Late fee |
| 2 | Credit reporting | Wrong entry on a credit report |
| 3 | Debt collection | Repeated collection calls |
| 4 | Money transfer | Failed remittance |
| 5 | Mortgage | Incorrect escrow payment |
| 6 | Student loan | Education loan servicing |
| 7 | Vehicle loan | Car finance dispute |

## Training and evaluation

1. download.py retrieves the optional prompt model. With --train it also retrieves the public data shard and base BERT model.
2. train.py maps products to the IDs above and removes missing, short and duplicate narratives. It splits 3,000 examples into 2,100 training, 450 validation and 450 test cases. The classifier sees text only. The product is the answer used for supervision.
3. TF-IDF weights words and adjacent word pairs by frequency and rarity. XGBoost learns successive decision trees to improve classification. BERT learns how surrounding words change meaning. Its loss gives less frequent departments more weight. Epoch six had the strongest validation Macro F1.
4. evaluate.py selects thresholds using validation examples, then saves both classifiers’ test scores and timings. The thresholds are empirical decision rules. A score of 0.96 does not guarantee a 96% chance of a correct decision.
5. prompt.py uses a fixed zero-shot prompt and a one-digit response. It runs on all test rows for comparison. route.py calls it only when both earlier scores miss their thresholds.
6. evaluate.py --report joins the results by ID and replays the routing rules. It adds the latency of every stage used by each complaint. RESULTS.md describes the original run. Regenerate the CSVs after changing any model or gate.

## Interpreting the research

Macro F1 treats each department equally. For each department, F1 combines precision (how often a routing decision was right) and recall (how many true cases reached it). The mean of those eight values is Macro F1. Accuracy weights each complaint equally, so the 133 debt collection cases have more influence than the 13 student loan cases.

158 exited at XGBoost, 217 at BERT and 19 by Qwen agreement. Of those 394 decisions, 316 were correct. The other 56 cases needed a person. Thus automated accuracy was 316/394, overall correct resolution was 316/450 and automated coverage was 394/450.

The prompt chose Credit reporting for 301 of 450 cases even though only 20 belonged there. It never selected Student loan or Vehicle loan. Check label order, prompt format and alternative examples on validation data before testing a revised version on fresh cases. The observed improvement in Macro F1 does not establish a production advantage. Compare with XGBoost plus manual review at the same coverage, and include reviewer time and cost.

## Verification

Run `python -m unittest` for the policy cases and `python check_app.py` for a local HTTP smoke test. Neither command requires downloading Qwen. See README.md for setup and rerun instructions.
