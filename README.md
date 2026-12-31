# Bank complaint routing lab

[Project walkthrough](PROJECT.md) · [Benchmark results](RESULTS.md) · [Per-department F1](department_f1.csv)

The app automatically joins the eight files in weights/ on first launch and verifies the BERT checkpoint before loading it. Run all commands from the repository root.

This local prototype chooses one of eight product queues or recommends human review. The labels approximate departments. It does not forward complaints, open tickets or store a review queue. Try fictional examples. It is intended for research and demonstration.

## Run the demo

Use 64-bit Python 3.12 and run from the extracted router directory. In Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.\.venv\Scripts\python.exe download.py
.\.venv\Scripts\python.exe app.py
```

On Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python download.py
python app.py
```

Open http://127.0.0.1:8080 after the server starts. Stop with Ctrl+C. The first prompt can take several seconds to load. The bundled XGBoost and fine-tuned BERT weights run without a network connection. Downloading the roughly 1.1 GB quantized Qwen file enables the last stage. If unavailable, escalations return Review. No API key is required. The CPU wheel index is optional on machines with a C++ build toolchain. Linux testing used the CPU builds of torch and xgboost. Use only trusted model files, particularly for the serialized vectorizer.

For the command line, run `python route.py` and enter a complaint on each line. The local HTTP endpoint accepts a POST to `/route` with application/json and a text field. The response contains department, stage, reason and elapsed milliseconds. A null department requires review. Keep the single-user demo on loopback.

## How the decision works

1. TF-IDF unigrams and bigrams feed XGBoost. Accept its largest class score at or above 0.96.
2. Otherwise use the fine-tuned two-layer BERT classifier. Accept its largest softmax score at or above 0.62.
3. Otherwise prompt Qwen2.5-1.5B-Instruct Q4_K_M with the eight product descriptions and a ninth unclear option. Constrain generation to one digit. Accept only a valid category that matches at least one earlier top prediction.
4. Pass missing, unclear or conflicting final decisions to a person. Scores are model outputs, not calibrated probabilities. Agreement does not guarantee correctness.

The gate search uses validation data only. It maximizes cases handled locally before Qwen, breaking ties in favor of fewer BERT calls. Candidates need at least 20 accepted examples per early stage, at least 90% validation accuracy for XGBoost exits, 75% for BERT exits and 85% combined. These experimental targets were chosen after inspecting validation performance. The chosen gates accepted 168 and 212 validation cases respectively, with 162 and 161 correct. An 85% standalone requirement on the difficult BERT subset yielded no eligible second stage at the earlier 0.61 first gate.

## Reproduce the experiment

Work in a copy because training overwrites the bundled weights and reporting replaces the CSVs. Start with a fresh private directory for each new dataset, prompt or model. For interrupted Qwen runs, prompt.py resumes from private/prompt.csv by complaint ID. Never reuse this cache across experiments.

```bash
python download.py --train
python train.py
python evaluate.py
python prompt.py
python evaluate.py --report
python -m unittest
```

The source is the first Parquet shard in the [Mouwiya mirror](https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints) of [CFPB public complaints](https://www.consumerfinance.gov/data-research/consumer-complaints/). Source SHA256 was 998f6530bd14e0cabc1f2b4bf3a68cd4d56e94b06899d149d17886d62e8078f6. Source files on main can change. Compare split.csv to verify reproduction. Model sources are [Google BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) and [Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). BERT was fine-tuned here. See LICENSE-BERT for the Apache 2.0 license.

The input is only the narrative. Rows missing an ID, product or narrative are removed. Text is deduplicated after lowercasing and replacing nonletters with spaces. A 40-character minimum applies to that normalized key. From the eight selected products, 3,000 records are sampled with seed 42 and stratified 70/15/15. One shard is a convenience sample. Similar templates and related complaints may cross splits. The results cannot establish performance on other banks, future complaints or unrelated products.

The TF-IDF vocabulary is fitted on training text only. BERT uses the first 128 tokens including special tokens, class-weighted loss and the best validation Macro F1 across seven epochs. Qwen uses up to 128 complaint tokens plus its prompt. Tokenizers differ and late details may be lost. XGBoost sees the full text. Qwen is a compact instruction model, so the comparison measures prompted versus supervised inference, not the performance of a large hosted model.

## Read the outputs

- metrics.csv contains test-set results. Accuracy counts reviews as unresolved. Macro F1 averages eight department F1 scores, counting an abstention as a miss for the true department. Routed accuracy excludes reviews.
- department_f1.csv gives class support and F1. split.csv lists IDs and labels. predictions.csv records per-row decisions, stage and timing without raw narratives. Labels follow the zero-based order in prompt.py. A value of -1 means review.
- Timings measure one complaint at a time after warmup, with tokenization or vectorization included. Hybrid latency is reconstructed by summing the measured stages used per row. Results exclude startup, human labor, queueing and web overhead. Shared CPU activity can affect timings. The cost estimate assumes continuous use at USD 1 per machine-hour. Set USD_HOUR before generating the report to change it. Multiply mean milliseconds by that rate and divide by 3,600,000. This is a scenario estimate, not a bill.
- The local models can confidently misclassify vague or out-of-scope complaints. Review the ambiguous example manually. Validate on out-of-scope and time-separated samples, measure human handling cost, and review mistakes by department before considering operational use.

An operator can flag unclear or unsupported products in the demo using the checkbox or the optional JSON boolean field `review`. This bypasses all models. No operator flags were used in the benchmark. For example, the unflagged callback sample was incorrectly assigned to Debt collection in a demo test.
