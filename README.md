# Bank complaint routing lab

[Project report](REPORT.md)

This local prototype compares three standalone models and a hybrid router on the same complaint. Each model predicts one of eight product queues or recommends human review. It does not forward complaints, open tickets, or store a review queue. Use fictional examples. The project is for research and demonstration, not operational banking decisions.

## Run the demo

Use 64-bit Python 3.12 from the repository root. In Windows PowerShell:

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

Open http://127.0.0.1:8080. Select a fictional complaint, optionally enter its known department, and click **Compare all four models**. The interface shows each independent prediction, inference time, correctness (when a known label is provided), and the hybrid deciding stage. **Route with hybrid only** preserves the original operational demo. The Qwen download is about 1.1 GB and is required for a complete comparison. If it is unavailable, the standalone prompt is marked unavailable; the hybrid can still route high-confidence cases or recommend Review. The app binds to loopback and requires no API key.

On Windows, `WinError 0xc000001d` from `llama-cpp-python` means the installed CPU wheel may use unsupported instructions. A compatible source build requires Visual Studio C++ Build Tools, CMake, AVX-512 disabled, and a short source path to avoid Windows path-length limits.

## Routing

1. TF-IDF and XGBoost accept their top class at or above 0.96.
2. Otherwise, BERT accepts its top class at or above 0.62.
3. Otherwise, Qwen produces one constrained category digit. The result is accepted only if it agrees with an earlier classifier.
4. Empty, unclear, unsupported, or conflicting cases are sent to human review.

Model scores are not calibrated probabilities, and agreement does not guarantee correctness. For command-line routing, run `python route.py`. The local HTTP endpoint accepts JSON with a `text` field at `POST /route`; an optional `"review": true` bypasses the models.

## Compare models on a labeled test set

The four methods share the same eight departments, the same trained model weights
and the same held-out complaints. XGBoost, BERT and Qwen run independently.
The hybrid calls the actual cascade instead of reusing their saved predictions.

Prepare **an independent labeled test CSV** (never use training or tuning examples
as a test set). Accepted columns are `text,y` (integer labels 0–7), `text,department`
(department names), or CFPB's `Consumer complaint narrative,Product`. Keep data under
`private/`, which is ignored by Git. All eight departments must be represented.

```bash
python benchmark.py --csv private/test.csv --confirm-held-out --usd-per-hour 1
```

To reproduce the original 450-example holdout from the prior project, use a CSV
containing the original CFPB complaint IDs and narratives. The original split
manifest is available in Git history; extract it locally, not into the tracked
repository. Only rows marked test are evaluated, and the script checks that all
test IDs and department labels match.

```bash
mkdir -p private
git show a0724455f158e20006055e59a997b5b549110f82:split.csv > private/split.csv
python benchmark.py --csv private/complaints.csv --split-manifest private/split.csv --usd-per-hour 1
```

On Windows PowerShell use `New-Item -ItemType Directory -Force private` and
`git show a0724455f158e20006055e59a997b5b549110f82:split.csv | Out-File -Encoding utf8 private/split.csv`.
The CSV must contain the complaint ID field when using the manifest. The historical
source was one CFPB data shard; a changed extract may not contain every original ID.
Do not substitute training data or silently drop missing examples.

The script warms each model and measures every single-complaint inference with
a monotonic timer. Model loading is excluded. It writes aggregate
`private/benchmark.json` and `private/benchmark.csv` (no complaint text or IDs).
Reload the local UI to see the new benchmark. Until then, it displays the historical
450-example aggregate recovered from the previous Git commit. The old hybrid
latency was a replay of measured stage timings, not a directly timed cascade.

Reported metrics: overall accuracy, eight-class Macro F1, mean/p95 latency,
automation coverage, accepted accuracy, and illustrative compute cost per
complaint. Human review counts as an incorrect/unresolved overall prediction.
The rate defaults to USD 1/hour for a scenario, not a bill; change it to your
actual rate. Cost excludes model startup, training, reviewer time and overhead.
A single complaint has only a correct/incorrect label, not an accuracy estimate.

## Tests

Run `python -m unittest test_benchmark -v` for comparison and metric tests (no model downloads required). With model dependencies installed, run `python -m unittest` for all policy tests and `python check_app.py` for the local HTTP smoke test.

The bundled model files include a serialized vectorizer; use only trusted copies. See [REPORT.md](REPORT.md) for benchmark results and limitations.
