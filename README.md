# Bank complaint routing lab

[Project report](REPORT.md)

This local prototype routes a complaint to one of eight product queues or recommends human review. It does not forward complaints, open tickets, or store a review queue. Use fictional examples. The project is for research and demonstration, not operational banking decisions.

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

Open http://127.0.0.1:8080. The optional Qwen download is about 1.1 GB. If it is unavailable, uncertain complaints go to Review. The app binds to loopback and requires no API key.

On Windows, `WinError 0xc000001d` from `llama-cpp-python` means the installed CPU wheel may use unsupported instructions. A compatible source build requires Visual Studio C++ Build Tools, CMake, AVX-512 disabled, and a short source path to avoid Windows path-length limits.

## Routing

1. TF-IDF and XGBoost accept their top class at or above 0.96.
2. Otherwise, BERT accepts its top class at or above 0.62.
3. Otherwise, Qwen produces one constrained category digit. The result is accepted only if it agrees with an earlier classifier.
4. Empty, unclear, unsupported, or conflicting cases are sent to human review.

Model scores are not calibrated probabilities, and agreement does not guarantee correctness. For command-line routing, run `python route.py`. The local HTTP endpoint accepts JSON with a `text` field at `POST /route`; an optional `"review": true` bypasses the models.

## Tests

Run the policy tests with `python -m unittest` and the local HTTP smoke test with `python check_app.py`.

The bundled model files include a serialized vectorizer; use only trusted copies. See [REPORT.md](REPORT.md) for benchmark results and limitations.
