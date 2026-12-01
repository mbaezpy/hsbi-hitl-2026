# Synthetic banking messages

Install the OpenAI SDK (`python -m pip install openai`) and configure the chosen provider's API key and default model in this folder's `.env`: `KICONNECT_API_KEY` / `KICONNECT_MODEL`, `OPENAI_API_KEY` / `OPENAI_MODEL`, or `GEMINI_API_KEY` / `GEMINI_MODEL`. Existing environment variables take precedence. Do not share or commit keys.

From the repository root:

```bash
python labs/Lab08/synthetic/data_generator.py --mode basic --label bank_transfer_pending --dry-run
python labs/Lab08/synthetic/data_generator.py --provider kiconnect --mode guided --n-per-class 20
```

Choose `--provider kiconnect|openai|gemini`, optionally override `--model`, and set `--mode basic|guided|boundary|all` (default `all`). Use `--label` for one intent and `--output-dir` to change the destination. Existing condition files are protected unless `--overwrite` is specified. Each CSV is published only after its entire condition succeeds.

Dry-run makes no API requests. Generation uses provider-default sampling settings; identical prompts may yield different messages. Some provider models may not support the structured-output format or system messages used here; choose a compatible model if the provider reports an error.

Run the offline checks from this directory with `python -m unittest test_data_generator`. They use mocked provider responses and make no API requests.
