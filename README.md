# error-explainer-api

Paste a programming error or stack trace, get back a plain-language
explanation, the likely cause, concrete fix steps, and a severity rating —
powered by any OpenAI-compatible LLM API (OpenRouter by default).

Built with FastAPI. The only runtime dependencies are `fastapi` and
`uvicorn`; the LLM call itself uses Python's standard-library `urllib`.

## Run locally

```bash
pip install -r requirements.txt

export LLM_API_KEY=sk-...            # required
export LLM_BASE_URL=https://openrouter.ai/api/v1   # optional, this is the default
export LLM_MODEL=openrouter/free                    # optional, this is the default

uvicorn app:app --port 8000
```

Without `LLM_API_KEY` the service still starts, but `POST /explain`
answers `503` with instructions instead of crashing:

```json
{"error": "LLM_API_KEY is not set. Set the LLM_API_KEY environment variable (and optionally LLM_BASE_URL / LLM_MODEL) and restart the service. Example: LLM_API_KEY=sk-... uvicorn app:app --port 8000"}
```

## Endpoints

| Method | Path       | Description                                  |
| ------ | ---------- | -------------------------------------------- |
| GET    | `/`        | Service info and endpoint list               |
| GET    | `/health`  | Health check → `{"status": "ok", ...}`       |
| POST   | `/explain` | Explain an error                             |

All errors use a consistent shape: `{"error": "..."}`.
CORS is wide open — this is a developer tool.

## Example

```bash
curl -X POST http://localhost:8000/explain \
  -H 'Content-Type: application/json' \
  -d '{"error": "AttributeError: '\''NoneType'\'' object has no attribute '\''name'\''", "language": "python"}'
```

Response:

```json
{
  "explanation": "The code tried to read an attribute on a None value.",
  "likely_cause": "A variable expected to hold an object is None.",
  "fix_steps": [
    "Check where the variable is assigned",
    "Add a None guard before use",
    "Log the value before the failing line"
  ],
  "severity": "high"
}
```

### Request fields

- `error` (string, required) — the error message or stack trace.
- `language` (string, optional) — e.g. `python`, `javascript`, `go`.
- `context` (string, optional) — what the code was doing when it failed.

`severity` is one of `low`, `medium`, `high`, `critical`.

## License

MIT — Yoga (yogaad)
