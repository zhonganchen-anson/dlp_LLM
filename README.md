# Local DLP Pre-Filter + Masked LLM Chat

This repository contains:

- A local Python DLP pipeline (file extraction, GLiNER masking, risk scoring).
- A React/TypeScript UI (`pii-prompt-inspector (1)/`).
- A FastAPI backend (`backend/`) that performs secure masked LLM calls through OpenRouter or Google AI Studio.

## Security Model

The backend enforces:

1. Mask locally first (`apply_mask` using existing GLiNER logic).
2. Send only masked prompt text plus masked extracted attachment text to the selected provider.
3. Receive masked model output.
4. Optionally unmask output locally using a server-side `mask_map`.
5. Block outbound LLM calls when `prompt_attack_probability` is above a configured threshold.
6. Keep local model loading offline-safe without downloading from model hubs.

The browser never calls model providers directly and never receives API keys.

## Project Layout

```text
backend/
  app.py
  llm/
  pipeline/
  privacy/
  storage/
src/
  extract/
  pii/
  risk/
  sensitive/
scripts/
configs/
models/
tests/
pii-prompt-inspector (1)/
```

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## API Keys Setup

### Dev `.env`

Create `.env` in repo root:

```env
OPENROUTER_API_KEY=your_key_here
GOOGLE_AI_STUDIO_API_KEY=your_google_key_here
# optional
# OPENROUTER_HTTP_REFERER=http://localhost:3000
# OPENROUTER_APP_TITLE=PII Prompt Inspector
# DLP_PROMPT_ATTACK_BLOCK_THRESHOLD=0.80
# DLP_ABSOLUTE_OFFLINE=true
# DLP_BLOCK_OUTBOUND_LLM=false
# DLP_RISK_BLOCK_THRESHOLD=80
# HF_HUB_OFFLINE=1
# TRANSFORMERS_OFFLINE=1
```

`.env` is ignored by git.

### Permanent key setup

Windows PowerShell (new terminal required):

```powershell
setx OPENROUTER_API_KEY "your_key_here"
setx GOOGLE_AI_STUDIO_API_KEY "your_google_key_here"
```

macOS/Linux:

```bash
echo 'export OPENROUTER_API_KEY="your_key_here"' >> ~/.zshrc
echo 'export GOOGLE_AI_STUDIO_API_KEY="your_google_key_here"' >> ~/.zshrc
# or ~/.bashrc
```

## Run Backend (FastAPI)

From repo root:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8787
```

For development hot reload, append `--reload` (this reloads models on file changes).

## Absolute Offline Mode

This repo is configured for offline-safe execution:

- `DLP_ABSOLUTE_OFFLINE=true` keeps Hugging Face/Transformers model loading offline (no hub fetch).
- `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` force Hugging Face libraries to stay offline.
- Local model paths are used:
  - `models/gliner_pii` for GLiNER PII masking
  - `models/deberta_zeroshot` for business classifier
  - `models/prompt_injection_model` for prompt-injection classifier

If local model folders are missing, the app falls back to safe local behavior (regex/fallback classifiers) and does not fetch models from the network.

If you need to hard-disable all outbound LLM API calls, set `DLP_BLOCK_OUTBOUND_LLM=true`.

API endpoints:

- `GET /api/health`
- `POST /api/inspect`
- `POST /api/chat`
- `POST /api/chat_direct`

## Run Frontend

```bash
cd "pii-prompt-inspector (1)"
npm install
npm run dev
```

Open `http://localhost:3000`.

Vite proxies `/api` to `http://127.0.0.1:8787` by default.

## API Behavior

### `GET /api/health`

Returns:

```json
{
  "ok": true,
  "openrouter_key_present": true,
  "google_ai_studio_key_present": true,
  "absolute_offline_mode": true,
  "outbound_llm_blocked": false,
  "risk_block_threshold": 80,
  "prompt_attack_block_threshold": 0.8
}
```

### `POST /api/inspect`

Request:

```json
{
  "text": "user prompt",
  "attachments": [
    {
      "name": "notes.txt",
      "mime_type": "text/plain",
      "size": 1234,
      "content_base64": "..."
    }
  ]
}
```

Response includes:

- `message_id`
- `masked_text`
- `pii_found`
- entity types/offsets/placeholders (no raw values)
- `risk_score`
- `labels` and `classification`

### `POST /api/chat`

Request:

```json
{
  "message_id": "from_inspect",
  "unmask_output": false,
  "model": "meta-llama/llama-3.3-70b-instruct:free",
  "temperature": 0.2,
  "max_tokens": 800
}
```

Response:

- `masked_response` always
- `final_response` only when `unmask_output=true`
- `model`, `provider`, optional `usage`
- when `classification.action=BLOCK` or `risk_score >= DLP_RISK_BLOCK_THRESHOLD`, provider call is skipped and a warning response is returned (`provider=blocked_by_risk`, `blocked=true`)
- when `prompt_attack_probability` meets/exceeds `DLP_PROMPT_ATTACK_BLOCK_THRESHOLD`, provider call is skipped and a warning response is returned (`blocked=true`)
- when `DLP_BLOCK_OUTBOUND_LLM=true`, provider call is always skipped and a warning response is returned (`provider=blocked_outbound_policy`, `blocked=true`)

### `POST /api/chat_direct`

Convenience route that runs inspect + chat in one call while still masking before model call.

## Existing Local Scan Script

The original scan runner remains available:

```bash
python scripts/run_scan.py --input_dir input --output_dir output
```

Risk scoring now combines:

- zero-shot business sensitivity probability on masked text (`business_probability`)
- prompt-injection probability on masked text (`prompt_attack_probability`)
- aggregation method: `risk_score = round(100 * max(business_probability, prompt_attack_probability))`
- `pii_score` is still reported as an audit metric, but it is not used in final `risk_score`

Decision policy:

- `>= 80` -> `BLOCK`
- `>= 60` -> `REVIEW`
- `>= 40` -> `WARN`
- otherwise -> `ALLOW`

## Tests

```bash
pytest -q
```
