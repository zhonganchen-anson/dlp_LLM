# Local DLP Pre-Filter + Persistent Masked Chat

This repo now provides a full masked-chat workflow with:

- a Python DLP pipeline for extraction, masking, and risk scoring
- a FastAPI backend that persists masked chat threads in SQLite
- a React UI with `New Chat` plus sidebar history
- a LangChain-backed conversation pipeline for multi-turn provider calls

The browser never talks to model providers directly and never receives provider API keys.

## What Changed

- `New Chat` now starts a real fresh draft in the UI.
- Chat history is stored in `data/chat_history.db`.
- Saved conversations appear in the left sidebar under `New Chat`.
- Only masked history is persisted. Reopened threads show placeholders instead of raw sensitive values.
- Provider calls now run through LangChain while keeping the existing masking and guardrail checks.

## Security Model

For every prompt:

1. Text and attachment content are inspected server-side.
2. PII is masked locally on the backend.
3. Only masked prompt content is sent to the selected provider.
4. The provider response is returned masked, then optionally unmasked server-side for the live response.
5. Persistent history stores only masked user and assistant turns.

Guardrails still block upstream model calls when:

- `DLP_BLOCK_OUTBOUND_LLM=true`
- `risk_score >= DLP_RISK_BLOCK_THRESHOLD`
- `prompt_attack_probability >= DLP_PROMPT_ATTACK_BLOCK_THRESHOLD`

Blocked outcomes are also saved into conversation history as masked warning turns.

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
tests/
pii-prompt-inspector (1)/
data/
```

## Setup

### Python backend

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

### Frontend

```bash
cd "pii-prompt-inspector (1)"
npm install
```

## Environment

Create a root `.env` file:

```env
OPENROUTER_API_KEY=your_key_here
GOOGLE_AI_STUDIO_API_KEY=your_key_here

# optional
# OPENROUTER_HTTP_REFERER=http://localhost:3000
# OPENROUTER_APP_TITLE=PII Prompt Inspector
# DLP_CHAT_DB_PATH=data/chat_history.db
# DLP_PROMPT_ATTACK_BLOCK_THRESHOLD=0.80
# DLP_RISK_BLOCK_THRESHOLD=80
# DLP_BLOCK_OUTBOUND_LLM=false
# DLP_ABSOLUTE_OFFLINE=true
```

Important runtime paths:

- conversation database: `data/chat_history.db`
- optional masked debug dumps: `backend/storage/messages/`

## Run

### Backend

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8787 --reload
```

### Frontend

```bash
cd "pii-prompt-inspector (1)"
npm run dev
```

Open `http://localhost:3000`.

## API

### Existing routes

- `GET /api/health`
- `POST /api/inspect`
- `POST /api/chat`
- `POST /api/chat_direct`

### New conversation routes

- `GET /api/conversations`
- `GET /api/conversations/{conversation_id}`

### `POST /api/inspect`

Request fields:

- `text`
- `attachments`
- `conversation_id` optional
- `session_id` optional legacy alias

Response highlights:

- `message_id`
- `conversation_id`
- `masked_text`
- `risk_score`
- `labels`
- `classification`

### `POST /api/chat`

Request fields:

- `message_id`
- `unmask_output`
- `model`
- `temperature`
- `max_tokens`

Response highlights:

- `conversation_id`
- `masked_response`
- `final_response` when `unmask_output=true`
- `provider`
- `model`
- `usage`

### `GET /api/conversations`

Returns conversation summaries for the sidebar:

- `id`
- `title`
- `updated_at`
- `message_count`
- `last_message_preview`

### `GET /api/conversations/{conversation_id}`

Returns the full saved masked transcript for a single conversation.

## LangChain Integration

The backend now uses LangChain for provider execution:

- OpenRouter models run through `langchain-openai`
- Google Gemini models run through `langchain-google-genai`
- prior masked turns are loaded from SQLite and added as conversation history before each provider call

This is intentionally a conversation-chain integration only. There are no agents, tools, or retrieval flows in this pass.

## Testing

Backend:

```bash
python -m pytest -q
```

Frontend:

```bash
cd "pii-prompt-inspector (1)"
npm run test
npm run lint
npm run build
```

Latest verification on this branch:

- `python -m pytest -q`
- `npm run test`
- `npm run lint`
- `npm run build`

All passed.
