# Local DLP Pre-Filter + Persistent Masked Chat

This repo now provides a full masked-chat workflow with:

- a Python DLP pipeline for extraction, masking, and risk scoring
- a FastAPI backend that persists masked chat threads in SQLite
- a React UI with `New Chat`, sidebar history, and a protected admin panel
- a LangChain-backed conversation pipeline for multi-turn provider calls

The browser never talks to model providers directly and never receives provider API keys.

## What Changed

- `New Chat` now starts a real fresh draft in the UI.
- Chat history is stored in `data/chat_history.db`.
- Saved conversations appear in the left sidebar under `New Chat`.
- Only masked history is persisted. Reopened threads show placeholders instead of raw sensitive values.
- Provider calls now run through LangChain while keeping the existing masking and guardrail checks.
- Admins can sign in to update chat retention, enabled PII labels, prompt-injection thresholds, business thresholds,
  combined risk thresholds, outbound LLM access, and review/block audit visibility without restarting the backend.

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

Admin-edited runtime settings are stored in SQLite and take precedence over YAML and env defaults after the first save.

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

## Required Local Models

This project loads its local classifiers from the `models/` folder.
The local DLP pipeline expects Hugging Face model snapshots to already exist under `models/`, and by default the
backend starts with `DLP_ABSOLUTE_OFFLINE=true`, so these folders must be present before you run the app.
For GLiNER, this repo is aligned to `nvidia/gliner-pii` in `models/gliner_pii`.

Required model folders:

- `models/gliner_pii` from `nvidia/gliner-pii`
- `models/prompt_injection_model` from `ProtectAI/deberta-v3-base-prompt-injection-v2`
- `models/deberta_zeroshot` from `MoritzLaurer/deberta-v3-base-zeroshot-v1`

### Recommended: download with the helper script

Download all required local model snapshots:

```bash
python download_model.py
```

Download a single model folder:

```bash
python download_model.py --model gliner_pii
python download_model.py --model prompt_injection_model
python download_model.py --model deberta_zeroshot
```

If `models/gliner_pii` already contains files from the older `urchade/gliner_multi_pii-v1` setup, replace it cleanly:

```bash
python download_model.py --model gliner_pii --fresh
```

### Manual Hugging Face download

If you prefer to download from the Hugging Face website, fetch these three repos and place their files in these exact
folders:

```text
models/
  gliner_pii/               <- nvidia/gliner-pii
  prompt_injection_model/   <- ProtectAI/deberta-v3-base-prompt-injection-v2
  deberta_zeroshot/         <- MoritzLaurer/deberta-v3-base-zeroshot-v1
```

Important:

- put the model files directly inside each folder, not inside an extra nested repo-name directory
- the GLiNER folder must contain an actual model weight file such as `pytorch_model.bin`
- each folder should contain files like `config.json`, tokenizer files, and model weights such as `model.safetensors`
- these local model directories are ignored by Git, so they must be downloaded separately on every new machine
- the app may run with offline flags enabled, so download the model snapshots before starting the backend on a new machine
- the Hugging Face page title may show `GLiNER-PII`, but the repo id to use in commands is `nvidia/gliner-pii`

If those folders are missing, the local classifier startup will fail or fall back to reduced protection modes.

## Environment

Create a root `.env` file:

```env
OPENROUTER_API_KEY=your_key_here
GOOGLE_AI_STUDIO_API_KEY=your_key_here

# optional
# OPENROUTER_HTTP_REFERER=http://localhost:3000
# OPENROUTER_APP_TITLE=PII Prompt Inspector
# DLP_CHAT_DB_PATH=data/chat_history.db
# DLP_ADMIN_SESSION_SECRET=change-me
# DLP_ADMIN_AUTH_PATH=configs/admin_auth.yml
# DLP_CORS_ALLOW_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
# DLP_PROMPT_ATTACK_BLOCK_THRESHOLD=0.80
# DLP_RISK_BLOCK_THRESHOLD=80
# DLP_BLOCK_OUTBOUND_LLM=false
# DLP_ABSOLUTE_OFFLINE=true
```

Important runtime paths:

- conversation database: `data/chat_history.db`
- admin auth config: `configs/admin_auth.yml`
- optional masked debug dumps: `backend/storage/messages/`

Admin auth notes:

- emails are matched case-insensitively
- passwords are matched case-sensitively
- if `DLP_ADMIN_SESSION_SECRET` is missing, the backend creates a temporary dev secret at startup and admin sessions reset on restart
- `DLP_CORS_ALLOW_ORIGINS` must be set when the frontend calls the backend directly with cookies; local Vite proxy setups can usually keep the default

## Run

### Backend

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8787
```

On Windows, prefer running the backend without `--reload`. The hot-reload supervisor can fail to expose a working listener while large local models are preloading, which shows up in the frontend as `ECONNREFUSED 127.0.0.1:8787` even though the backend console looks healthy.

### Frontend

```bash
cd "pii-prompt-inspector (1)"
npm run dev
```

Open `http://localhost:3000`.

## Admin Panel

The UI now includes a separate `Admin` view protected by backend session auth. Protected settings include:

- chat history auto-delete retention
- enabled GLiNER/regex mask labels
- prompt injection label threshold
- prompt attack block threshold
- business warn, review, and block thresholds
- combined warn, review, and block thresholds
- outbound LLM enable or disable

Changes are applied immediately and persisted in SQLite.

The Admin panel also includes an audit log view for recent `REVIEW` and `BLOCK` activity. Audit records are stored
locally in SQLite with masked-only prompt excerpts, decision metadata, reasons, and block enforcement context.

### Admin Auth File

Admin accounts live in `configs/admin_auth.yml`:

```yaml
admins:
  - email: admin@example.com
    password_hash: pbkdf2_sha256$...
    active: true
```

Default local admin credentials:

- email: `admin@example.com`
- password: `admin`

Rules:

- `email` is case-insensitive at login time
- `password_hash` is required and stores a PBKDF2-SHA256 hash
- `active: false` disables an account without deleting it

### Modify Admin Accounts

Generate a password hash:

```bash
python scripts/hash_admin_password.py "NewStrongPassword"
```

Or run without an argument to enter the password securely:

```bash
python scripts/hash_admin_password.py
```

Common account changes:

1. Add an admin:
   Copy an existing item in `configs/admin_auth.yml`, set a new `email`, paste a new `password_hash`, and keep `active: true`.
2. Change a password:
   Generate a fresh hash and replace only `password_hash` for that admin entry.
3. Disable an admin:
   Change `active: true` to `active: false`.
4. Delete an admin:
   Remove the entire item from the `admins` list.

After editing `configs/admin_auth.yml`, new sign-ins use the updated credentials immediately. Disabling or removing an
account also invalidates that admin session on the next protected request.

## API

### Existing routes

- `GET /api/health`
- `POST /api/inspect`
- `POST /api/chat`
- `POST /api/chat_direct`

### New conversation routes

- `GET /api/conversations`
- `GET /api/conversations/{conversation_id}`
- `DELETE /api/conversations/{conversation_id}`

### Admin routes

- `GET /api/admin/session`
- `POST /api/admin/login`
- `POST /api/admin/logout`
- `GET /api/admin/settings`
- `PUT /api/admin/settings`
- `GET /api/admin/audit-events`

### Protected legacy settings route

- `GET /api/settings/chat-history`
- `PUT /api/settings/chat-history`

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

### `GET /api/admin/settings`

Returns:

- `session`
- `settings`
- `metadata`
- `deleted_count`
- `deleted_conversation_ids`

### `PUT /api/admin/settings`

Accepts:

- `chat_retention_hours`
- `enabled_pii_labels`
- `prompt_injection_label_threshold`
- `prompt_attack_block_threshold`
- `business_thresholds`
- `combined_thresholds`
- `outbound_llm_enabled`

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
