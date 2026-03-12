# PII Prompt Inspector UI

Frontend for secure masked LLM chat.

## Prerequisites

- Node.js 18+
- Backend API running from repo root:
  `uvicorn backend.app:app --host 127.0.0.1 --port 8787 --reload`

## Run

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

Use the settings panel to choose a model from the dropdown:

- OpenRouter `meta-llama/llama-3.3-70b-instruct:free`
- Google AI Studio `google/gemini-3-pro-preview`
- Google AI Studio `google/gemini-3-flash-preview`
- Google AI Studio `google/gemini-2.5-flash`

The app calls:

- `GET /api/health`
- `POST /api/inspect`
- `POST /api/chat`

## Env vars

- `VITE_API_BASE_URL`: absolute backend base URL for browser calls. Defaults to same-origin.
- `BACKEND_API_PROXY_TARGET`: Vite proxy target for `/api` in dev mode. Default `http://127.0.0.1:8787`.
