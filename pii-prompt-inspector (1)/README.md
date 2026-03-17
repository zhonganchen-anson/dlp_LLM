# PII Prompt Inspector UI

React frontend for the masked-chat workflow.

## Features

- `New Chat` draft flow
- sidebar conversation history loaded from the backend
- inspect-then-confirm sending flow
- masked-only persisted history indicator
- model settings for provider/model selection

## Prerequisites

- Node.js 18+
- backend running from the repo root:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8787 --reload
```

## Run

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

## Commands

```bash
npm run test
npm run lint
npm run build
```

## Backend routes used

- `GET /api/health`
- `GET /api/conversations`
- `GET /api/conversations/{conversation_id}`
- `POST /api/inspect`
- `POST /api/chat`

## Env vars

- `VITE_API_BASE_URL`: optional absolute backend base URL
- `BACKEND_API_PROXY_TARGET`: dev proxy target for `/api`
