export type ApiAttachment = {
  name: string;
  mime_type?: string;
  size?: number;
  content_base64?: string;
};

export type PersistedMessage = {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  status: string;
  created_at: string;
  risk_score?: number | null;
  labels?: string[];
  classification?: Record<string, unknown>;
  reasons?: string[];
  provider?: string | null;
  model?: string | null;
  usage?: Record<string, unknown> | null;
};

export type ConversationSummary = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  last_message_preview: string;
};

export type ConversationDetail = ConversationSummary & {
  messages: PersistedMessage[];
};

export type ChatHistorySettings = {
  chat_retention_hours: number;
  default_chat_retention_hours: number;
  deleted_count?: number;
  deleted_conversation_ids?: string[];
};

export type DeleteConversationResponse = {
  ok: boolean;
  deleted: boolean;
  conversation_id: string;
};

export type HealthResponse = {
  ok: boolean;
  openrouter_key_present: boolean;
  google_ai_studio_key_present?: boolean;
  absolute_offline_mode?: boolean;
  outbound_llm_blocked?: boolean;
  risk_block_threshold?: number;
  prompt_attack_block_threshold?: number;
  force_cuda_configured?: boolean;
  default_models?: {
    openrouter?: string;
    google_ai_studio?: string;
  };
};

export type RuntimeStatusResponse = {
  force_cuda: boolean;
  cuda_available: boolean;
  cuda_device_name?: string | null;
  masker: {
    backend: string;
    device: string;
    force_cuda: boolean;
  };
  business_classifier: {
    device: string;
    model_name?: string | null;
  };
  prompt_injection_classifier: {
    device: string;
    model_name?: string | null;
  };
  pending_messages: {
    backend: string;
    ttl_seconds: number;
    pending_messages: number;
    db_path: string;
  };
};

export type InspectEntity = {
  type: string;
  start?: number;
  end?: number;
  placeholder?: string;
  score?: number | null;
};

export type InspectResponse = {
  message_id: string;
  conversation_id?: string | null;
  masked_text: string;
  pii_found: boolean;
  entities: InspectEntity[];
  entity_counts?: Record<string, number>;
  risk_score: number;
  labels: string[];
  classification?: {
    decision?: 'ALLOW' | 'WARN' | 'BLOCK' | string;
    action?: 'ALLOW' | 'WARN' | 'REVIEW' | 'BLOCK' | string;
    severity?: string;
    business_sensitive?: boolean;
    active_domains?: string[];
    top_label?: string;
    business_probability?: number;
    label_probabilities?: Record<string, number>;
    prompt_attack_probability?: number;
    prompt_attack_label?: string;
    prompt_attack_label_probabilities?: Record<string, number>;
  };
  reasons?: string[];
  metrics?: Record<string, unknown>;
};

export type ChatResponse = {
  message_id: string;
  conversation_id?: string | null;
  masked_response: string;
  final_response?: string;
  model: string;
  provider?: string;
  usage?: Record<string, unknown> | null;
};

export type ChatOptions = {
  model?: string;
  temperature?: number;
  max_tokens?: number;
};

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch (error) {
    throw new Error('Backend unreachable. Start the FastAPI server and retry.');
  }

  const text = await response.text();
  let payload: unknown = {};
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = {};
    }
  }

  if (!response.ok) {
    const detail =
      typeof payload === 'object' &&
      payload !== null &&
      'detail' in payload &&
      typeof (payload as { detail?: unknown }).detail === 'string'
        ? (payload as { detail: string }).detail
        : `Request failed: ${response.status}`;
    throw new Error(detail);
  }

  return payload as T;
}

export function health(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function getRuntimeStatus(): Promise<RuntimeStatusResponse> {
  return requestJson<RuntimeStatusResponse>('/api/runtime');
}

export function inspect(
  text: string,
  attachments: ApiAttachment[],
  conversation_id?: string,
): Promise<InspectResponse> {
  return requestJson<InspectResponse>('/api/inspect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, attachments, conversation_id }),
  });
}

export function chat(
  message_id: string,
  unmask_output: boolean,
  options?: ChatOptions,
): Promise<ChatResponse> {
  return requestJson<ChatResponse>('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message_id,
      unmask_output,
      model: options?.model,
      temperature: options?.temperature,
      max_tokens: options?.max_tokens,
    }),
  });
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const payload = await requestJson<{ conversations?: ConversationSummary[] }>('/api/conversations');
  return payload.conversations ?? [];
}

export function getConversation(conversationId: string): Promise<ConversationDetail> {
  return requestJson<ConversationDetail>(`/api/conversations/${conversationId}`);
}

export function deleteConversation(conversationId: string): Promise<DeleteConversationResponse> {
  return requestJson<DeleteConversationResponse>(`/api/conversations/${conversationId}`, {
    method: 'DELETE',
  });
}

export function getChatHistorySettings(): Promise<ChatHistorySettings> {
  return requestJson<ChatHistorySettings>('/api/settings/chat-history');
}

export function updateChatHistorySettings(chat_retention_hours: number): Promise<ChatHistorySettings> {
  return requestJson<ChatHistorySettings>('/api/settings/chat-history', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chat_retention_hours }),
  });
}
