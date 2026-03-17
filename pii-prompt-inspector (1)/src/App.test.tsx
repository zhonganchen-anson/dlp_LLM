import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import * as api from './api';

vi.mock('./api', () => ({
  chat: vi.fn(),
  deleteConversation: vi.fn(),
  getChatHistorySettings: vi.fn(),
  getConversation: vi.fn(),
  getRuntimeStatus: vi.fn(),
  health: vi.fn(),
  inspect: vi.fn(),
  listConversations: vi.fn(),
  updateChatHistorySettings: vi.fn(),
}));

const mockedHealth = vi.mocked(api.health);
const mockedListConversations = vi.mocked(api.listConversations);
const mockedDeleteConversation = vi.mocked(api.deleteConversation);
const mockedGetChatHistorySettings = vi.mocked(api.getChatHistorySettings);
const mockedGetConversation = vi.mocked(api.getConversation);
const mockedGetRuntimeStatus = vi.mocked(api.getRuntimeStatus);
const mockedInspect = vi.mocked(api.inspect);
const mockedChat = vi.mocked(api.chat);
const mockedUpdateChatHistorySettings = vi.mocked(api.updateChatHistorySettings);

const HEALTH_PAYLOAD = {
  ok: true,
  openrouter_key_present: true,
  google_ai_studio_key_present: true,
  outbound_llm_blocked: false,
  risk_block_threshold: 80,
  prompt_attack_block_threshold: 0.8,
};

const RUNTIME_PAYLOAD = {
  force_cuda: false,
  cuda_available: true,
  cuda_device_name: 'NVIDIA RTX',
  masker: { backend: 'gliner', device: 'cuda', force_cuda: false },
  business_classifier: { device: 'cuda', model_name: 'business-model' },
  prompt_injection_classifier: { device: 'cuda', model_name: 'prompt-model' },
  pending_messages: {
    backend: 'memory+sqlite',
    ttl_seconds: 1800,
    pending_messages: 0,
    db_path: 'data/session_state.db',
  },
};

beforeEach(() => {
  window.HTMLElement.prototype.scrollIntoView = vi.fn();
  mockedHealth.mockResolvedValue(HEALTH_PAYLOAD);
  mockedGetRuntimeStatus.mockResolvedValue(RUNTIME_PAYLOAD);
  mockedGetChatHistorySettings.mockResolvedValue({
    chat_retention_hours: 24,
    default_chat_retention_hours: 24,
    deleted_count: 0,
    deleted_conversation_ids: [],
  });
  mockedListConversations.mockResolvedValue([]);
  mockedDeleteConversation.mockReset();
  mockedGetConversation.mockReset();
  mockedInspect.mockReset();
  mockedChat.mockReset();
  mockedUpdateChatHistorySettings.mockReset();
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('App', () => {
  it('renders sidebar history and loads a saved conversation', async () => {
    mockedListConversations.mockResolvedValueOnce([
      {
        id: 'conv-1',
        title: 'Thread One',
        created_at: '2026-03-17T10:00:00Z',
        updated_at: '2026-03-17T10:05:00Z',
        message_count: 2,
        last_message_preview: 'masked preview',
      },
    ]);
    mockedGetConversation.mockResolvedValueOnce({
      id: 'conv-1',
      title: 'Thread One',
      created_at: '2026-03-17T10:00:00Z',
      updated_at: '2026-03-17T10:05:00Z',
      message_count: 2,
      last_message_preview: 'masked preview',
      messages: [
        {
          id: 'msg-1',
          role: 'user',
          content: '<EMAIL_1>',
          status: 'submitted',
          created_at: '2026-03-17T10:00:00Z',
          labels: [],
          classification: {},
          reasons: [],
          provider: null,
          model: null,
          usage: null,
        },
        {
          id: 'msg-2',
          role: 'assistant',
          content: 'masked reply',
          status: 'completed',
          created_at: '2026-03-17T10:01:00Z',
          labels: [],
          classification: {},
          reasons: [],
          provider: 'openrouter',
          model: 'meta-llama/llama-3.3-70b-instruct:free',
          usage: null,
        },
      ],
    });

    render(<App />);

    const historyButton = await screen.findByText('Thread One');
    fireEvent.click(historyButton);

    await screen.findByText('masked reply');
    expect(screen.getByText('<EMAIL_1>')).toBeTruthy();
  });

  it('new chat clears the active transcript', async () => {
    mockedListConversations.mockResolvedValueOnce([
      {
        id: 'conv-1',
        title: 'Thread One',
        created_at: '2026-03-17T10:00:00Z',
        updated_at: '2026-03-17T10:05:00Z',
        message_count: 2,
        last_message_preview: 'masked preview',
      },
    ]);
    mockedGetConversation.mockResolvedValueOnce({
      id: 'conv-1',
      title: 'Thread One',
      created_at: '2026-03-17T10:00:00Z',
      updated_at: '2026-03-17T10:05:00Z',
      message_count: 2,
      last_message_preview: 'masked preview',
      messages: [
        {
          id: 'msg-1',
          role: 'assistant',
          content: 'masked reply',
          status: 'completed',
          created_at: '2026-03-17T10:01:00Z',
          labels: [],
          classification: {},
          reasons: [],
          provider: 'openrouter',
          model: 'meta-llama/llama-3.3-70b-instruct:free',
          usage: null,
        },
      ],
    });

    render(<App />);

    fireEvent.click(await screen.findByText('Thread One'));
    await screen.findByText('masked reply');

    fireEvent.click(screen.getByText('New Chat'));

    await screen.findByText('PII Prompt Inspector');
    expect(screen.queryByText('masked reply')).toBeNull();
  });

  it('shows runtime device info in settings', async () => {
    render(<App />);

    fireEvent.click(await screen.findByLabelText('Open settings'));

    await screen.findAllByText('GPU');
    expect(screen.getByText('NVIDIA RTX')).toBeTruthy();
  });

  it('saves the auto-delete retention from the settings page', async () => {
    mockedUpdateChatHistorySettings.mockResolvedValueOnce({
      chat_retention_hours: 48,
      default_chat_retention_hours: 24,
      deleted_count: 0,
      deleted_conversation_ids: [],
    });

    render(<App />);

    fireEvent.click(await screen.findByLabelText('Open settings'));
    fireEvent.change(await screen.findByLabelText('Auto delete hours'), { target: { value: '48' } });
    fireEvent.click(screen.getByText('Save auto-delete rule'));

    await waitFor(() => expect(mockedUpdateChatHistorySettings).toHaveBeenCalledWith(48));
    await screen.findByText('Saved. Chats now auto-delete after 48 hours of inactivity.');
  });

  it('creates a new persisted conversation after the first confirmed send', async () => {
    mockedListConversations
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: 'conv-1',
          title: 'Saved Draft',
          created_at: '2026-03-17T11:00:00Z',
          updated_at: '2026-03-17T11:01:00Z',
          message_count: 2,
          last_message_preview: 'masked reply',
        },
      ]);
    mockedInspect.mockResolvedValueOnce({
      message_id: 'inspect-1',
      conversation_id: null,
      masked_text: '<EMAIL_1>',
      pii_found: true,
      entities: [],
      entity_counts: { EMAIL: 1 },
      risk_score: 10,
      labels: ['ALLOW'],
      classification: { decision: 'ALLOW' },
      reasons: [],
      metrics: {},
    });
    mockedChat.mockResolvedValueOnce({
      message_id: 'inspect-1',
      conversation_id: 'conv-1',
      masked_response: 'masked reply',
      final_response: 'masked reply',
      model: 'meta-llama/llama-3.3-70b-instruct:free',
      provider: 'openrouter',
      usage: { prompt_tokens: 2, completion_tokens: 3, total_tokens: 5 },
    });

    render(<App />);

    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Email me at jane@example.com' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await screen.findByText('Inspection Summary');
    fireEvent.click(screen.getByText('Confirm & Send'));

    await screen.findByText('Saved Draft');
    await waitFor(() => expect(screen.getAllByText('masked reply').length).toBeGreaterThan(0));
    await waitFor(() => expect(mockedListConversations).toHaveBeenCalledTimes(2));
  });

  it('deletes a saved conversation after confirmation', async () => {
    mockedListConversations.mockResolvedValueOnce([
      {
        id: 'conv-1',
        title: 'Thread One',
        created_at: '2026-03-17T10:00:00Z',
        updated_at: '2026-03-17T10:05:00Z',
        message_count: 2,
        last_message_preview: 'masked preview',
      },
    ]);
    mockedDeleteConversation.mockResolvedValueOnce({
      ok: true,
      deleted: true,
      conversation_id: 'conv-1',
    });

    render(<App />);

    fireEvent.click(await screen.findByLabelText('Delete Thread One'));
    fireEvent.click(await screen.findByLabelText('Confirm delete Thread One'));

    await waitFor(() => expect(mockedDeleteConversation).toHaveBeenCalledWith('conv-1'));
    await waitFor(() => expect(screen.queryByText('Thread One')).toBeNull());
  });
});
