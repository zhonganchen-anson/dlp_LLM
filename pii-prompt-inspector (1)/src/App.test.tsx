import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import * as api from './api';

vi.mock('./api', () => ({
  adminLogin: vi.fn(),
  adminLogout: vi.fn(),
  chat: vi.fn(),
  deleteConversation: vi.fn(),
  getAdminSession: vi.fn(),
  getAdminSettings: vi.fn(),
  getConversation: vi.fn(),
  getRuntimeStatus: vi.fn(),
  health: vi.fn(),
  inspect: vi.fn(),
  listConversations: vi.fn(),
  updateAdminSettings: vi.fn(),
}));

const mockedHealth = vi.mocked(api.health);
const mockedListConversations = vi.mocked(api.listConversations);
const mockedDeleteConversation = vi.mocked(api.deleteConversation);
const mockedGetConversation = vi.mocked(api.getConversation);
const mockedGetRuntimeStatus = vi.mocked(api.getRuntimeStatus);
const mockedInspect = vi.mocked(api.inspect);
const mockedChat = vi.mocked(api.chat);
const mockedGetAdminSession = vi.mocked(api.getAdminSession);
const mockedAdminLogin = vi.mocked(api.adminLogin);
const mockedAdminLogout = vi.mocked(api.adminLogout);
const mockedGetAdminSettings = vi.mocked(api.getAdminSettings);
const mockedUpdateAdminSettings = vi.mocked(api.updateAdminSettings);

const HEALTH_PAYLOAD = {
  ok: true,
  openrouter_key_present: true,
  google_ai_studio_key_present: true,
  outbound_llm_blocked: false,
  risk_block_threshold: 80,
  prompt_attack_block_threshold: 0.8,
  prompt_injection_label_threshold: 0.5,
  business_thresholds: { warn: 40, review: 60, block: 80 },
  combined_thresholds: { warn: 40, review: 60, block: 80 },
  enabled_pii_labels: ['PERSON', 'EMAIL'],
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
  admin_settings: {
    chat_retention_hours: 24,
    enabled_pii_labels: ['PERSON', 'EMAIL'],
    prompt_injection_label_threshold: 0.5,
    prompt_attack_block_threshold: 0.8,
    business_thresholds: { warn: 40, review: 60, block: 80 },
    combined_thresholds: { warn: 40, review: 60, block: 80 },
    outbound_llm_enabled: true,
  },
};

function buildAdminSettingsResponse(chatRetentionHours = 24) {
  return {
    session: { authenticated: true, email: 'anson.chen@datacm.com' },
    settings: {
      chat_retention_hours: chatRetentionHours,
      enabled_pii_labels: ['PERSON', 'EMAIL'],
      prompt_injection_label_threshold: 0.5,
      prompt_attack_block_threshold: 0.8,
      business_thresholds: { warn: 40, review: 60, block: 80 },
      combined_thresholds: { warn: 40, review: 60, block: 80 },
      outbound_llm_enabled: true,
    },
    metadata: {
      allowed_pii_labels: ['PERSON', 'EMAIL', 'PHONE', 'ADDRESS'],
      defaults: {
        chat_retention_hours: 24,
        enabled_pii_labels: ['PERSON', 'EMAIL'],
        prompt_injection_label_threshold: 0.5,
        prompt_attack_block_threshold: 0.8,
        business_thresholds: { warn: 40, review: 60, block: 80 },
        combined_thresholds: { warn: 40, review: 60, block: 80 },
        outbound_llm_enabled: true,
      },
      bounds: {
        chat_retention_hours: { min: 1, max: 8760, step: 1 },
        prompt_injection_label_threshold: { min: 0, max: 1, step: 0.01 },
        prompt_attack_block_threshold: { min: 0, max: 1, step: 0.01 },
        business_thresholds: { min: 0, max: 100, step: 1 },
        combined_thresholds: { min: 0, max: 100, step: 1 },
      },
      updated_at: {
        chat_retention_hours: '2026-03-18T10:00:00Z',
        runtime_settings: '2026-03-18T10:00:00Z',
      },
    },
    deleted_count: 0,
    deleted_conversation_ids: [],
  };
}

beforeEach(() => {
  window.HTMLElement.prototype.scrollIntoView = vi.fn();
  mockedHealth.mockResolvedValue(HEALTH_PAYLOAD);
  mockedGetRuntimeStatus.mockResolvedValue(RUNTIME_PAYLOAD);
  mockedGetAdminSession.mockResolvedValue({ authenticated: false, email: null });
  mockedAdminLogin.mockResolvedValue({ authenticated: true, email: 'anson.chen@datacm.com' });
  mockedAdminLogout.mockResolvedValue({ authenticated: false, email: null });
  mockedGetAdminSettings.mockResolvedValue(buildAdminSettingsResponse());
  mockedUpdateAdminSettings.mockImplementation(async (settings) => ({
    ...buildAdminSettingsResponse(settings.chat_retention_hours),
    settings,
  }));
  mockedListConversations.mockResolvedValue([]);
  mockedDeleteConversation.mockReset();
  mockedGetConversation.mockReset();
  mockedInspect.mockReset();
  mockedChat.mockReset();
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

  it('supports admin login from the admin panel', async () => {
    render(<App />);

    fireEvent.click(await screen.findByLabelText('Open admin'));
    fireEvent.change(await screen.findByLabelText('Admin email'), {
      target: { value: 'ANSON.CHEN@datacm.com' },
    });
    fireEvent.change(screen.getByLabelText('Admin password'), {
      target: { value: 'Ysxcherie1234' },
    });
    fireEvent.click(screen.getByText('Sign in to Admin'));

    await waitFor(() =>
      expect(mockedAdminLogin).toHaveBeenCalledWith('ANSON.CHEN@datacm.com', 'Ysxcherie1234'),
    );
    await waitFor(() => expect(mockedGetAdminSettings).toHaveBeenCalled());
    await screen.findByText('Signed in as');
    expect(screen.getByText('anson.chen@datacm.com')).toBeTruthy();
  });

  it('saves admin settings from the admin panel', async () => {
    mockedGetAdminSession.mockResolvedValue({ authenticated: true, email: 'anson.chen@datacm.com' });
    mockedGetAdminSettings.mockResolvedValue(buildAdminSettingsResponse());
    mockedUpdateAdminSettings.mockResolvedValueOnce(buildAdminSettingsResponse(48));

    render(<App />);

    await waitFor(() => expect(mockedGetAdminSession).toHaveBeenCalled());
    fireEvent.click(await screen.findByLabelText('Open admin'));
    fireEvent.change(await screen.findByLabelText('Admin chat retention hours'), {
      target: { value: '48' },
    });
    fireEvent.click(screen.getByText('Save admin settings'));

    await waitFor(() =>
      expect(mockedUpdateAdminSettings).toHaveBeenCalledWith({
        chat_retention_hours: 48,
        enabled_pii_labels: ['PERSON', 'EMAIL'],
        prompt_injection_label_threshold: 0.5,
        prompt_attack_block_threshold: 0.8,
        business_thresholds: { warn: 40, review: 60, block: 80 },
        combined_thresholds: { warn: 40, review: 60, block: 80 },
        outbound_llm_enabled: true,
      }),
    );
    await screen.findByText('Saved admin settings. Changes apply immediately.');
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
