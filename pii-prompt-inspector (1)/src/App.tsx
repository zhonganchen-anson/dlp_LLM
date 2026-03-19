import { type ChangeEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock3,
  FileText,
  Image as ImageIcon,
  Loader2,
  Menu,
  Paperclip,
  Plus,
  ShieldCheck,
  Settings,
  Shield,
  Trash2,
  User,
  X,
} from 'lucide-react';
import {
  adminLogin,
  adminLogout,
  chat,
  deleteConversation,
  getAdminAuditEvents,
  getAdminSession,
  getAdminSettings,
  getConversation,
  getRuntimeStatus,
  health,
  inspect,
  listConversations,
  updateAdminSettings,
  type AdminSessionResponse,
  type AdminSettings,
  type AdminSettingsResponse,
  type ApiAttachment,
  type AuditEvent,
  type AuditEventsResponse,
  type ChatResponse,
  type ConversationSummary,
  type HealthResponse,
  type InspectResponse,
  type PersistedMessage,
  type RuntimeStatusResponse,
} from './api';
import { cn } from './lib/utils';

type AttachmentView = {
  name: string;
  type: string;
  size: number;
  url?: string;
};

type Message = {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  attachments?: AttachmentView[];
  inspectResult?: InspectResponse;
  isInspecting?: boolean;
  awaitingAction?: boolean;
  isSendingMasked?: boolean;
  persisted?: boolean;
  assistantResponse?: {
    final_response: string;
    model: string;
    provider?: string | null;
    usage?: Record<string, unknown> | null;
  };
};

type AppView = 'chat' | 'settings' | 'admin';
type AdminAuditFilter = 'ALL' | 'REVIEW' | 'BLOCK';

const DEFAULT_MODEL = 'google/gemini-3.1-flash-lite-preview';
const MAX_CHAT_RETENTION_HOURS = 24 * 365;
const AUDIT_LOG_LIMIT = 100;
const ATTACHMENT_INLINE_MAX_BYTES = 5 * 1024 * 1024;
const MODEL_OPTIONS = [
  { value: DEFAULT_MODEL, label: 'Google AI Studio - Gemini 3.1 Flash-Lite Preview' },
  { value: 'meta-llama/llama-3.3-70b-instruct:free', label: 'OpenRouter - Llama 3.3 70B (free)' },
  { value: 'google/gemini-3-pro-preview', label: 'Google AI Studio - Gemini 3 Pro Preview' },
  { value: 'google/gemini-3-flash-preview', label: 'Google AI Studio - Gemini 3 Flash Preview' },
  { value: 'google/gemini-2.5-flash', label: 'Google AI Studio - Gemini 2.5 Flash' },
] as const;

function getProviderFromModel(model: string): 'google_ai_studio' | 'openrouter' {
  return model.startsWith('google/') ? 'google_ai_studio' : 'openrouter';
}

function getProviderLabel(model: string): string {
  return getProviderFromModel(model) === 'google_ai_studio' ? 'Google AI Studio' : 'OpenRouter';
}

function getModelDisplayLabel(model: string): string {
  const option = MODEL_OPTIONS.find((item) => item.value === model);
  if (!option) {
    return model;
  }
  const parts = option.label.split(' - ');
  return parts[parts.length - 1] || option.label;
}

function formatUsage(usage?: Record<string, unknown> | null): string {
  if (!usage) {
    return 'Usage unavailable';
  }
  return `tokens: ${String(usage.prompt_tokens ?? '?')}/${String(usage.completion_tokens ?? '?')}, total ${String(
    usage.total_tokens ?? '?',
  )}`;
}

function formatDeviceLabel(device?: string | null): string {
  const normalized = (device || '').trim().toLowerCase();
  if (!normalized) {
    return 'Unknown';
  }
  if (normalized.startsWith('cuda') || normalized === 'gpu') {
    return 'GPU';
  }
  if (normalized === 'cpu') {
    return 'CPU';
  }
  return device || 'Unknown';
}

function formatRetentionLabel(hours: number): string {
  if (hours === 1) {
    return '1 hour';
  }
  return `${hours} hours`;
}

function formatTimestamp(value?: string | null): string {
  if (!value) {
    return 'Unavailable';
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return value;
  }
  return parsed.toLocaleString();
}

function formatAuditReason(reasonCode: string): string {
  const labels: Record<string, string> = {
    combined_risk_review: 'Review threshold reached',
    combined_risk_block: 'Block threshold reached at inspection',
    combined_risk_block_enforced: 'Blocked by combined risk policy',
    prompt_attack_block_enforced: 'Blocked by prompt-injection guardrail',
    outbound_llm_disabled: 'Blocked because outbound LLM is disabled',
  };
  return labels[reasonCode] ?? reasonCode.replace(/_/g, ' ');
}

function isRiskDecisionBlocked(result: InspectResponse, threshold: number): boolean {
  const action = String(result.classification?.action || result.classification?.decision || '').toUpperCase();
  return action === 'BLOCK' || result.risk_score >= threshold;
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== 'string') {
        reject(new Error(`Failed to encode ${file.name}`));
        return;
      }
      const [, base64 = ''] = reader.result.split(',', 2);
      resolve(base64);
    };
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function buildApiAttachments(files: File[]): Promise<{ attachments: ApiAttachment[]; skippedCount: number }> {
  const payloads = await Promise.all(
    files.map(async (file) => {
      const payload: ApiAttachment = { name: file.name, mime_type: file.type, size: file.size };
      if (file.size <= ATTACHMENT_INLINE_MAX_BYTES) {
        payload.content_base64 = await fileToBase64(file);
      }
      return payload;
    }),
  );
  return { attachments: payloads, skippedCount: payloads.filter((item) => !item.content_base64).length };
}

function mapPersistedMessage(message: PersistedMessage): Message {
  if (message.role === 'assistant') {
    return {
      id: message.id,
      role: 'assistant',
      content: '',
      persisted: true,
      assistantResponse: {
        final_response: message.content,
        model: message.model || 'masked-history',
        provider: message.provider,
        usage: message.usage ?? null,
      },
    };
  }
  return { id: message.id, role: message.role, content: message.content, persisted: true };
}

function buildAssistantMessage(response: ChatResponse): Message {
  return {
    id: `${Date.now()}-assistant`,
    role: 'assistant',
    content: '',
    assistantResponse: {
      final_response: response.final_response ?? response.masked_response,
      model: response.model,
      provider: response.provider,
      usage: response.usage ?? null,
    },
  };
}

export default function App() {
  const [activeView, setActiveView] = useState<AppView>('chat');
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversationSummaries, setConversationSummaries] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<File[]>([]);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isBusy, setIsBusy] = useState(false);
  const [isLoadingConversations, setIsLoadingConversations] = useState(true);
  const [isLoadingConversation, setIsLoadingConversation] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [healthInfo, setHealthInfo] = useState<HealthResponse | null>(null);
  const [healthStatus, setHealthStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [runtimeInfo, setRuntimeInfo] = useState<RuntimeStatusResponse | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [settingsNotice, setSettingsNotice] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingConversationId, setDeletingConversationId] = useState<string | null>(null);
  const [adminSession, setAdminSession] = useState<AdminSessionResponse>({ authenticated: false, email: null });
  const [, setAdminSessionStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [adminSettingsPayload, setAdminSettingsPayload] = useState<AdminSettingsResponse | null>(null);
  const [adminDraft, setAdminDraft] = useState<AdminSettings | null>(null);
  const [isLoadingAdminSettings, setIsLoadingAdminSettings] = useState(false);
  const [adminAuditPayload, setAdminAuditPayload] = useState<AuditEventsResponse | null>(null);
  const [adminAuditFilter, setAdminAuditFilter] = useState<AdminAuditFilter>('ALL');
  const [isLoadingAdminAudit, setIsLoadingAdminAudit] = useState(false);
  const [isSavingAdminSettings, setIsSavingAdminSettings] = useState(false);
  const [isAdminLoggingIn, setIsAdminLoggingIn] = useState(false);
  const [isAdminLoggingOut, setIsAdminLoggingOut] = useState(false);
  const [adminLoginEmail, setAdminLoginEmail] = useState('');
  const [adminLoginPassword, setAdminLoginPassword] = useState('');
  const [model, setModel] = useState(DEFAULT_MODEL);
  const [temperature, setTemperature] = useState(1.0);
  const [maxTokens, setMaxTokens] = useState(1000);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const messageEndRef = useRef<HTMLDivElement>(null);
  const viewVersionRef = useRef(0);

  useEffect(() => {
    void health()
      .then((payload) => {
        setHealthInfo(payload);
        setHealthStatus('ready');
      })
      .catch(() => setHealthStatus('error'));

    void getRuntimeStatus()
      .then((payload) => {
        setRuntimeInfo(payload);
        setRuntimeStatus('ready');
      })
      .catch(() => setRuntimeStatus('error'));

    void getAdminSession()
      .then((payload) => {
        setAdminSession(payload);
        setAdminSessionStatus('ready');
      })
      .catch(() => setAdminSessionStatus('error'));

    void (async () => {
      try {
        const conversations = await listConversations();
        setConversationSummaries(conversations);
      } catch (error) {
        setBannerError(error instanceof Error ? error.message : 'Failed to load saved chat history.');
      } finally {
        setIsLoadingConversations(false);
      }
    })();
  }, []);

  useEffect(() => {
    if (activeView === 'chat') {
      messageEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [activeView, messages]);

  const resetComposer = () => {
    setInput('');
    setAttachments([]);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const clearConversationState = () => {
    viewVersionRef.current += 1;
    setActiveConversationId(null);
    setMessages([]);
    setBannerError(null);
    setIsBusy(false);
    setIsLoadingConversation(false);
    resetComposer();
  };

  const startNewChat = () => {
    setActiveView('chat');
    setConfirmDeleteId(null);
    clearConversationState();
  };

  const syncDeletedConversations = (deletedIds: string[]) => {
    if (deletedIds.length === 0) {
      return;
    }
    const deletedSet = new Set(deletedIds);
    setConversationSummaries((prev) => prev.filter((conversation) => !deletedSet.has(conversation.id)));
    setConfirmDeleteId((prev) => (prev && deletedSet.has(prev) ? null : prev));
    if (activeConversationId && deletedSet.has(activeConversationId)) {
      clearConversationState();
    }
  };

  const refreshConversationList = async () => {
    const items = await listConversations();
    setConversationSummaries(items);
    if (activeConversationId && !items.some((conversation) => conversation.id === activeConversationId)) {
      clearConversationState();
    }
    return items;
  };

  const loadConversationThread = async (conversationId: string) => {
    viewVersionRef.current += 1;
    const requestVersion = viewVersionRef.current;
    setActiveView('chat');
    setConfirmDeleteId(null);
    setActiveConversationId(conversationId);
    setMessages([]);
    setBannerError(null);
    setIsBusy(false);
    setIsLoadingConversation(true);
    resetComposer();
    try {
      const detail = await getConversation(conversationId);
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      setMessages(detail.messages.map(mapPersistedMessage));
    } catch (error) {
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      setBannerError(error instanceof Error ? error.message : 'Failed to load conversation.');
      setActiveConversationId(null);
    } finally {
      if (requestVersion === viewVersionRef.current) {
        setIsLoadingConversation(false);
      }
    }
  };

  const setMessagePatch = (messageId: string, patch: Partial<Message>) => {
    setMessages((prev) => prev.map((message) => (message.id === messageId ? { ...message, ...patch } : message)));
  };

  const appendSystemMessage = (content: string) => {
    setMessages((prev) => [...prev, { id: `${Date.now()}-system`, role: 'system', content }]);
  };

  const handleInput = (e: ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  };

  const handleFileSelect = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setAttachments((prev) => [...prev, ...Array.from(e.target.files || [])]);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const refreshHealthAndRuntime = async () => {
    try {
      const [nextHealth, nextRuntime] = await Promise.all([health(), getRuntimeStatus()]);
      setHealthInfo(nextHealth);
      setHealthStatus('ready');
      setRuntimeInfo(nextRuntime);
      setRuntimeStatus('ready');
    } catch {
      setHealthStatus('error');
      setRuntimeStatus('error');
    }
  };

  const handleAdminUnauthorized = (message: string) => {
    setAdminSession({ authenticated: false, email: null });
    setAdminSettingsPayload(null);
    setAdminDraft(null);
    setAdminAuditPayload(null);
    setAdminLoginPassword('');
    setActiveView('admin');
    setBannerError(message);
  };

  const loadAdminSettingsState = async () => {
    setIsLoadingAdminSettings(true);
    try {
      const payload = await getAdminSettings();
      setAdminSession(payload.session);
      setAdminSettingsPayload(payload);
      setAdminDraft(payload.settings);
      syncDeletedConversations(payload.deleted_conversation_ids ?? []);
      if ((payload.deleted_count ?? 0) > 0) {
        await refreshConversationList();
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Failed to load admin settings.';
      if (detail.includes('Admin authentication required')) {
        handleAdminUnauthorized('Admin session expired. Sign in again.');
      } else {
        setBannerError(detail);
      }
    } finally {
      setIsLoadingAdminSettings(false);
    }
  };

  const loadAdminAuditState = async (nextFilter: AdminAuditFilter = adminAuditFilter) => {
    setIsLoadingAdminAudit(true);
    try {
      const payload = await getAdminAuditEvents({
        eventType: nextFilter,
        limit: AUDIT_LOG_LIMIT,
      });
      setAdminAuditPayload(payload);
      setAdminAuditFilter(nextFilter);
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Failed to load admin audit logs.';
      if (detail.includes('Admin authentication required')) {
        handleAdminUnauthorized('Admin session expired. Sign in again.');
      } else {
        setBannerError(detail);
      }
    } finally {
      setIsLoadingAdminAudit(false);
    }
  };

  const openSettingsPage = () => {
    setActiveView('settings');
    setBannerError(null);
    setSettingsNotice(null);
    setConfirmDeleteId(null);
  };

  const openAdminPage = () => {
    setActiveView('admin');
    setBannerError(null);
    setSettingsNotice(null);
    setConfirmDeleteId(null);
    if (adminSession.authenticated) {
      void loadAdminSettingsState();
      void loadAdminAuditState(adminAuditFilter);
    }
  };

  const closeDetailPage = () => {
    setActiveView('chat');
    setSettingsNotice(null);
  };

  const handleDeleteConversation = async (conversation: ConversationSummary) => {
    if (deletingConversationId) {
      return;
    }
    setDeletingConversationId(conversation.id);
    setBannerError(null);
    try {
      await deleteConversation(conversation.id);
      syncDeletedConversations([conversation.id]);
      setSettingsNotice(`Deleted "${conversation.title}".`);
    } catch (error) {
      setBannerError(error instanceof Error ? error.message : 'Failed to delete conversation.');
    } finally {
      setDeletingConversationId(null);
    }
  };

  const handleAdminLogin = async () => {
    if (!adminLoginEmail.trim() || !adminLoginPassword) {
      setBannerError('Enter the admin email and password.');
      return;
    }
    setIsAdminLoggingIn(true);
    setBannerError(null);
    setSettingsNotice(null);
    try {
      const payload = await adminLogin(adminLoginEmail, adminLoginPassword);
      setAdminSession(payload);
      setAdminSessionStatus('ready');
      setAdminLoginPassword('');
      setSettingsNotice(`Signed in as ${payload.email}.`);
      await Promise.all([loadAdminSettingsState(), loadAdminAuditState(adminAuditFilter)]);
    } catch (error) {
      setBannerError(error instanceof Error ? error.message : 'Failed to sign in to admin.');
    } finally {
      setIsAdminLoggingIn(false);
    }
  };

  const handleAdminLogout = async () => {
    setIsAdminLoggingOut(true);
    setBannerError(null);
    try {
      await adminLogout();
      setAdminSession({ authenticated: false, email: null });
      setAdminSettingsPayload(null);
      setAdminDraft(null);
      setAdminAuditPayload(null);
      setAdminLoginPassword('');
      setSettingsNotice('Admin session closed.');
    } catch (error) {
      setBannerError(error instanceof Error ? error.message : 'Failed to sign out.');
    } finally {
      setIsAdminLoggingOut(false);
    }
  };

  const handleAdminSave = async () => {
    if (!adminDraft) {
      return;
    }
    setIsSavingAdminSettings(true);
    setBannerError(null);
    setSettingsNotice(null);
    try {
      const payload = await updateAdminSettings(adminDraft);
      setAdminSession(payload.session);
      setAdminSettingsPayload(payload);
      setAdminDraft(payload.settings);
      syncDeletedConversations(payload.deleted_conversation_ids ?? []);
      await refreshConversationList();
      await refreshHealthAndRuntime();
      setSettingsNotice(
        payload.deleted_count && payload.deleted_count > 0
          ? `Saved admin settings. ${payload.deleted_count} expired conversation(s) were removed right away.`
          : 'Saved admin settings. Changes apply immediately.',
      );
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Failed to save admin settings.';
      if (detail.includes('Admin authentication required')) {
        handleAdminUnauthorized('Admin session expired. Sign in again.');
      } else {
        setBannerError(detail);
      }
    } finally {
      setIsSavingAdminSettings(false);
    }
  };

  const resetAdminDraft = () => {
    if (!adminSettingsPayload) {
      return;
    }
    setAdminDraft(adminSettingsPayload.settings);
  };

  const patchAdminThreshold = (
    group: 'business_thresholds' | 'combined_thresholds',
    key: 'warn' | 'review' | 'block',
    value: number,
  ) => {
    setAdminDraft((prev) =>
      prev
        ? {
            ...prev,
            [group]: {
              ...prev[group],
              [key]: value,
            },
          }
        : prev,
    );
  };

  const handleSend = async () => {
    if ((!input.trim() && attachments.length === 0) || isBusy || isLoadingConversation) {
      return;
    }

    const requestVersion = viewVersionRef.current;
    const messageId = `${Date.now()}-user`;
    const localAttachments = [...attachments];
    setBannerError(null);
    setMessages((prev) => [
      ...prev,
      {
        id: messageId,
        role: 'user',
        content: input,
        attachments: localAttachments.map((file) => ({
          name: file.name,
          type: file.type,
          size: file.size,
          url: file.type.startsWith('image/') ? URL.createObjectURL(file) : undefined,
        })),
        isInspecting: true,
      },
    ]);
    setIsBusy(true);
    const promptText = input;
    resetComposer();

    try {
      const { attachments: apiAttachments, skippedCount } = await buildApiAttachments(localAttachments);
      const inspected = await inspect(promptText, apiAttachments, activeConversationId ?? undefined);
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      setMessagePatch(messageId, {
        isInspecting: false,
        inspectResult: inspected,
        awaitingAction: true,
      });
      if (skippedCount > 0) {
        appendSystemMessage(`${skippedCount} attachment(s) exceeded 5MB and were not sent for extraction.`);
      }
    } catch (error) {
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      const detail = error instanceof Error ? error.message : 'Inspect failed.';
      setMessagePatch(messageId, { isInspecting: false });
      setBannerError(detail);
      appendSystemMessage(`Inspect failed: ${detail}`);
    } finally {
      if (requestVersion === viewVersionRef.current) {
        setIsBusy(false);
      }
    }
  };

  const handleChatAction = async (message: Message) => {
    if (!message.inspectResult || message.isSendingMasked) {
      return;
    }
    const requestVersion = viewVersionRef.current;
    setBannerError(null);
    setIsBusy(true);
    setMessagePatch(message.id, { isSendingMasked: true });
    try {
      const response = await chat(message.inspectResult.message_id, true, {
        model,
        temperature,
        max_tokens: maxTokens,
      });
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      if (response.conversation_id) {
        setActiveConversationId(response.conversation_id);
      }
      setMessages((prev) => [...prev, buildAssistantMessage(response)]);
      setMessagePatch(message.id, { awaitingAction: false, isSendingMasked: false });
      await refreshConversationList();
    } catch (error) {
      if (requestVersion !== viewVersionRef.current) {
        return;
      }
      const detail = error instanceof Error ? error.message : 'Chat failed.';
      setMessagePatch(message.id, { isSendingMasked: false });
      setBannerError(detail);
      appendSystemMessage(`Chat failed: ${detail}`);
    } finally {
      if (requestVersion === viewVersionRef.current) {
        setIsBusy(false);
      }
    }
  };

  const selectedProviderLabel = getProviderLabel(model);
  const selectedModelLabel = getModelDisplayLabel(model);
  const selectedProviderKeyPresent =
    healthInfo !== null &&
    (getProviderFromModel(model) === 'google_ai_studio'
      ? Boolean(healthInfo.google_ai_studio_key_present)
      : Boolean(healthInfo.openrouter_key_present));
  const adminMetadata = adminSettingsPayload?.metadata ?? null;
  const adminSettings = adminSettingsPayload?.settings ?? null;
  const adminAuditSummary = adminAuditPayload?.summary ?? null;
  const adminEmail = adminSession.email ?? null;
  const adminBounds = adminMetadata?.bounds;
  const adminDraftJson = adminDraft ? JSON.stringify(adminDraft) : '';
  const adminSettingsJson = adminSettings ? JSON.stringify(adminSettings) : '';
  const adminDirty = Boolean(adminDraft && adminSettings && adminDraftJson !== adminSettingsJson);

  const renderHistoryList = () => {
    if (isLoadingConversations) {
      return (
        <div className="flex items-center gap-2 px-3 py-4 text-sm text-gray-500">
          <Loader2 className="h-4 w-4 animate-spin" />
          Loading history...
        </div>
      );
    }

    if (conversationSummaries.length === 0) {
      return <div className="px-3 py-4 text-sm text-gray-500">No saved conversations yet.</div>;
    }

    return (
      <AnimatePresence initial={false}>
        {conversationSummaries.map((conversation) => {
          const isConfirmingDelete = confirmDeleteId === conversation.id;
          const isDeletingConversation = deletingConversationId === conversation.id;
          return (
            <motion.div
              key={conversation.id}
              layout
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10, scale: 0.97, height: 0, marginBottom: 0 }}
              transition={{ duration: 0.2, ease: 'easeOut' }}
              className="overflow-hidden"
            >
              <div
                className={cn(
                  'relative rounded-xl border transition-colors',
                  activeConversationId === conversation.id && activeView === 'chat'
                    ? 'border-white/20 bg-white/10'
                    : 'border-transparent hover:border-white/10 hover:bg-white/5',
                )}
              >
                <button
                  onClick={() => {
                    void loadConversationThread(conversation.id);
                  }}
                  className="w-full rounded-xl px-3 py-3 pr-28 text-left"
                >
                  <div className="truncate text-sm font-medium">{conversation.title}</div>
                  <div className="mt-1 line-clamp-2 text-xs text-gray-500">
                    {conversation.last_message_preview || 'Masked conversation history'}
                  </div>
                </button>

                <div className="absolute right-2 top-2 z-10 flex items-center gap-1">
                  <AnimatePresence initial={false} mode="wait">
                    {isConfirmingDelete ? (
                      <motion.div
                        key={`${conversation.id}-confirm`}
                        initial={{ opacity: 0, scale: 0.96, x: 10 }}
                        animate={{ opacity: 1, scale: 1, x: 0 }}
                        exit={{ opacity: 0, scale: 0.96, x: 10 }}
                        transition={{ duration: 0.15 }}
                        className="flex items-center gap-1"
                      >
                        <button
                          aria-label={`Confirm delete ${conversation.title}`}
                          onClick={(event) => {
                            event.stopPropagation();
                            void handleDeleteConversation(conversation);
                          }}
                          disabled={isDeletingConversation}
                          className="rounded-md bg-red-600 px-2 py-1 text-xs text-white hover:bg-red-500 disabled:opacity-60"
                        >
                          {isDeletingConversation ? (
                            <span className="inline-flex items-center gap-1">
                              <Loader2 className="h-3 w-3 animate-spin" />
                              Deleting
                            </span>
                          ) : (
                            'Delete'
                          )}
                        </button>
                        <button
                          aria-label={`Cancel delete ${conversation.title}`}
                          onClick={(event) => {
                            event.stopPropagation();
                            setConfirmDeleteId(null);
                          }}
                          disabled={isDeletingConversation}
                          className="rounded-md border border-white/10 bg-[#222222] px-2 py-1 text-xs text-gray-300 hover:bg-white/10 disabled:opacity-60"
                        >
                          Cancel
                        </button>
                      </motion.div>
                    ) : (
                      <motion.button
                        key={`${conversation.id}-delete`}
                        aria-label={`Delete ${conversation.title}`}
                        onClick={(event) => {
                          event.stopPropagation();
                          setBannerError(null);
                          setSettingsNotice(null);
                          setConfirmDeleteId(conversation.id);
                        }}
                        initial={{ opacity: 0, scale: 0.96 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.96 }}
                        transition={{ duration: 0.15 }}
                        className="rounded-md border border-transparent bg-white/5 p-2 text-gray-400 hover:border-red-500/30 hover:bg-red-500/10 hover:text-red-200"
                      >
                        <Trash2 className="h-4 w-4" />
                      </motion.button>
                    )}
                  </AnimatePresence>
                </div>
              </div>
            </motion.div>
          );
        })}
      </AnimatePresence>
    );
  };

  const renderSettingsPage = () => (
    <motion.div
      key="settings-page"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -16 }}
      transition={{ duration: 0.2, ease: 'easeOut' }}
      className="mx-auto max-w-4xl space-y-6"
    >
      <div className="space-y-2">
        <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs uppercase tracking-[0.18em] text-gray-400">
          <Settings className="h-3.5 w-3.5" />
          Settings
        </div>
        <h1 className="text-3xl font-semibold text-white">Model defaults</h1>
        <p className="max-w-2xl text-sm text-gray-400">
          These defaults apply when a user confirms sending a masked prompt upstream. Admin-only controls live in the
          separate Admin panel.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1.1fr_0.9fr]">
        <section className="space-y-4 rounded-3xl border border-white/10 bg-[#191919] p-6">
          <div>
            <h2 className="text-lg font-semibold text-white">Provider defaults</h2>
            <p className="mt-1 text-sm text-gray-400">Set the provider model and generation defaults for confirmed sends.</p>
          </div>

          <label className="flex flex-col gap-1 text-xs text-gray-400">
            Model
            <select
              value={model}
              onChange={(event) => setModel(event.target.value)}
              className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
            >
              {MODEL_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs text-gray-400">
            Temperature
            <input
              value={temperature}
              onChange={(event) => setTemperature(Number(event.target.value))}
              type="number"
              min={0}
              max={2}
              step={0.1}
              className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
            />
          </label>

          <label className="flex flex-col gap-1 text-xs text-gray-400">
            Max tokens
            <input
              value={maxTokens}
              onChange={(event) => setMaxTokens(Number(event.target.value))}
              type="number"
              min={32}
              max={4096}
              step={32}
              className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
            />
          </label>
        </section>

        <section className="space-y-4 rounded-3xl border border-white/10 bg-[#191919] p-6">
          <div>
            <h2 className="text-lg font-semibold text-white">Access model</h2>
            <p className="mt-1 text-sm text-gray-400">
              Conversation retention, PII mask categories, and guardrail thresholds are now restricted to the Admin panel.
            </p>
          </div>
          <div className="rounded-2xl border border-emerald-500/20 bg-emerald-500/10 p-4 text-sm text-emerald-100">
            Open Admin to sign in with the configured admin email and password before changing protected runtime controls.
          </div>
        </section>
      </div>
    </motion.div>
  );

  const renderAdminPage = () => (
    <motion.div
      key="admin-page"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -16 }}
      transition={{ duration: 0.2, ease: 'easeOut' }}
      className="mx-auto max-w-5xl space-y-6"
    >
      <div className="space-y-2">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-xs uppercase tracking-[0.18em] text-emerald-200">
          <ShieldCheck className="h-3.5 w-3.5" />
          Admin Panel
        </div>
        <h1 className="text-3xl font-semibold text-white">Protected runtime controls</h1>
        <p className="max-w-3xl text-sm text-gray-400">
          Authentication, auto-delete history, GLiNER masking categories, and runtime guardrail thresholds are managed here
          and applied immediately.
        </p>
      </div>

      {!adminSession.authenticated ? (
        <section className="mx-auto max-w-xl rounded-3xl border border-white/10 bg-[#191919] p-6">
          <div className="mb-5">
            <h2 className="text-lg font-semibold text-white">Admin sign-in</h2>
            <p className="mt-1 text-sm text-gray-400">
              Admin email matching is case-insensitive. Password matching is case-sensitive.
            </p>
          </div>
          <div className="space-y-4">
            <label className="flex flex-col gap-2 text-sm text-gray-300">
              Email
              <input
                aria-label="Admin email"
                value={adminLoginEmail}
                onChange={(event) => setAdminLoginEmail(event.target.value)}
                className="rounded-xl border border-white/10 bg-[#242424] px-3 py-3 text-base text-white outline-none focus:border-emerald-500/40"
                autoComplete="username"
              />
            </label>
            <label className="flex flex-col gap-2 text-sm text-gray-300">
              Password
              <input
                aria-label="Admin password"
                type="password"
                value={adminLoginPassword}
                onChange={(event) => setAdminLoginPassword(event.target.value)}
                className="rounded-xl border border-white/10 bg-[#242424] px-3 py-3 text-base text-white outline-none focus:border-emerald-500/40"
                autoComplete="current-password"
              />
            </label>
            <button
              onClick={() => {
                void handleAdminLogin();
              }}
              disabled={isAdminLoggingIn}
              className="rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {isAdminLoggingIn ? (
                <span className="inline-flex items-center gap-2">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Signing in
                </span>
              ) : (
                'Sign in to Admin'
              )}
            </button>
          </div>
        </section>
      ) : isLoadingAdminSettings ? (
        <div className="mt-24 text-center text-gray-400">
          <Loader2 className="mx-auto mb-3 h-8 w-8 animate-spin text-emerald-500" />
          Loading admin settings...
        </div>
      ) : !adminDraft || !adminMetadata ? (
        <section className="rounded-3xl border border-white/10 bg-[#191919] p-6 text-sm text-gray-300">
          No admin settings available.
        </section>
      ) : (
        <>
          <div className="grid gap-4 lg:grid-cols-[1.05fr_0.95fr]">
            <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-white">Authentication</h2>
                  <p className="mt-1 text-sm text-gray-400">This session is using backend-enforced admin access.</p>
                </div>
                <div className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-200">
                  Authenticated
                </div>
              </div>
              <div className="mt-5 rounded-2xl border border-white/10 bg-[#202020] p-4">
                <div className="text-xs uppercase tracking-[0.18em] text-gray-500">Signed in as</div>
                <div className="mt-2 text-sm text-white">{adminEmail}</div>
              </div>
              <div className="mt-5 flex flex-wrap gap-3">
                <button
                  onClick={() => {
                    void handleAdminLogout();
                  }}
                  disabled={isAdminLoggingOut}
                  className="rounded-xl border border-white/10 bg-white/5 px-4 py-2.5 text-sm text-gray-300 hover:bg-white/10 disabled:opacity-50"
                >
                  {isAdminLoggingOut ? (
                    <span className="inline-flex items-center gap-2">
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Signing out
                    </span>
                  ) : (
                    'Sign out'
                  )}
                </button>
              </div>
            </section>

            <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h2 className="text-lg font-semibold text-white">Auto-delete history</h2>
                  <p className="mt-1 text-sm text-gray-400">Retention is measured from the latest activity on each conversation.</p>
                </div>
                <Clock3 className="mt-1 h-5 w-5 text-gray-500" />
              </div>
              <label className="mt-6 flex flex-col gap-2 text-sm text-gray-300">
                Delete chats after
                <input
                  aria-label="Admin chat retention hours"
                  type="number"
                  min={adminBounds?.chat_retention_hours.min ?? 1}
                  max={adminBounds?.chat_retention_hours.max ?? MAX_CHAT_RETENTION_HOURS}
                  step={adminBounds?.chat_retention_hours.step ?? 1}
                  value={adminDraft.chat_retention_hours}
                  onChange={(event) =>
                    setAdminDraft((prev) =>
                      prev
                        ? {
                            ...prev,
                            chat_retention_hours: Number(event.target.value),
                          }
                        : prev,
                    )
                  }
                  className="rounded-xl border border-white/10 bg-[#242424] px-3 py-3 text-base text-white outline-none focus:border-emerald-500/40"
                />
              </label>
              <div className="mt-3 text-sm text-gray-400">Current retention: {formatRetentionLabel(adminDraft.chat_retention_hours)}</div>
            </section>
          </div>

          <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-white">PII mask categories</h2>
                <p className="mt-1 text-sm text-gray-400">Choose which canonical GLiNER categories remain masked in both model and regex fallback modes.</p>
              </div>
              <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs text-gray-300">
                {adminDraft.enabled_pii_labels.length} enabled
              </div>
            </div>
            <div className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {adminMetadata.allowed_pii_labels.map((label) => {
                const checked = adminDraft.enabled_pii_labels.includes(label);
                return (
                  <label
                    key={label}
                    className={cn(
                      'flex items-center justify-between rounded-2xl border px-4 py-3 text-sm transition-colors',
                      checked ? 'border-emerald-500/30 bg-emerald-500/10 text-white' : 'border-white/10 bg-[#202020] text-gray-300',
                    )}
                  >
                    <span>{label}</span>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(event) => {
                        setAdminDraft((prev) => {
                          if (!prev) {
                            return prev;
                          }
                          const next = event.target.checked
                            ? [...prev.enabled_pii_labels, label]
                            : prev.enabled_pii_labels.filter((item) => item !== label);
                          return {
                            ...prev,
                            enabled_pii_labels: adminMetadata.allowed_pii_labels.filter((item) => next.includes(item)),
                          };
                        });
                      }}
                    />
                  </label>
                );
              })}
            </div>
          </section>

          <div className="grid gap-4 xl:grid-cols-3">
            <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
              <div>
                <h2 className="text-lg font-semibold text-white">Prompt injection</h2>
                <p className="mt-1 text-sm text-gray-400">Tune inspection labeling and outbound blocking for prompt-attack signals.</p>
              </div>
              <div className="mt-6 space-y-4">
                <label className="flex flex-col gap-2 text-sm text-gray-300">
                  Prompt injection label threshold
                  <input
                    type="number"
                    aria-label="Prompt injection label threshold"
                    min={adminBounds?.prompt_injection_label_threshold.min ?? 0}
                    max={adminBounds?.prompt_injection_label_threshold.max ?? 1}
                    step={adminBounds?.prompt_injection_label_threshold.step ?? 0.01}
                    value={adminDraft.prompt_injection_label_threshold}
                    onChange={(event) =>
                      setAdminDraft((prev) =>
                        prev
                          ? {
                              ...prev,
                              prompt_injection_label_threshold: Number(event.target.value),
                            }
                          : prev,
                      )
                    }
                    className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
                  />
                </label>
                <label className="flex flex-col gap-2 text-sm text-gray-300">
                  Prompt attack block threshold
                  <input
                    type="number"
                    aria-label="Prompt attack block threshold"
                    min={adminBounds?.prompt_attack_block_threshold.min ?? 0}
                    max={adminBounds?.prompt_attack_block_threshold.max ?? 1}
                    step={adminBounds?.prompt_attack_block_threshold.step ?? 0.01}
                    value={adminDraft.prompt_attack_block_threshold}
                    onChange={(event) =>
                      setAdminDraft((prev) =>
                        prev
                          ? {
                              ...prev,
                              prompt_attack_block_threshold: Number(event.target.value),
                            }
                          : prev,
                      )
                    }
                    className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
                  />
                </label>
              </div>
            </section>

            <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
              <div>
                <h2 className="text-lg font-semibold text-white">Business risk</h2>
                <p className="mt-1 text-sm text-gray-400">These thresholds determine the business classifier action bands.</p>
              </div>
              <div className="mt-6 space-y-4">
                {(['warn', 'review', 'block'] as const).map((key) => (
                  <label key={key} className="flex flex-col gap-2 text-sm text-gray-300">
                    {`Business ${key} threshold`}
                    <input
                      type="number"
                      aria-label={`Business ${key} threshold`}
                      min={adminBounds?.business_thresholds.min ?? 0}
                      max={adminBounds?.business_thresholds.max ?? 100}
                      step={adminBounds?.business_thresholds.step ?? 1}
                      value={adminDraft.business_thresholds[key]}
                      onChange={(event) => patchAdminThreshold('business_thresholds', key, Number(event.target.value))}
                      className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
                    />
                  </label>
                ))}
              </div>
            </section>

            <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
              <div>
                <h2 className="text-lg font-semibold text-white">Combined risk and ops</h2>
                <p className="mt-1 text-sm text-gray-400">Combined risk thresholds govern the final inspect action and chat blocking behavior.</p>
              </div>
              <div className="mt-6 space-y-4">
                {(['warn', 'review', 'block'] as const).map((key) => (
                  <label key={key} className="flex flex-col gap-2 text-sm text-gray-300">
                    {`Combined ${key} threshold`}
                    <input
                      type="number"
                      aria-label={`Combined ${key} threshold`}
                      min={adminBounds?.combined_thresholds.min ?? 0}
                      max={adminBounds?.combined_thresholds.max ?? 100}
                      step={adminBounds?.combined_thresholds.step ?? 1}
                      value={adminDraft.combined_thresholds[key]}
                      onChange={(event) => patchAdminThreshold('combined_thresholds', key, Number(event.target.value))}
                      className="rounded-xl bg-[#2A2A2A] px-3 py-2.5 text-sm text-white"
                    />
                  </label>
                ))}
                <label className="flex items-center justify-between rounded-2xl border border-white/10 bg-[#202020] px-4 py-3 text-sm text-gray-300">
                  <span>Allow outbound LLM calls</span>
                  <input
                    type="checkbox"
                    aria-label="Outbound LLM enabled"
                    checked={adminDraft.outbound_llm_enabled}
                    onChange={(event) =>
                      setAdminDraft((prev) =>
                        prev
                          ? {
                              ...prev,
                              outbound_llm_enabled: event.target.checked,
                            }
                          : prev,
                      )
                    }
                  />
                </label>
              </div>
            </section>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => {
                void handleAdminSave();
              }}
              disabled={!adminDirty || isSavingAdminSettings}
              className="rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {isSavingAdminSettings ? (
                <span className="inline-flex items-center gap-2">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Saving
                </span>
              ) : (
                'Save admin settings'
              )}
            </button>
            <button
              onClick={resetAdminDraft}
              disabled={!adminDirty}
              className="rounded-xl border border-white/10 bg-white/5 px-4 py-2.5 text-sm text-gray-300 hover:bg-white/10 disabled:opacity-50"
            >
              Reset changes
            </button>
            <div className="text-sm text-gray-400">Changes apply immediately.</div>
          </div>

          <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-white">Audit log</h2>
                <p className="mt-1 max-w-3xl text-sm text-gray-400">
                  Durable local records of reviewed prompts and blocked activity. Excerpts stay masked for safe auditing.
                </p>
              </div>
              <button
                onClick={() => {
                  void loadAdminAuditState(adminAuditFilter);
                }}
                disabled={isLoadingAdminAudit}
                className="rounded-xl border border-white/10 bg-white/5 px-4 py-2.5 text-sm text-gray-300 hover:bg-white/10 disabled:opacity-50"
              >
                {isLoadingAdminAudit ? (
                  <span className="inline-flex items-center gap-2">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Refreshing
                  </span>
                ) : (
                  'Refresh logs'
                )}
              </button>
            </div>

            <div className="mt-6 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
              <div className="rounded-2xl border border-white/10 bg-[#202020] px-4 py-4">
                <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Total Events</div>
                <div className="mt-2 text-2xl font-semibold text-white">{adminAuditSummary?.total_events ?? 0}</div>
              </div>
              <div className="rounded-2xl border border-amber-500/20 bg-amber-500/10 px-4 py-4">
                <div className="text-[10px] uppercase tracking-[0.18em] text-amber-200/80">Review Events</div>
                <div className="mt-2 text-2xl font-semibold text-amber-100">{adminAuditSummary?.review_events ?? 0}</div>
              </div>
              <div className="rounded-2xl border border-red-500/20 bg-red-500/10 px-4 py-4">
                <div className="text-[10px] uppercase tracking-[0.18em] text-red-200/80">Block Events</div>
                <div className="mt-2 text-2xl font-semibold text-red-100">{adminAuditSummary?.block_events ?? 0}</div>
              </div>
              <div className="rounded-2xl border border-white/10 bg-[#202020] px-4 py-4">
                <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Last Event</div>
                <div className="mt-2 text-sm text-white">{formatTimestamp(adminAuditSummary?.last_event_at)}</div>
              </div>
            </div>

            <div className="mt-6 flex flex-wrap items-center gap-2">
              {(['ALL', 'REVIEW', 'BLOCK'] as const).map((filter) => (
                <button
                  key={filter}
                  onClick={() => {
                    void loadAdminAuditState(filter);
                  }}
                  disabled={isLoadingAdminAudit && adminAuditFilter === filter}
                  className={cn(
                    'rounded-full border px-3 py-1.5 text-xs uppercase tracking-[0.18em] transition-colors disabled:opacity-60',
                    adminAuditFilter === filter
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                      : 'border-white/10 bg-white/5 text-gray-400 hover:bg-white/10',
                  )}
                >
                  {filter}
                </button>
              ))}
              <div className="text-xs text-gray-500">Showing up to {AUDIT_LOG_LIMIT} recent events.</div>
            </div>

            {isLoadingAdminAudit ? (
              <div className="mt-6 inline-flex items-center gap-2 text-sm text-gray-400">
                <Loader2 className="h-4 w-4 animate-spin" />
                Loading audit events...
              </div>
            ) : !adminAuditPayload || adminAuditPayload.events.length === 0 ? (
              <div className="mt-6 rounded-2xl border border-dashed border-white/10 bg-[#202020] px-4 py-5 text-sm text-gray-400">
                No audit events recorded for this filter yet.
              </div>
            ) : (
              <div className="mt-6 space-y-3">
                {adminAuditPayload.events.map((event: AuditEvent) => {
                  const classification = event.classification ?? {};
                  const topLabel =
                    typeof classification['top_label'] === 'string' ? String(classification['top_label']) : null;
                  const riskAction =
                    typeof classification['audit_risk_action'] === 'string'
                      ? String(classification['audit_risk_action'])
                      : typeof classification['action'] === 'string'
                        ? String(classification['action'])
                        : typeof classification['decision'] === 'string'
                          ? String(classification['decision'])
                          : null;
                  const promptAttackProbability =
                    typeof classification['prompt_attack_probability'] === 'number'
                      ? classification['prompt_attack_probability']
                      : typeof classification['audit_prompt_attack_probability'] === 'number'
                        ? classification['audit_prompt_attack_probability']
                        : null;
                  return (
                    <div key={event.id} className="rounded-2xl border border-white/10 bg-[#202020] p-4">
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="space-y-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              className={cn(
                                'rounded-full border px-2.5 py-1 text-[11px] font-medium uppercase tracking-[0.18em]',
                                event.event_type === 'BLOCK'
                                  ? 'border-red-500/30 bg-red-500/10 text-red-200'
                                  : 'border-amber-500/30 bg-amber-500/10 text-amber-200',
                              )}
                            >
                              {event.event_type}
                            </span>
                            <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] uppercase tracking-[0.18em] text-gray-400">
                              {event.stage}
                            </span>
                            <span className="text-xs text-gray-500">{formatTimestamp(event.created_at)}</span>
                          </div>
                          <div className="text-sm font-medium text-white">{formatAuditReason(event.reason_code)}</div>
                          <div className="text-xs text-gray-400">
                            message {event.message_id ?? 'n/a'} | conversation {event.conversation_id ?? 'pending'}
                          </div>
                        </div>
                        <div className="text-right text-xs text-gray-400">
                          <div>Risk score: {typeof event.risk_score === 'number' ? event.risk_score : 'n/a'}</div>
                          <div>Action: {riskAction ?? event.event_type}</div>
                          <div>Provider: {event.provider ?? 'n/a'}</div>
                          <div>Model: {event.model ?? 'n/a'}</div>
                        </div>
                      </div>

                      <div className="mt-4 grid gap-3 lg:grid-cols-[1.3fr_0.7fr]">
                        <div className="rounded-xl border border-white/10 bg-[#181818] p-3">
                          <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Masked Prompt Excerpt</div>
                          <pre className="mt-2 whitespace-pre-wrap text-xs text-gray-300">
                            {event.content_masked_excerpt || '(empty masked prompt)'}
                          </pre>
                        </div>
                        <div className="space-y-3">
                          <div className="rounded-xl border border-white/10 bg-[#181818] p-3 text-xs text-gray-300">
                            <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Signals</div>
                            <div className="mt-2">Top label: {topLabel ?? 'n/a'}</div>
                            <div className="mt-1">
                              Prompt attack probability:{' '}
                              {typeof promptAttackProbability === 'number'
                                ? promptAttackProbability.toFixed(3)
                                : 'n/a'}
                            </div>
                            <div className="mt-1">Labels: {event.labels?.join(', ') || 'none'}</div>
                          </div>
                          <details className="rounded-xl border border-white/10 bg-[#181818] p-3 text-xs text-gray-300">
                            <summary className="cursor-pointer font-medium text-gray-200">Reason trail</summary>
                            <div className="mt-2 space-y-1">
                              {(event.reasons ?? []).length > 0 ? (
                                (event.reasons ?? []).map((reason, index) => (
                                  <div key={`${event.id}-reason-${index}`}>{reason}</div>
                                ))
                              ) : (
                                <div className="text-gray-500">No additional reasons recorded.</div>
                              )}
                            </div>
                          </details>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </>
      )}
    </motion.div>
  );

  const renderRuntimeCards = () => (
    <section className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
      <div className="rounded-2xl border border-white/10 bg-[#191919] px-4 py-4">
        <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Masking</div>
        <div className="mt-2 text-sm text-white">
          {runtimeStatus === 'ready' ? formatDeviceLabel(runtimeInfo?.masker.device) : 'Loading...'}
        </div>
        <div className="mt-1 text-xs text-gray-400">backend {runtimeInfo?.masker.backend ?? 'unknown'}</div>
      </div>
      <div className="rounded-2xl border border-white/10 bg-[#191919] px-4 py-4">
        <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Business Risk</div>
        <div className="mt-2 text-sm text-white">
          {runtimeStatus === 'ready' ? formatDeviceLabel(runtimeInfo?.business_classifier.device) : 'Loading...'}
        </div>
        <div className="mt-1 truncate text-xs text-gray-400">
          {runtimeInfo?.business_classifier.model_name ?? 'unknown model'}
        </div>
      </div>
      <div className="rounded-2xl border border-white/10 bg-[#191919] px-4 py-4">
        <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Prompt Injection</div>
        <div className="mt-2 text-sm text-white">
          {runtimeStatus === 'ready'
            ? formatDeviceLabel(runtimeInfo?.prompt_injection_classifier.device)
            : 'Loading...'}
        </div>
        <div className="mt-1 truncate text-xs text-gray-400">
          {runtimeInfo?.prompt_injection_classifier.model_name ?? 'unknown model'}
        </div>
      </div>
      <div className="rounded-2xl border border-white/10 bg-[#191919] px-4 py-4">
        <div className="text-[10px] uppercase tracking-[0.18em] text-gray-500">Runtime</div>
        <div className="mt-2 text-sm text-white">
          {runtimeInfo?.cuda_device_name ?? (runtimeInfo?.cuda_available ? 'CUDA available' : 'CUDA unavailable')}
        </div>
        <div className="mt-1 text-xs text-gray-400">
          {runtimeInfo?.force_cuda ? 'Forced CUDA enabled' : 'Auto device selection'}
        </div>
      </div>
    </section>
  );

  const renderChatPage = () => (
    <motion.div
      key="chat-page"
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -16 }}
      transition={{ duration: 0.2, ease: 'easeOut' }}
      className="mx-auto max-w-3xl space-y-6 pb-32"
    >
      {isLoadingConversation ? (
        <div className="mt-32 text-center text-gray-400">
          <Loader2 className="mx-auto mb-3 h-8 w-8 animate-spin text-emerald-500" />
          Loading conversation...
        </div>
      ) : messages.length === 0 ? (
        <div className="mt-32 space-y-4 text-center">
          <Shield className="mx-auto h-10 w-10 text-emerald-500" />
          <h1 className="text-2xl font-semibold">PII Prompt Inspector</h1>
          <p className="mx-auto max-w-md text-gray-400">
            Start a new masked chat or reopen one from the sidebar. Saved history remains masked-only.
          </p>
        </div>
      ) : (
        messages.map((message) => {
          const promptAttackProbability = message.inspectResult?.classification?.prompt_attack_probability;
          const riskThreshold = typeof healthInfo?.risk_block_threshold === 'number' ? healthInfo.risk_block_threshold : 80;
          const promptThreshold =
            typeof healthInfo?.prompt_attack_block_threshold === 'number'
              ? healthInfo.prompt_attack_block_threshold
              : 0.8;
          const blockedByPolicy =
            Boolean(healthInfo?.outbound_llm_blocked) ||
            (!!message.inspectResult && isRiskDecisionBlocked(message.inspectResult, riskThreshold)) ||
            (!!message.inspectResult &&
              typeof promptAttackProbability === 'number' &&
              promptAttackProbability >= promptThreshold);

          return (
            <div key={message.id} className="space-y-2">
              <div className={cn('flex gap-3', message.role === 'user' ? 'justify-end' : 'justify-start')}>
                {message.role !== 'user' && (
                  <div className="mt-1 flex h-8 w-8 items-center justify-center rounded-full bg-emerald-500/20">
                    {message.role === 'assistant' ? (
                      <Bot className="h-5 w-5 text-emerald-500" />
                    ) : (
                      <AlertTriangle className="h-5 w-5 text-red-300" />
                    )}
                  </div>
                )}
                <div
                  className={cn(
                    'max-w-[85%] rounded-2xl px-5 py-3.5',
                    message.role === 'user' ? 'bg-[#2F2F2F]' : 'bg-transparent',
                  )}
                >
                  {message.attachments?.length ? (
                    <div className="mb-3 flex flex-wrap gap-2">
                      {message.attachments.map((file, index) => (
                        <div
                          key={`${message.id}-${index}`}
                          className="flex items-center gap-2 rounded-lg bg-white/5 px-3 py-2 text-xs"
                        >
                          {file.type.startsWith('image/') ? (
                            <ImageIcon className="h-4 w-4 text-blue-400" />
                          ) : (
                            <FileText className="h-4 w-4 text-emerald-400" />
                          )}
                          <span>{file.name}</span>
                        </div>
                      ))}
                    </div>
                  ) : null}
                  {message.content ? <div className="whitespace-pre-wrap">{message.content}</div> : null}
                  {message.assistantResponse ? (
                    <div className="space-y-2">
                      <div className="whitespace-pre-wrap">{message.assistantResponse.final_response}</div>
                      <div className="text-xs text-gray-500">
                        {(message.assistantResponse.provider || 'history') + ' - ' + message.assistantResponse.model} |{' '}
                        {formatUsage(message.assistantResponse.usage)}
                      </div>
                      {message.persisted ? (
                        <div className="text-[11px] text-amber-300">Loaded from masked-only saved history.</div>
                      ) : null}
                    </div>
                  ) : null}
                </div>
                {message.role === 'user' && (
                  <div className="mt-1 flex h-8 w-8 items-center justify-center rounded-full bg-white/10">
                    <User className="h-5 w-5 text-gray-300" />
                  </div>
                )}
              </div>

              {message.role === 'user' && (
                <div className="pr-11">
                  {message.isInspecting ? (
                    <div className="inline-flex items-center gap-2 text-sm text-gray-400">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Inspecting prompt and masking server-side on {formatDeviceLabel(runtimeInfo?.masker.device)}...
                    </div>
                  ) : null}
                  {message.inspectResult ? (
                    <div className="ml-auto mt-2 max-w-[85%] space-y-3 rounded-xl border border-white/10 bg-white/5 p-4">
                      <div className="flex items-center justify-between text-sm">
                        <span className="font-semibold">Inspection Summary</span>
                        <span
                          className={cn(
                            'rounded-md border px-2 py-1 text-xs',
                            blockedByPolicy
                              ? 'border-red-500/30 bg-red-500/10 text-red-200'
                              : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200',
                          )}
                        >
                          {message.inspectResult.classification?.decision ?? 'ALLOW'} | score {message.inspectResult.risk_score}
                        </span>
                      </div>
                      <div className="text-xs text-gray-300">
                        PII found: {message.inspectResult.pii_found ? 'yes' : 'no'} | Labels:{' '}
                        {message.inspectResult.labels.join(', ') || 'none'}
                      </div>
                      <details className="rounded-lg border border-white/10 bg-[#1f1f1f]">
                        <summary className="cursor-pointer px-3 py-2 text-xs font-medium text-gray-300">
                          Preview what will be sent
                        </summary>
                        <pre className="whitespace-pre-wrap px-3 pb-3 text-xs text-gray-300">
                          {message.inspectResult.masked_text || '(empty masked prompt)'}
                        </pre>
                      </details>
                      {message.awaitingAction ? (
                        <div className="space-y-2 rounded-lg border border-white/10 p-3">
                          <div className="text-sm">
                            {blockedByPolicy
                              ? 'Guardrails will block the upstream model call. You can still record the blocked result in history.'
                              : `Confirm sending the masked prompt to ${selectedProviderLabel} with server-side unmasking.`}
                          </div>
                          <button
                            onClick={() => {
                              void handleChatAction(message);
                            }}
                            disabled={message.isSendingMasked}
                            className={cn(
                              'rounded-md px-3 py-1.5 text-sm disabled:opacity-60',
                              blockedByPolicy ? 'bg-red-600 hover:bg-red-500' : 'bg-emerald-600 hover:bg-emerald-500',
                            )}
                          >
                            {blockedByPolicy ? 'Record blocked result' : 'Confirm & Send'}
                          </button>
                          {message.isSendingMasked ? (
                            <div className="inline-flex items-center gap-1 text-xs text-gray-300">
                              <Loader2 className="h-3 w-3 animate-spin" />
                              Sending masked prompt to {selectedProviderLabel}...
                            </div>
                          ) : null}
                        </div>
                      ) : (
                        <div className="inline-flex items-center gap-1 text-xs text-emerald-300">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Action completed for this message.
                        </div>
                      )}
                    </div>
                  ) : null}
                </div>
              )}
            </div>
          );
        })
      )}
      <div ref={messageEndRef} />
    </motion.div>
  );

  return (
    <div className="flex h-screen overflow-hidden bg-[#212121] text-gray-200">
      {isSidebarOpen && (
        <aside className="flex w-80 flex-col border-r border-white/10 bg-[#171717]">
          <div className="flex items-center justify-between p-4">
            <div className="flex items-center gap-2 font-medium">
              <Shield className="h-5 w-5 text-emerald-500" />
              <span>PII Inspector</span>
            </div>
            <button onClick={() => setIsSidebarOpen(false)} className="rounded-md p-1.5 hover:bg-white/10 md:hidden">
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="px-3 py-2">
            <button
              onClick={startNewChat}
              className={cn(
                'flex w-full items-center gap-2 rounded-lg px-3 py-2.5 text-sm font-medium',
                activeConversationId === null && activeView === 'chat'
                  ? 'bg-white/10 text-white'
                  : 'bg-white/5 hover:bg-white/10',
              )}
            >
              <Plus className="h-4 w-4" />
              New Chat
            </button>
          </div>

          <div className="px-3 pb-2">
            <button
              onClick={openSettingsPage}
              className={cn(
                'flex w-full items-center gap-2 rounded-lg border px-3 py-2 text-sm transition-colors',
                activeView === 'settings'
                  ? 'border-white/20 bg-white/10 text-white'
                  : 'border-white/10 bg-white/5 text-gray-300 hover:bg-white/10',
              )}
            >
              <Settings className="h-4 w-4" />
              Settings
            </button>
          </div>

          <div className="px-3 pb-2">
            <button
              onClick={openAdminPage}
              className={cn(
                'flex w-full items-center gap-2 rounded-lg border px-3 py-2 text-sm transition-colors',
                activeView === 'admin'
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-white'
                  : 'border-white/10 bg-white/5 text-gray-300 hover:bg-white/10',
              )}
            >
              <ShieldCheck className="h-4 w-4" />
              Admin
            </button>
          </div>

          <div className="px-3 pt-2 pb-1 text-[11px] uppercase tracking-[0.18em] text-gray-500">History</div>
          <div className="flex-1 space-y-1 overflow-y-auto px-2">{renderHistoryList()}</div>

          <div className="m-3 space-y-3">
            <div className="rounded-xl border border-amber-500/20 bg-amber-500/10 p-3 text-xs text-amber-100">
              Saved history is masked-only. Reopened chats show placeholders instead of raw sensitive values.
            </div>
          </div>
        </aside>
      )}

      <main className="relative flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between border-b border-white/5 bg-[#212121]/80 px-4">
          <div className="flex items-center gap-2">
            {!isSidebarOpen && (
              <button onClick={() => setIsSidebarOpen(true)} className="rounded-md p-2 hover:bg-white/10">
                <Menu className="h-5 w-5" />
              </button>
            )}
            {activeView === 'settings' || activeView === 'admin' ? (
              <>
                <button onClick={closeDetailPage} className="rounded-md p-2 hover:bg-white/10">
                  <ArrowLeft className="h-4 w-4" />
                </button>
                <div className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-sm">
                  {activeView === 'admin' ? 'Admin' : 'Settings'}
                </div>
              </>
            ) : (
              <>
                <div className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-sm">
                  mask -&gt; {selectedProviderLabel} ({selectedModelLabel}) -&gt; server-side unmask
                </div>
                <div className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-xs">
                  Masking: {runtimeStatus === 'ready' ? formatDeviceLabel(runtimeInfo?.masker.device) : '...'}
                </div>
              </>
            )}
          </div>

          <div className="flex items-center gap-2">
            <div
              className={cn(
                'rounded-lg border px-3 py-1.5 text-xs',
                healthStatus === 'ready' && selectedProviderKeyPresent
                  ? 'border-emerald-500/30 bg-emerald-500/20 text-emerald-300'
                  : 'border-red-500/30 bg-red-500/20 text-red-300',
              )}
            >
              Security: {healthStatus === 'ready' ? (selectedProviderKeyPresent ? 'Ready' : 'Missing key') : 'Checking...'}
            </div>
            {activeView === 'chat' ? (
              <>
                <button
                  aria-label="Open settings"
                  onClick={openSettingsPage}
                  className="flex items-center gap-2 rounded-md px-3 py-2 hover:bg-white/10"
                >
                  <Settings className="h-4 w-4" />
                  <span className="hidden text-sm sm:inline">Settings</span>
                </button>
                <button
                  aria-label="Open admin"
                  onClick={openAdminPage}
                  className="flex items-center gap-2 rounded-md px-3 py-2 hover:bg-white/10"
                >
                  <ShieldCheck className="h-4 w-4" />
                  <span className="hidden text-sm sm:inline">Admin</span>
                </button>
              </>
            ) : (
              <button
                aria-label="Back to chat"
                onClick={closeDetailPage}
                className="flex items-center gap-2 rounded-md px-3 py-2 hover:bg-white/10"
              >
                <ArrowLeft className="h-4 w-4" />
                <span className="hidden text-sm sm:inline">Back to Chat</span>
              </button>
            )}
          </div>
        </header>

        {bannerError && (
          <div className="flex items-center justify-between border-b border-red-500/30 bg-red-500/10 px-4 py-2 text-sm text-red-200">
            <span>{bannerError}</span>
            <button onClick={() => setBannerError(null)}>
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {settingsNotice && (
          <div className="flex items-center justify-between border-b border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-sm text-emerald-100">
            <span>{settingsNotice}</span>
            <button onClick={() => setSettingsNotice(null)}>
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        <div className="flex-1 overflow-y-auto px-4 py-6">
          <AnimatePresence mode="wait">
            {activeView === 'admin' ? renderAdminPage() : activeView === 'settings' ? renderSettingsPage() : renderChatPage()}
          </AnimatePresence>
          {activeView === 'settings' ? <div className="mx-auto mt-6 max-w-4xl">{renderRuntimeCards()}</div> : null}
        </div>

        {activeView === 'chat' && (
          <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-[#212121] via-[#212121] to-transparent px-4 pt-8 pb-6">
            <div className="mx-auto max-w-3xl">
              {attachments.length > 0 ? (
                <div className="mb-3 flex flex-wrap gap-2">
                  {attachments.map((file, index) => (
                    <div
                      key={`${file.name}-${index}`}
                      className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#2F2F2F] px-3 py-1.5 text-xs"
                    >
                      {file.type.startsWith('image/') ? (
                        <ImageIcon className="h-4 w-4 text-blue-400" />
                      ) : (
                        <FileText className="h-4 w-4 text-emerald-400" />
                      )}
                      <span className="max-w-[160px] truncate">{file.name}</span>
                      <button onClick={() => setAttachments((prev) => prev.filter((_, itemIndex) => itemIndex !== index))}>
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              ) : null}
              <div className="relative flex items-end rounded-2xl border border-white/10 bg-[#2F2F2F]">
                <button
                  aria-label="Attach files"
                  onClick={() => fileInputRef.current?.click()}
                  className="p-3 text-gray-400 hover:text-gray-200"
                >
                  <Paperclip className="h-5 w-5" />
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  onChange={handleFileSelect}
                  className="hidden"
                  multiple
                  accept=".docx,.pdf,.pptx,.xlsx,.xls,.png,.jpg,.jpeg,.txt,.md,.py,.json,.csv,.eml,.zip"
                />
                <textarea
                  ref={textareaRef}
                  value={input}
                  onChange={handleInput}
                  onKeyDown={handleKeyDown}
                  placeholder={activeConversationId ? 'Continue this conversation...' : 'Type your prompt here...'}
                  className="min-h-[56px] max-h-[200px] flex-1 resize-none bg-transparent py-4 pr-12 text-gray-200 placeholder-gray-500 outline-none"
                  rows={1}
                />
                <button
                  aria-label="Send message"
                  onClick={() => {
                    void handleSend();
                  }}
                  disabled={(!input.trim() && attachments.length === 0) || isBusy || isLoadingConversation}
                  className="absolute right-2 bottom-2 rounded-xl bg-white/10 p-2 hover:bg-white/20 disabled:opacity-50"
                >
                  <ArrowRight className="h-5 w-5" />
                </button>
              </div>
              <div className="mt-3 text-center text-xs text-gray-500">
                Raw text is inspected server-side first; only masked prompt and extracted masked attachment text are sent to
                the selected model provider.
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
