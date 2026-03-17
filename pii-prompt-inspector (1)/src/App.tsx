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
  Settings,
  Shield,
  Trash2,
  User,
  X,
} from 'lucide-react';
import {
  chat,
  deleteConversation,
  getChatHistorySettings,
  getConversation,
  getRuntimeStatus,
  health,
  inspect,
  listConversations,
  updateChatHistorySettings,
  type ApiAttachment,
  type ChatHistorySettings,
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

type AppView = 'chat' | 'settings';

const DEFAULT_MODEL = 'meta-llama/llama-3.3-70b-instruct:free';
const DEFAULT_CHAT_RETENTION_HOURS = 24;
const MAX_CHAT_RETENTION_HOURS = 24 * 365;
const ATTACHMENT_INLINE_MAX_BYTES = 5 * 1024 * 1024;
const MODEL_OPTIONS = [
  { value: DEFAULT_MODEL, label: 'OpenRouter - Llama 3.3 70B (free)' },
  { value: 'google/gemini-3.1-flash-lite-preview', label: 'Google AI Studio - Gemini 3.1 Flash-Lite Preview' },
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
  const [chatHistorySettings, setChatHistorySettings] = useState<ChatHistorySettings | null>(null);
  const [isLoadingChatHistorySettings, setIsLoadingChatHistorySettings] = useState(true);
  const [chatRetentionInput, setChatRetentionInput] = useState(String(DEFAULT_CHAT_RETENTION_HOURS));
  const [isSavingChatHistorySettings, setIsSavingChatHistorySettings] = useState(false);
  const [settingsNotice, setSettingsNotice] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingConversationId, setDeletingConversationId] = useState<string | null>(null);
  const [model, setModel] = useState(DEFAULT_MODEL);
  const [temperature, setTemperature] = useState(0.2);
  const [maxTokens, setMaxTokens] = useState(800);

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

    void (async () => {
      try {
        const settingsPayload = await getChatHistorySettings();
        setChatHistorySettings(settingsPayload);
        setChatRetentionInput(String(settingsPayload.chat_retention_hours));

        const conversations = await listConversations();
        setConversationSummaries(conversations);
      } catch (error) {
        setBannerError(error instanceof Error ? error.message : 'Failed to load saved chat history.');
      } finally {
        setIsLoadingChatHistorySettings(false);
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

  const openSettingsPage = () => {
    setActiveView('settings');
    setBannerError(null);
    setSettingsNotice(null);
    setConfirmDeleteId(null);
  };

  const closeSettingsPage = () => {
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

  const handleSaveChatHistorySettings = async () => {
    const parsed = Number(chatRetentionInput);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > MAX_CHAT_RETENTION_HOURS) {
      setBannerError(`Auto-delete time must be between 1 and ${MAX_CHAT_RETENTION_HOURS} hours.`);
      return;
    }
    setIsSavingChatHistorySettings(true);
    setBannerError(null);
    setSettingsNotice(null);
    try {
      const payload = await updateChatHistorySettings(parsed);
      setChatHistorySettings(payload);
      setChatRetentionInput(String(payload.chat_retention_hours));
      syncDeletedConversations(payload.deleted_conversation_ids ?? []);
      await refreshConversationList();
      setSettingsNotice(
        payload.deleted_count && payload.deleted_count > 0
          ? `Saved. ${payload.deleted_count} expired conversation(s) were removed right away.`
          : `Saved. Chats now auto-delete after ${formatRetentionLabel(payload.chat_retention_hours)} of inactivity.`,
      );
    } catch (error) {
      setBannerError(error instanceof Error ? error.message : 'Failed to save chat history settings.');
    } finally {
      setIsSavingChatHistorySettings(false);
    }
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
  const parsedChatRetention = Number(chatRetentionInput);
  const chatRetentionIsValid =
    Number.isInteger(parsedChatRetention) &&
    parsedChatRetention >= 1 &&
    parsedChatRetention <= MAX_CHAT_RETENTION_HOURS;
  const currentChatRetentionHours = chatHistorySettings?.chat_retention_hours ?? DEFAULT_CHAT_RETENTION_HOURS;
  const chatRetentionDirty = chatRetentionIsValid && parsedChatRetention !== currentChatRetentionHours;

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
          <Clock3 className="h-3.5 w-3.5" />
          Settings
        </div>
        <h1 className="text-3xl font-semibold text-white">Chat history controls</h1>
        <p className="max-w-2xl text-sm text-gray-400">
          Choose how long masked chat history should stay available. Conversations older than the limit are removed
          automatically based on their last activity time.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
        <section className="rounded-3xl border border-white/10 bg-[#191919] p-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="text-lg font-semibold text-white">Auto-delete history</h2>
              <p className="mt-1 text-sm text-gray-400">
                Default retention is {chatHistorySettings?.default_chat_retention_hours ?? DEFAULT_CHAT_RETENTION_HOURS} hours.
              </p>
            </div>
            <div className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-200">
              Current: {formatRetentionLabel(currentChatRetentionHours)}
            </div>
          </div>

          <div className="mt-6 grid gap-4 md:grid-cols-[minmax(0,220px)_1fr]">
            <label className="flex flex-col gap-2 text-sm text-gray-300">
              Delete chats after
              <input
                aria-label="Auto delete hours"
                type="number"
                min={1}
                max={MAX_CHAT_RETENTION_HOURS}
                step={1}
                value={chatRetentionInput}
                onChange={(event) => setChatRetentionInput(event.target.value)}
                className="rounded-xl border border-white/10 bg-[#242424] px-3 py-3 text-base text-white outline-none ring-0 focus:border-emerald-500/40"
              />
            </label>
            <div className="rounded-2xl border border-white/10 bg-[#202020] p-4 text-sm text-gray-300">
              <div className="font-medium text-white">Retention behavior</div>
              <div className="mt-2">
                Chats older than the saved limit are deleted automatically the next time history is refreshed or settings are saved.
              </div>
              <div className="mt-2 text-gray-400">
                Time is measured from the conversation&apos;s latest activity so active threads stay available longer.
              </div>
            </div>
          </div>

          {!chatRetentionIsValid && (
            <div className="mt-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">
              Enter a whole number between 1 and {MAX_CHAT_RETENTION_HOURS} hours.
            </div>
          )}

          <div className="mt-6 flex flex-wrap items-center gap-3">
            <button
              onClick={() => {
                void handleSaveChatHistorySettings();
              }}
              disabled={!chatRetentionDirty || isSavingChatHistorySettings || isLoadingChatHistorySettings}
              className="rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {isSavingChatHistorySettings ? (
                <span className="inline-flex items-center gap-2">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Saving
                </span>
              ) : (
                'Save auto-delete rule'
              )}
            </button>
            <button
              onClick={() =>
                setChatRetentionInput(String(chatHistorySettings?.default_chat_retention_hours ?? DEFAULT_CHAT_RETENTION_HOURS))
              }
              className="rounded-xl border border-white/10 bg-white/5 px-4 py-2.5 text-sm text-gray-300 hover:bg-white/10"
            >
              Reset to 24h default
            </button>
          </div>
        </section>

        <section className="space-y-4 rounded-3xl border border-white/10 bg-[#191919] p-6">
          <div>
            <h2 className="text-lg font-semibold text-white">Model defaults</h2>
            <p className="mt-1 text-sm text-gray-400">These apply when you confirm a masked prompt send.</p>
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
      </div>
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
                'flex w-full items-center justify-between rounded-lg border px-3 py-2 text-sm transition-colors',
                activeView === 'settings'
                  ? 'border-white/20 bg-white/10 text-white'
                  : 'border-white/10 bg-white/5 text-gray-300 hover:bg-white/10',
              )}
            >
              <span className="flex items-center gap-2">
                <Settings className="h-4 w-4" />
                Settings
              </span>
              <span className="text-xs text-gray-400">{currentChatRetentionHours}h</span>
            </button>
          </div>

          <div className="px-3 pt-2 pb-1 text-[11px] uppercase tracking-[0.18em] text-gray-500">History</div>
          <div className="flex-1 space-y-1 overflow-y-auto px-2">{renderHistoryList()}</div>

          <div className="m-3 space-y-3">
            <div className="rounded-xl border border-amber-500/20 bg-amber-500/10 p-3 text-xs text-amber-100">
              Saved history is masked-only. Reopened chats show placeholders instead of raw sensitive values.
            </div>
            <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/10 p-3 text-xs text-emerald-100">
              Auto-delete: {isLoadingChatHistorySettings ? 'Loading...' : formatRetentionLabel(currentChatRetentionHours)}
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
            {activeView === 'settings' ? (
              <>
                <button onClick={closeSettingsPage} className="rounded-md p-2 hover:bg-white/10">
                  <ArrowLeft className="h-4 w-4" />
                </button>
                <div className="rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-sm">Settings</div>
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
            <button
              aria-label={activeView === 'settings' ? 'Back to chat' : 'Open settings'}
              onClick={() => (activeView === 'settings' ? closeSettingsPage() : openSettingsPage())}
              className="flex items-center gap-2 rounded-md px-3 py-2 hover:bg-white/10"
            >
              <Settings className="h-4 w-4" />
              <span className="hidden text-sm sm:inline">{activeView === 'settings' ? 'Back to Chat' : 'Settings'}</span>
            </button>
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
          <AnimatePresence mode="wait">{activeView === 'settings' ? renderSettingsPage() : renderChatPage()}</AnimatePresence>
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
