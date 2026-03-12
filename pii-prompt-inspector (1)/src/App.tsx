import { type ChangeEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  FileText,
  Image as ImageIcon,
  Loader2,
  Menu,
  Paperclip,
  Plus,
  Settings,
  Shield,
  User,
  X,
} from 'lucide-react';
import {
  chat,
  health,
  inspect,
  type ApiAttachment,
  type ChatResponse,
  type HealthResponse,
  type InspectResponse,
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
  isInspecting?: boolean;
  isSendingMasked?: boolean;
  inspectResult?: InspectResponse;
  awaitingAction?: boolean;
  assistantResponse?: {
    final_response: string;
    model: string;
    provider?: string;
    usage?: Record<string, unknown> | null;
  };
};

const DEFAULT_MODEL = 'meta-llama/llama-3.3-70b-instruct:free';
const ATTACHMENT_INLINE_MAX_BYTES = 5 * 1024 * 1024;
const MODEL_OPTIONS = [
  {
    value: 'meta-llama/llama-3.3-70b-instruct:free',
    label: 'OpenRouter · Llama 3.3 70B (free)',
    provider: 'openrouter',
  },
  {
    value: 'google/gemini-3-pro-preview',
    label: 'Google AI Studio · Gemini 3 Pro Preview',
    provider: 'google_ai_studio',
  },
  {
    value: 'google/gemini-3-flash-preview',
    label: 'Google AI Studio · Gemini 3 Flash Preview',
    provider: 'google_ai_studio',
  },
  {
    value: 'google/gemini-2.5-flash',
    label: 'Google AI Studio · Gemini 2.5 Flash',
    provider: 'google_ai_studio',
  },
] as const;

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
      const payload: ApiAttachment = {
        name: file.name,
        mime_type: file.type,
        size: file.size,
      };
      if (file.size <= ATTACHMENT_INLINE_MAX_BYTES) {
        payload.content_base64 = await fileToBase64(file);
      }
      return payload;
    }),
  );
  const skippedCount = payloads.filter((item) => !item.content_base64).length;
  return { attachments: payloads, skippedCount };
}

function isHighRisk(result: InspectResponse): boolean {
  const decision = result.classification?.decision;
  return decision === 'WARN' || decision === 'BLOCK' || result.risk_score >= 35;
}

function isPromptAttackBlocked(result: InspectResponse, threshold: number): boolean {
  const probability = result.classification?.prompt_attack_probability;
  return typeof probability === 'number' && probability >= threshold;
}

function isRiskDecisionBlocked(result: InspectResponse, threshold: number): boolean {
  const action = String(result.classification?.action || result.classification?.decision || '').toUpperCase();
  return action === 'BLOCK' || result.risk_score >= threshold;
}

function formatUsage(usage?: Record<string, unknown> | null): string {
  if (!usage) {
    return 'Usage unavailable';
  }
  const promptTokens = usage['prompt_tokens'];
  const completionTokens = usage['completion_tokens'];
  const totalTokens = usage['total_tokens'];
  return `tokens: ${String(promptTokens ?? '?')}/${String(completionTokens ?? '?')}, total ${String(totalTokens ?? '?')}`;
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<File[]>([]);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isBusy, setIsBusy] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [healthInfo, setHealthInfo] = useState<HealthResponse | null>(null);
  const [healthStatus, setHealthStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [model, setModel] = useState(DEFAULT_MODEL);
  const [temperature, setTemperature] = useState(0.2);
  const [maxTokens, setMaxTokens] = useState(800);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void health()
      .then((res) => {
        setHealthInfo(res);
        setHealthStatus('ready');
      })
      .catch(() => setHealthStatus('error'));
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const setMessagePatch = (messageId: string, patch: Partial<Message>) => {
    setMessages((prev) => prev.map((msg) => (msg.id === messageId ? { ...msg, ...patch } : msg)));
  };

  const appendSystemMessage = (content: string) => {
    setMessages((prev) => [
      ...prev,
      {
        id: `${Date.now()}-system`,
        role: 'system',
        content,
      },
    ]);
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
      const newFiles = Array.from(e.target.files);
      setAttachments((prev) => [...prev, ...newFiles]);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const removeAttachment = (index: number) => {
    setAttachments((prev) => prev.filter((_, i) => i !== index));
  };

  const handleSend = async () => {
    if ((!input.trim() && attachments.length === 0) || isBusy) {
      return;
    }

    setBannerError(null);
    const promptText = input;
    const files = [...attachments];
    const displayAttachments: AttachmentView[] = files.map((file) => ({
      name: file.name,
      type: file.type,
      size: file.size,
      url: file.type.startsWith('image/') ? URL.createObjectURL(file) : undefined,
    }));

    const userId = `${Date.now()}-user`;
    const userMessage: Message = {
      id: userId,
      role: 'user',
      content: promptText,
      attachments: displayAttachments,
      isInspecting: true,
      awaitingAction: false,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setAttachments([]);
    setIsBusy(true);

    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }

    try {
      const { attachments: apiAttachments, skippedCount } = await buildApiAttachments(files);
      const inspected = await inspect(promptText, apiAttachments);
      setMessagePatch(userId, {
        isInspecting: false,
        inspectResult: inspected,
        awaitingAction: true,
      });
      if (skippedCount > 0) {
        appendSystemMessage(
          `${skippedCount} attachment(s) exceeded ${Math.floor(
            ATTACHMENT_INLINE_MAX_BYTES / (1024 * 1024),
          )}MB and were not sent for extraction.`,
        );
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Inspect failed.';
      setMessagePatch(userId, { isInspecting: false, awaitingAction: false });
      setBannerError(detail);
      appendSystemMessage(`Inspect failed: ${detail}`);
    } finally {
      setIsBusy(false);
    }
  };

  const handleChatAction = async (message: Message) => {
    if (!message.inspectResult || message.isSendingMasked) {
      return;
    }

    const riskThreshold = typeof healthInfo?.risk_block_threshold === 'number' ? healthInfo.risk_block_threshold : 80;
    const promptAttackThreshold =
      typeof healthInfo?.prompt_attack_block_threshold === 'number'
        ? healthInfo.prompt_attack_block_threshold
        : 0.8;
    if (isRiskDecisionBlocked(message.inspectResult, riskThreshold)) {
      appendSystemMessage(
        `LLM call blocked: decision=${String(
          message.inspectResult.classification?.action || message.inspectResult.classification?.decision || 'UNKNOWN',
        )}, risk_score=${message.inspectResult.risk_score}, threshold=${riskThreshold.toFixed(1)}.`,
      );
      setMessagePatch(message.id, { awaitingAction: false, isSendingMasked: false });
      return;
    }
    if (isPromptAttackBlocked(message.inspectResult, promptAttackThreshold)) {
      appendSystemMessage(
        `LLM call blocked: prompt_attack_probability=${message.inspectResult.classification?.prompt_attack_probability?.toFixed(
          3,
        )} threshold=${promptAttackThreshold.toFixed(3)}.`,
      );
      setMessagePatch(message.id, { awaitingAction: false, isSendingMasked: false });
      return;
    }
    if (healthInfo?.outbound_llm_blocked) {
      appendSystemMessage('LLM call blocked by server policy (DLP_BLOCK_OUTBOUND_LLM=true).');
      setMessagePatch(message.id, { awaitingAction: false, isSendingMasked: false });
      return;
    }

    setBannerError(null);
    setMessagePatch(message.id, { isSendingMasked: true });

    try {
      const response: ChatResponse = await chat(message.inspectResult.message_id, true, {
        model,
        temperature,
        max_tokens: maxTokens,
      });
      const assistantMsg: Message = {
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
      setMessages((prev) => [...prev, assistantMsg]);
      setMessagePatch(message.id, {
        isSendingMasked: false,
        awaitingAction: false,
      });
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Chat request failed.';
      setMessagePatch(message.id, { isSendingMasked: false });
      setBannerError(detail);
      appendSystemMessage(`Chat failed: ${detail}`);
    }
  };

  const selectedProvider = model.startsWith('google/') ? 'google_ai_studio' : 'openrouter';
  const riskBlockThreshold = typeof healthInfo?.risk_block_threshold === 'number' ? healthInfo.risk_block_threshold : 80;
  const promptAttackBlockThreshold =
    typeof healthInfo?.prompt_attack_block_threshold === 'number' ? healthInfo.prompt_attack_block_threshold : 0.8;
  const selectedProviderKeyPresent =
    healthInfo !== null &&
    (selectedProvider === 'google_ai_studio'
      ? Boolean(healthInfo.google_ai_studio_key_present)
      : Boolean(healthInfo.openrouter_key_present));
  const securityIndicatorClass =
    healthStatus === 'ready' && selectedProviderKeyPresent
      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30'
      : 'bg-red-500/20 text-red-300 border-red-500/30';

  return (
    <div className="flex h-screen bg-[#212121] text-gray-200 font-sans overflow-hidden">
      <AnimatePresence initial={false}>
        {isSidebarOpen && (
          <motion.div
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 260, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="flex-shrink-0 bg-[#171717] border-r border-white/10 flex flex-col h-full overflow-hidden"
          >
            <div className="p-4 flex items-center justify-between">
              <div className="flex items-center gap-2 text-gray-200 font-medium">
                <Shield className="w-5 h-5 text-emerald-500" />
                <span>PII Inspector</span>
              </div>
              <button
                onClick={() => setIsSidebarOpen(false)}
                className="p-1.5 hover:bg-white/10 rounded-md md:hidden"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="px-3 py-2">
              <button className="w-full flex items-center gap-2 px-3 py-2.5 bg-white/5 hover:bg-white/10 rounded-lg transition-colors text-sm font-medium">
                <Plus className="w-4 h-4" />
                New Chat
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex-1 flex flex-col min-w-0 h-full relative">
        <header className="h-14 flex items-center justify-between px-4 border-b border-white/5 bg-[#212121]/80 backdrop-blur-md z-10">
          <div className="flex items-center gap-2">
            {!isSidebarOpen && (
              <button
                onClick={() => setIsSidebarOpen(true)}
                className="p-2 hover:bg-white/10 rounded-md transition-colors"
              >
                <Menu className="w-5 h-5" />
              </button>
            )}
            <div className="text-sm text-gray-300 bg-white/5 border border-white/10 rounded-lg px-3 py-1.5">
              Server pipeline: <span className="text-emerald-400">mask -&gt; OpenRouter -&gt; optional unmask</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div
              title={
                healthStatus !== 'ready'
                  ? 'Backend health unavailable.'
                  : selectedProvider === 'google_ai_studio'
                    ? selectedProviderKeyPresent
                      ? 'GOOGLE_AI_STUDIO_API_KEY is configured server-side.'
                      : 'GOOGLE_AI_STUDIO_API_KEY not set.'
                    : selectedProviderKeyPresent
                      ? 'OPENROUTER_API_KEY is configured server-side.'
                      : 'OPENROUTER_API_KEY not set.'
              }
              className={cn('text-xs px-3 py-1.5 border rounded-lg', securityIndicatorClass)}
            >
              Security ({selectedProvider === 'google_ai_studio' ? 'Google' : 'OpenRouter'}):{' '}
              <span className="font-semibold">
                {healthStatus === 'ready'
                  ? selectedProviderKeyPresent
                    ? 'Ready'
                    : 'Missing key'
                  : healthStatus === 'loading'
                    ? 'Checking...'
                    : 'Error'}
              </span>
            </div>
            <button
              onClick={() => setSettingsOpen((prev) => !prev)}
              className="p-2 hover:bg-white/10 rounded-md transition-colors"
              title="Model settings"
            >
              <Settings className="w-4 h-4" />
            </button>
          </div>
        </header>

        {settingsOpen && (
          <div className="border-b border-white/10 bg-[#191919] px-4 py-3">
            <div className="max-w-3xl mx-auto grid md:grid-cols-3 gap-3">
              <label className="text-xs text-gray-400 flex flex-col gap-1">
                Model
                <select
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  className="bg-[#2A2A2A] border border-white/10 rounded-md px-2 py-1.5 text-sm text-gray-100"
                >
                  {MODEL_OPTIONS.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-xs text-gray-400 flex flex-col gap-1">
                Temperature
                <input
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  className="bg-[#2A2A2A] border border-white/10 rounded-md px-2 py-1.5 text-sm text-gray-100"
                />
              </label>
              <label className="text-xs text-gray-400 flex flex-col gap-1">
                Max tokens
                <input
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))}
                  type="number"
                  min={32}
                  max={4096}
                  step={32}
                  className="bg-[#2A2A2A] border border-white/10 rounded-md px-2 py-1.5 text-sm text-gray-100"
                />
              </label>
            </div>
            {model !== DEFAULT_MODEL && (
              <div className="max-w-3xl mx-auto text-xs text-amber-300 mt-2">
                Non-default model selected. Verify provider policy and output behavior before production use.
              </div>
            )}
          </div>
        )}

        {bannerError && (
          <div className="px-4 py-2 border-b border-red-500/30 bg-red-500/10 text-red-200 text-sm flex items-center justify-between">
            <span>{bannerError}</span>
            <button onClick={() => setBannerError(null)} className="text-red-100 hover:text-white">
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-4 md:p-6 lg:p-8">
          <div className="max-w-3xl mx-auto space-y-8 pb-32">
            {messages.length === 0 ? (
              <div className="flex flex-col items-center justify-center h-full mt-32 text-center space-y-4">
                <div className="w-16 h-16 bg-white/5 rounded-2xl flex items-center justify-center">
                  <Shield className="w-8 h-8 text-emerald-500" />
                </div>
                <h1 className="text-2xl font-semibold">PII Prompt Inspector</h1>
                <p className="text-gray-400 max-w-md">
                  Send text or files. The backend masks PII first, sends only masked content to the selected
                  provider, and can unmask results locally if you request it.
                </p>
              </div>
            ) : (
              messages.map((msg) => {
                const promptAttackProbability = msg.inspectResult?.classification?.prompt_attack_probability;
                const riskDecisionBlocked = !!msg.inspectResult && isRiskDecisionBlocked(msg.inspectResult, riskBlockThreshold);
                const promptAttackBlocked =
                  !!msg.inspectResult &&
                  typeof promptAttackProbability === 'number' &&
                  promptAttackProbability >= promptAttackBlockThreshold;
                const outboundPolicyBlocked = Boolean(healthInfo?.outbound_llm_blocked);
                const chatDisabledByPolicy = riskDecisionBlocked || promptAttackBlocked || outboundPolicyBlocked;

                return (
                <div key={msg.id} className="flex flex-col gap-2">
                  <div className={cn('flex gap-4', msg.role === 'user' ? 'justify-end' : 'justify-start')}>
                    {msg.role !== 'user' && (
                      <div
                        className={cn(
                          'w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 mt-1',
                          msg.role === 'assistant' ? 'bg-emerald-500/20' : 'bg-red-500/20',
                        )}
                      >
                        {msg.role === 'assistant' ? (
                          <Bot className="w-5 h-5 text-emerald-500" />
                        ) : (
                          <AlertTriangle className="w-5 h-5 text-red-300" />
                        )}
                      </div>
                    )}

                    <div
                      className={cn(
                        'max-w-[85%] rounded-2xl px-5 py-3.5 text-[15px] leading-relaxed',
                        msg.role === 'user' ? 'bg-[#2F2F2F] text-gray-100' : 'bg-transparent text-gray-200',
                      )}
                    >
                      {msg.attachments && msg.attachments.length > 0 && (
                        <div className="flex flex-wrap gap-2 mb-3">
                          {msg.attachments.map((att, idx) => (
                            <div
                              key={`${msg.id}-att-${idx}`}
                              className="flex items-center gap-3 bg-white/5 border border-white/10 rounded-xl p-2 pr-4 text-sm"
                            >
                              {att.type.startsWith('image/') ? (
                                <div className="w-10 h-10 rounded-lg bg-white/10 overflow-hidden flex-shrink-0">
                                  {att.url ? (
                                    <img src={att.url} alt={att.name} className="w-full h-full object-cover" />
                                  ) : (
                                    <ImageIcon className="w-5 h-5 m-2.5 text-blue-400" />
                                  )}
                                </div>
                              ) : (
                                <div className="w-10 h-10 rounded-lg bg-white/10 flex items-center justify-center flex-shrink-0">
                                  <FileText className="w-5 h-5 text-emerald-400" />
                                </div>
                              )}
                              <div className="flex flex-col min-w-0">
                                <span className="text-gray-200 truncate max-w-[180px] text-sm font-medium">{att.name}</span>
                                <span className="text-gray-500 text-xs">{(att.size / 1024).toFixed(1)} KB</span>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {msg.content && <div className="whitespace-pre-wrap">{msg.content}</div>}

                      {msg.assistantResponse && (
                        <div className="space-y-3">
                          <div>
                            <div className="text-xs uppercase tracking-wide text-gray-500 mb-1">Response</div>
                            <div className="whitespace-pre-wrap">{msg.assistantResponse.final_response}</div>
                          </div>
                          <div className="text-xs text-gray-500">
                            {(msg.assistantResponse.provider || 'openrouter')} · {msg.assistantResponse.model} |{' '}
                            {formatUsage(msg.assistantResponse.usage)}
                          </div>
                        </div>
                      )}
                    </div>

                    {msg.role === 'user' && (
                      <div className="w-8 h-8 rounded-full bg-white/10 flex items-center justify-center flex-shrink-0 mt-1">
                        <User className="w-5 h-5 text-gray-300" />
                      </div>
                    )}
                  </div>

                  {msg.role === 'user' && (
                    <div className="flex justify-end pr-12">
                      <div className="max-w-[85%] w-full space-y-3">
                        {msg.isInspecting && (
                          <div className="flex items-center gap-2 text-sm text-gray-400 mt-1">
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            Inspecting prompt and masking locally...
                          </div>
                        )}

                        {msg.inspectResult && (
                          <div className="rounded-xl border border-white/10 bg-white/5 p-4 space-y-3">
                            <div className="flex items-center justify-between">
                              <div className="text-sm font-semibold">Inspection Summary</div>
                              <div
                                className={cn(
                                  'text-xs px-2 py-1 rounded-md border',
                                  isHighRisk(msg.inspectResult)
                                    ? 'text-amber-300 border-amber-500/40 bg-amber-500/10'
                                    : 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10',
                                )}
                              >
                                {msg.inspectResult.classification?.decision ?? 'ALLOW'} | score {msg.inspectResult.risk_score}
                              </div>
                            </div>

                            <div className="text-xs text-gray-300">
                              PII found: {msg.inspectResult.pii_found ? 'yes' : 'no'} | Labels:{' '}
                              {msg.inspectResult.labels.join(', ') || 'none'}
                            </div>
                            {typeof msg.inspectResult.classification?.prompt_attack_probability === 'number' && (
                              <div className="text-xs text-gray-300">
                                Prompt attack probability:{' '}
                                {msg.inspectResult.classification.prompt_attack_probability.toFixed(3)}
                              </div>
                            )}

                            <div className="flex flex-wrap gap-2">
                              {Object.entries(msg.inspectResult.entity_counts || {}).map(([label, count]) => (
                                <div
                                  key={`${msg.id}-${label}`}
                                  className="text-xs px-2 py-1 rounded-md border border-amber-500/30 bg-amber-500/10 text-amber-200"
                                >
                                  {label}: {count}
                                </div>
                              ))}
                              {Object.keys(msg.inspectResult.entity_counts || {}).length === 0 && (
                                <div className="text-xs text-gray-400">No detected entities in prompt text.</div>
                              )}
                            </div>

                            <details className="rounded-lg border border-white/10 bg-[#1f1f1f]">
                              <summary className="cursor-pointer px-3 py-2 text-xs font-medium text-gray-300">
                                Preview what will be sent
                              </summary>
                              <pre className="text-xs text-gray-300 whitespace-pre-wrap px-3 pb-3">
                                {msg.inspectResult.masked_text || '(empty masked prompt)'}
                              </pre>
                            </details>

                            {msg.awaitingAction && (
                              <div
                                className={cn(
                                  'rounded-lg border p-3',
                                  chatDisabledByPolicy || msg.inspectResult.pii_found || isHighRisk(msg.inspectResult)
                                    ? 'border-red-500/30 bg-red-500/10'
                                    : msg.inspectResult.pii_found || isHighRisk(msg.inspectResult)
                                    ? 'border-amber-500/30 bg-amber-500/10'
                                    : 'border-emerald-500/30 bg-emerald-500/10',
                                )}
                              >
                                <div className="text-sm font-medium mb-2">
                                  {chatDisabledByPolicy
                                    ? 'LLM send blocked by policy guardrail.'
                                    : msg.inspectResult.pii_found || isHighRisk(msg.inspectResult)
                                    ? 'PII/risk detected. Confirm sending masked prompt and unmasking locally.'
                                    : 'No major risk found. Confirm sending masked prompt and unmasking locally.'}
                                </div>
                                {chatDisabledByPolicy && (
                                  <div className="text-xs text-red-200 mb-2">
                                    {outboundPolicyBlocked
                                      ? 'Blocked: outbound LLM calls disabled by backend policy.'
                                      : riskDecisionBlocked
                                      ? `Blocked: decision=${
                                          msg.inspectResult?.classification?.action ||
                                          msg.inspectResult?.classification?.decision ||
                                          'UNKNOWN'
                                        }, risk_score=${msg.inspectResult?.risk_score}, threshold=${riskBlockThreshold.toFixed(1)}.`
                                      : promptAttackBlocked
                                      ? `Blocked: prompt_attack_probability=${(promptAttackProbability as number).toFixed(
                                          3,
                                        )} threshold=${promptAttackBlockThreshold.toFixed(3)}.`
                                      : 'Blocked by backend policy.'}
                                  </div>
                                )}
                                <div className="flex flex-wrap gap-2">
                                  {!chatDisabledByPolicy && (
                                    <button
                                      onClick={() => {
                                        void handleChatAction(msg);
                                      }}
                                      disabled={msg.isSendingMasked}
                                      className="px-3 py-1.5 rounded-md text-sm bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60"
                                    >
                                      Confirm & Send
                                    </button>
                                  )}
                                  {msg.isSendingMasked && (
                                    <span className="text-xs text-gray-300 inline-flex items-center gap-1">
                                      <Loader2 className="w-3 h-3 animate-spin" />
                                      Sending masked prompt and unmasking locally...
                                    </span>
                                  )}
                                </div>
                              </div>
                            )}

                            {!msg.awaitingAction && !msg.isSendingMasked && (
                              <div className="text-xs text-emerald-300 inline-flex items-center gap-1">
                                <CheckCircle2 className="w-3.5 h-3.5" />
                                Action completed for this message.
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
                );
              })
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-[#212121] via-[#212121] to-transparent pt-10 pb-6 px-4 md:px-6 lg:px-8">
          <div className="max-w-3xl mx-auto relative">
            {attachments.length > 0 && (
              <div className="flex flex-wrap gap-2 mb-3 px-1">
                {attachments.map((file, idx) => (
                  <div
                    key={`${file.name}-${idx}`}
                    className="flex items-center gap-2 bg-[#2F2F2F] border border-white/10 rounded-lg px-3 py-1.5 text-sm shadow-sm"
                  >
                    {file.type.startsWith('image/') ? (
                      <ImageIcon className="w-4 h-4 text-blue-400" />
                    ) : (
                      <FileText className="w-4 h-4 text-emerald-400" />
                    )}
                    <span className="text-gray-200 max-w-[150px] truncate text-xs font-medium">{file.name}</span>
                    <button
                      onClick={() => removeAttachment(idx)}
                      className="text-gray-400 hover:text-white ml-1 p-0.5 rounded-md hover:bg-white/10 transition-colors"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="relative bg-[#2F2F2F] border border-white/10 rounded-2xl shadow-lg focus-within:border-white/20 focus-within:ring-1 focus-within:ring-white/20 transition-all flex items-end">
              <button
                onClick={() => fileInputRef.current?.click()}
                className="p-3 text-gray-400 hover:text-gray-200 transition-colors mb-1 ml-1 rounded-xl hover:bg-white/5"
              >
                <Paperclip className="w-5 h-5" />
              </button>
              <input
                type="file"
                ref={fileInputRef}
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
                placeholder="Type your prompt here..."
                className="flex-1 bg-transparent text-gray-200 placeholder-gray-500 py-4 pr-12 resize-none outline-none max-h-[200px] min-h-[56px]"
                rows={1}
              />
              <button
                onClick={() => {
                  void handleSend();
                }}
                disabled={(!input.trim() && attachments.length === 0) || isBusy}
                className="absolute right-2 bottom-2 p-2 bg-white/10 hover:bg-white/20 disabled:opacity-50 disabled:hover:bg-white/10 rounded-xl transition-colors text-gray-200 mb-1 mr-1"
              >
                <ArrowRight className="w-5 h-5" />
              </button>
            </div>
            <div className="text-center mt-3 text-xs text-gray-500">
              Raw text is inspected server-side first; only masked prompt and extracted masked attachment text are sent
              to the selected server-side model provider.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
