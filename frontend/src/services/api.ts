import type {
  ApprovedWebsite,
  AudioDevice,
  AuditRecord,
  AutomationApp,
  CameraDeviceInfo,
  ChatMessage,
  ConversationSummary,
  DetectionAnalyzeResponse,
  DetectionDevice,
  DetectionRecord,
  DetectionStatusResponse,
  DocumentAnalysisOutput,
  DocumentBundle,
  DocumentRecord,
  DocumentTaskType,
  HealthResponse,
  ImageAnalysisMode,
  ImageUnderstandingOutput,
  KnownFolder,
  LanguagePreference,
  MediaStatus,
  MemoryCategory,
  MemoryItem,
  MicCalibrationResult,
  MicTestResult,
  MonitorBounds,
  OcrResult,
  PublicSettings,
  ScreenRegion,
  ScreenshotRecord,
  StartupStatus,
  StoredImageRecord,
  ToolActionResponse,
  TtsVoiceInfo,
  VerifyAiResponse,
  VisionAnalysis,
  VisionProviderInfo,
  VisionStatus,
  VisualCompareResponse,
  VisualContextItem,
  VisualFollowUpResponse,
  VisualSaveMemoryResponse,
  VoiceDiagnostics,
  VoiceStatus,
  WebcamStatus,
} from "../types/jarvis";

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined" && window.location.protocol === "file:") {
    return "http://127.0.0.1:8000";
  }
  return "";
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBaseUrl()}${path}`, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchPublicSettings(): Promise<PublicSettings> {
  return requestJson<PublicSettings>("/api/settings");
}

export function verifyAiConnection(): Promise<VerifyAiResponse> {
  return requestJson<VerifyAiResponse>("/api/assistant/verify-ai", {
    method: "POST",
  });
}

export function fetchActiveConversation(): Promise<{
  conversation: ConversationSummary;
  messages: ChatMessage[];
}> {
  return requestJson("/api/assistant/conversation");
}

export function clearActiveConversation(): Promise<{
  conversation_id: string;
  deleted: number;
}> {
  return requestJson("/api/assistant/conversation", { method: "DELETE" });
}

export function sendAssistantMessage(
  content: string,
  conversationId?: string,
  speak = false,
  userConfirmed = false
): Promise<{
  conversation_id: string;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
  spoken_text?: string;
  model_used?: string | null;
  error_code?: string | null;
  speech_id?: string | null;
  timings?: Record<string, number>;
}> {
  return requestJson("/api/assistant/message", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      content,
      conversation_id: conversationId,
      speak,
      user_confirmed: userConfirmed,
    }),
  });
}

export function stopAssistantTurn(): Promise<{ state: string }> {
  return requestJson("/api/assistant/stop", { method: "POST" });
}

export function fetchConversations(query = ""): Promise<{
  conversations: ConversationSummary[];
}> {
  const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  return requestJson(`/api/conversations${qs}`);
}

export function createConversation(
  title = "New Conversation"
): Promise<{ conversation: ConversationSummary }> {
  return requestJson("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, make_active: true }),
  });
}

export function fetchConversationMessages(conversationId: string): Promise<{
  conversation: ConversationSummary;
  messages: ChatMessage[];
}> {
  return requestJson(`/api/conversations/${encodeURIComponent(conversationId)}/messages`);
}

export function activateConversation(conversationId: string): Promise<{
  conversation: ConversationSummary;
  messages: ChatMessage[];
}> {
  return requestJson(`/api/conversations/${encodeURIComponent(conversationId)}/activate`, {
    method: "POST",
  });
}

export function renameConversation(
  conversationId: string,
  title: string
): Promise<{ conversation: ConversationSummary }> {
  return requestJson(`/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
}

export function deleteConversation(
  conversationId: string
): Promise<{ deleted: boolean; conversation_id: string }> {
  return requestJson(`/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: "DELETE",
  });
}

export function fetchMemories(
  query = "",
  category: MemoryCategory | "" = ""
): Promise<{ memories: MemoryItem[] }> {
  const params = new URLSearchParams();
  if (query.trim()) params.set("q", query.trim());
  if (category) params.set("category", category);
  const qs = params.toString() ? `?${params.toString()}` : "";
  return requestJson(`/api/memory${qs}`);
}

export function saveMemory(payload: {
  content: string;
  category?: MemoryCategory;
  consent_given: boolean;
}): Promise<{ memory: MemoryItem }> {
  return requestJson("/api/memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function updateMemory(
  memoryId: number,
  payload: { content?: string; category?: MemoryCategory }
): Promise<{ memory: MemoryItem }> {
  return requestJson(`/api/memory/${memoryId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteMemory(
  memoryId: number
): Promise<{ deleted: boolean; memory_id: number }> {
  return requestJson(`/api/memory/${memoryId}`, { method: "DELETE" });
}

export function fetchVoiceStatus(): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/status");
}

export function fetchAudioDevices(): Promise<{
  microphones: AudioDevice[];
  outputs?: AudioDevice[];
  voices: TtsVoiceInfo[];
}> {
  return requestJson("/api/voice/devices");
}

export function fetchStartupStatus(): Promise<StartupStatus> {
  return requestJson<StartupStatus>("/api/voice/startup-status");
}

export function fetchVoiceDiagnostics(): Promise<VoiceDiagnostics> {
  return requestJson<VoiceDiagnostics>("/api/voice/diagnostics");
}

export function updatePublicSettings(payload: {
  auto_startup_greeting?: boolean;
  custom_vocabulary?: string[];
  groq_api_key?: string;
  groq_model?: string;
  groq_fallback_model?: string;
  language_preference?: LanguagePreference;
}): Promise<PublicSettings> {
  return requestJson<PublicSettings>("/api/settings", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function runMicTest(
  durationSeconds = 4.5,
  expectedText = "",
  saveRecording?: boolean
): Promise<MicTestResult> {
  return requestJson<MicTestResult>("/api/voice/mic-test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      duration_seconds: durationSeconds,
      expected_text: expectedText,
      save_recording: saveRecording,
    }),
  });
}

export function setDiagnosticConsent(enabled: boolean): Promise<{
  diagnostic_recording_consent: boolean;
  diagnostic_audio_ready: boolean;
}> {
  return requestJson("/api/voice/diagnostic-consent", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
}

export function calibrateMicrophone(
  ambientSeconds = 1.5,
  speechSeconds = 3.0
): Promise<MicCalibrationResult> {
  return requestJson<MicCalibrationResult>("/api/voice/calibrate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ambient_seconds: ambientSeconds, speech_seconds: speechSeconds }),
  });
}

export function getDiagnosticAudioUrl(cacheBust: number): string {
  return `${getApiBaseUrl()}/api/voice/diagnostic-audio?t=${cacheBust}`;
}

export function clearDiagnosticAudio(): Promise<{
  cleared: boolean;
  diagnostic_audio_ready: boolean;
}> {
  return requestJson("/api/voice/diagnostic-audio", { method: "DELETE" });
}

export function startVoice(continuous = false): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ continuous }),
  });
}

export function triggerVoiceListen(): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/listen", { method: "POST" });
}

export function stopVoice(): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/stop", { method: "POST" });
}

export function interruptSpeech(): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/interrupt", { method: "POST" });
}

export function speakSample(
  text: string,
  kind: "response" | "startup_greeting" | "system" = "response"
): Promise<{ started: boolean; kind?: string; status: VoiceStatus }> {
  return requestJson("/api/voice/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, kind }),
  });
}

export function triggerStartupGreeting(
  text?: string,
  options?: {
    frontend_ready?: boolean;
    avatar_ready?: boolean;
    session_id?: string;
    auto_listen_after?: boolean;
  }
): Promise<{
  started: boolean;
  already_triggered: boolean;
  waiting_for_provider: boolean;
  speech_id: string | null;
  status: VoiceStatus;
  startup_status?: StartupStatus;
}> {
  return requestJson("/api/voice/startup-greeting", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...(text ? { text } : {}),
      frontend_ready: options?.frontend_ready ?? true,
      avatar_ready: options?.avatar_ready ?? true,
      ...(options?.session_id ? { session_id: options.session_id } : {}),
      ...(options?.auto_listen_after !== undefined
        ? { auto_listen_after: options.auto_listen_after }
        : {}),
    }),
  });
}

export function updateVoiceConfig(payload: {
  device_index?: number | null;
  sensitivity?: number;
  conversation_timeout?: number;
  tts_rate?: number;
  tts_volume?: number;
  tts_voice?: string;
  tts_provider?: "f5_tts" | "sapi5";
  tts_fallback_voice?: string;
  tts_output_device_index?: number | null;
}): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/config", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function retryVoiceProvider(): Promise<VoiceStatus> {
  return requestJson<VoiceStatus>("/api/voice/retry-provider", { method: "POST" });
}

export function fetchAutomationApps(): Promise<{ apps: AutomationApp[] }> {
  return requestJson("/api/automation/apps");
}

export function launchAutomationApp(appName: string): Promise<ToolActionResponse> {
  return requestJson("/api/automation/apps/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ app_name: appName }),
  });
}

export function fetchApprovedWebsites(
  category = ""
): Promise<{ websites: ApprovedWebsite[] }> {
  const qs = category ? `?category=${encodeURIComponent(category)}` : "";
  return requestJson(`/api/automation/websites${qs}`);
}

export function addCustomPlatform(payload: {
  name: string;
  base_url: string;
  category?: string;
  search_url_template?: string | null;
}): Promise<{ platform: ApprovedWebsite }> {
  return requestJson("/api/automation/platforms", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function searchInsidePlatform(
  platform: string,
  query: string
): Promise<ToolActionResponse> {
  return requestJson("/api/automation/platforms/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ platform, query }),
  });
}

export function fetchMediaStatus(): Promise<MediaStatus> {
  return requestJson<MediaStatus>("/api/media/status");
}

export function searchYouTube(query: string): Promise<ToolActionResponse> {
  return requestJson("/api/media/youtube/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
}

export function playYouTube(query: string): Promise<ToolActionResponse> {
  return requestJson("/api/media/youtube/play", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
}

export function controlMedia(action: string): Promise<ToolActionResponse> {
  return requestJson("/api/media/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
}

export function openApprovedWebsite(target: string): Promise<ToolActionResponse> {
  return requestJson("/api/automation/websites/open", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target }),
  });
}

export function runGoogleSearch(query: string): Promise<ToolActionResponse> {
  return requestJson("/api/automation/google-search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
}

export function fetchAuditLogs(limit = 20): Promise<{ records: AuditRecord[] }> {
  return requestJson(`/api/automation/audit?limit=${limit}`);
}

export function fetchKnownFolders(): Promise<{ folders: KnownFolder[] }> {
  return requestJson("/api/files/folders");
}

export function searchFiles(
  q: string,
  ext = "",
  root = ""
): Promise<ToolActionResponse> {
  const params = new URLSearchParams();
  if (q.trim()) params.set("q", q.trim());
  if (ext.trim()) params.set("ext", ext.trim());
  if (root.trim()) params.set("root", root.trim());
  return requestJson(`/api/files/search?${params.toString()}`);
}

export function openFileTarget(target: string): Promise<ToolActionResponse> {
  return requestJson("/api/files/open", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target }),
  });
}

export function selectFileResult(
  index: number,
  openContaining = false
): Promise<ToolActionResponse> {
  return requestJson("/api/files/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ index, open_containing: openContaining }),
  });
}

export function fetchVisionStatus(): Promise<VisionStatus> {
  return requestJson<VisionStatus>("/api/vision/status");
}

export function updateVisionPermissions(payload: {
  screenshot_capture?: "allow" | "ask";
  image_analyze?: "allow" | "ask";
  ocr_extract?: "allow" | "ask";
  camera_capture?: "allow" | "ask";
}): Promise<VisionStatus> {
  return requestJson<VisionStatus>("/api/vision/permissions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function verifyVisionProvider(): Promise<VisionProviderInfo> {
  return requestJson<VisionProviderInfo>("/api/vision/verify-provider", {
    method: "POST",
  });
}

export function fetchMonitors(): Promise<{ monitors: MonitorBounds[] }> {
  return requestJson<{ monitors: MonitorBounds[] }>("/api/vision/screenshots/monitors");
}

export function fetchScreenshots(): Promise<{ screenshots: ScreenshotRecord[] }> {
  return requestJson<{ screenshots: ScreenshotRecord[] }>("/api/vision/screenshots");
}

export function captureScreenshot(payload: {
  mode: "full" | "window" | "region";
  region?: ScreenRegion;
  analyze?: boolean;
  question?: string;
  user_confirmed?: boolean;
}): Promise<{ screenshot: ScreenshotRecord; analysis: VisionAnalysis | null }> {
  return requestJson("/api/vision/screenshots/capture", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      user_confirmed: payload.user_confirmed ?? true,
    }),
  });
}

export function getScreenshotImageUrl(screenshotId: string): string {
  return `${getApiBaseUrl()}/api/vision/screenshots/${encodeURIComponent(screenshotId)}/image`;
}

export function askAboutScreenshot(
  screenshotId: string,
  question: string
): Promise<{ screenshot: ScreenshotRecord; analysis: VisionAnalysis }> {
  return requestJson(`/api/vision/screenshots/${encodeURIComponent(screenshotId)}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export function deleteScreenshot(
  screenshotId: string
): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/vision/screenshots/${encodeURIComponent(screenshotId)}`, {
    method: "DELETE",
  });
}

export function clearScreenshots(): Promise<{ cleared: number }> {
  return requestJson("/api/vision/screenshots", { method: "DELETE" });
}

export function extractScreenshotOcr(
  screenshotId: string,
  payload?: {
    language?: string;
    preprocess?: boolean;
    region?: ScreenRegion;
  }
): Promise<{ ocr: OcrResult; document_bundle: DocumentBundle }> {
  return requestJson(`/api/vision/screenshots/${encodeURIComponent(screenshotId)}/ocr`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload ?? {}),
  });
}

export function uploadOcrDocument(
  file: File,
  language = "eng",
  preprocess = true
): Promise<DocumentBundle> {
  const form = new FormData();
  form.append("file", file);
  form.append("language", language);
  form.append("preprocess", preprocess ? "true" : "false");
  return requestJson<DocumentBundle>("/api/vision/documents/upload", {
    method: "POST",
    body: form,
  });
}

export function fetchDocuments(): Promise<{ documents: DocumentRecord[] }> {
  return requestJson<{ documents: DocumentRecord[] }>("/api/vision/documents");
}

export function fetchDocumentBundle(docId: string): Promise<DocumentBundle> {
  return requestJson<DocumentBundle>(`/api/vision/documents/${encodeURIComponent(docId)}`);
}

export function getDocumentPreviewUrl(docId: string, page = 1): string {
  return `${getApiBaseUrl()}/api/vision/documents/${encodeURIComponent(docId)}/preview?page=${page}`;
}

export function analyzeDocument(
  docId: string,
  task: DocumentTaskType,
  question = ""
): Promise<{ document: DocumentRecord; analysis: DocumentAnalysisOutput }> {
  return requestJson(`/api/vision/documents/${encodeURIComponent(docId)}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task, question }),
  });
}

export function deleteDocument(docId: string): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/vision/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
}

export function clearDocuments(): Promise<{ cleared: number }> {
  return requestJson("/api/vision/documents", { method: "DELETE" });
}

export function uploadUnderstandingImage(file: File): Promise<{ image: StoredImageRecord }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<{ image: StoredImageRecord }>("/api/vision/images/upload", {
    method: "POST",
    body: form,
  });
}

export function fetchUnderstandingImages(): Promise<{ images: StoredImageRecord[] }> {
  return requestJson<{ images: StoredImageRecord[] }>("/api/vision/images");
}

export function getUnderstandingImagePreviewUrl(imageId: string): string {
  return `${getApiBaseUrl()}/api/vision/images/${encodeURIComponent(imageId)}/preview`;
}

export function analyzeUnderstandingImage(payload: {
  image_id?: string;
  screenshot_id?: string;
  mode: Exclude<ImageAnalysisMode, "compare">;
  question?: string;
  user_confirmed?: boolean;
}): Promise<{ analysis: ImageUnderstandingOutput; image: StoredImageRecord | null }> {
  return requestJson("/api/vision/images/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      user_confirmed: payload.user_confirmed ?? true,
    }),
  });
}

export function askUnderstandingImage(payload: {
  image_id?: string;
  screenshot_id?: string;
  question: string;
  user_confirmed?: boolean;
}): Promise<{ analysis: ImageUnderstandingOutput; image: StoredImageRecord | null }> {
  return requestJson("/api/vision/images/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      user_confirmed: payload.user_confirmed ?? true,
    }),
  });
}

export function compareUnderstandingImages(payload: {
  primary_image_id?: string;
  primary_screenshot_id?: string;
  secondary_image_id?: string;
  secondary_screenshot_id?: string;
  question?: string;
  user_confirmed?: boolean;
}): Promise<{ analysis: ImageUnderstandingOutput }> {
  return requestJson("/api/vision/images/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      user_confirmed: payload.user_confirmed ?? true,
    }),
  });
}

export function deleteUnderstandingImage(
  imageId: string
): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/vision/images/${encodeURIComponent(imageId)}`, {
    method: "DELETE",
  });
}

export function clearUnderstandingImages(): Promise<{ cleared: number }> {
  return requestJson("/api/vision/images", { method: "DELETE" });
}

export function fetchDetectionStatus(): Promise<DetectionStatusResponse> {
  return requestJson<DetectionStatusResponse>("/api/vision/detection/status");
}

export function fetchDetectionHistory(): Promise<{ results: DetectionRecord[] }> {
  return requestJson<{ results: DetectionRecord[] }>("/api/vision/detection/history");
}

export function analyzeObjectDetection(payload: {
  image_id?: string;
  screenshot_id?: string;
  confidence_threshold?: number;
  class_filter?: string[];
  device?: DetectionDevice;
  include_scene?: boolean;
  include_vlm_summary?: boolean;
  user_confirmed?: boolean;
}): Promise<DetectionAnalyzeResponse> {
  return requestJson<DetectionAnalyzeResponse>("/api/vision/detection/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getDetectionPreviewUrl(resultId: string): string {
  return `${getApiBaseUrl()}/api/vision/detection/${encodeURIComponent(resultId)}/preview`;
}

export function deleteDetectionResult(
  resultId: string
): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/vision/detection/${encodeURIComponent(resultId)}`, {
    method: "DELETE",
  });
}

export function clearDetectionHistory(): Promise<{ cleared: number }> {
  return requestJson("/api/vision/detection", { method: "DELETE" });
}

export function fetchWebcamDevices(
  refresh = false
): Promise<{ devices: CameraDeviceInfo[] }> {
  return requestJson(`/api/vision/webcam/devices?refresh=${refresh ? "true" : "false"}`);
}

export function fetchWebcamStatus(): Promise<WebcamStatus> {
  return requestJson<WebcamStatus>("/api/vision/webcam/status");
}

export function startWebcam(payload: {
  device_index?: number;
  width?: number;
  height?: number;
  target_fps?: number;
  confidence_threshold?: number;
  device?: DetectionDevice;
  user_confirmed?: boolean;
}): Promise<WebcamStatus> {
  return requestJson<WebcamStatus>("/api/vision/webcam/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...payload,
      user_confirmed: payload.user_confirmed ?? true,
    }),
  });
}

export function stopWebcam(): Promise<WebcamStatus> {
  return requestJson<WebcamStatus>("/api/vision/webcam/stop", { method: "POST" });
}

export function fetchWebcamSnapshot(): Promise<WebcamStatus> {
  return requestJson<WebcamStatus>("/api/vision/webcam/snapshot");
}

export function getWebcamWsUrl(): string {
  if (typeof window !== "undefined" && window.location.protocol === "file:") {
    return "ws://127.0.0.1:8000/api/vision/webcam/ws";
  }
  const proto = typeof window !== "undefined" && window.location.protocol === "https:" ? "wss" : "ws";
  const host = typeof window !== "undefined" ? window.location.host : "127.0.0.1:8000";
  return `${proto}://${host}/api/vision/webcam/ws`;
}

export function fetchVisualMemory(params?: {
  conversation_id?: string;
  q?: string;
  limit?: number;
}): Promise<{ items: VisualContextItem[]; count: number }> {
  const qs = new URLSearchParams();
  if (params?.conversation_id) qs.set("conversation_id", params.conversation_id);
  if (params?.q?.trim()) qs.set("q", params.q.trim());
  if (params?.limit) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson(`/api/vision/memory${suffix}`);
}

export function followUpVisualMemory(
  itemId: string,
  payload: {
    question: string;
    conversation_id?: string;
    use_vision?: boolean;
    user_confirmed?: boolean;
  }
): Promise<VisualFollowUpResponse> {
  return requestJson<VisualFollowUpResponse>(
    `/api/vision/memory/${encodeURIComponent(itemId)}/follow-up`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function compareVisualMemoryItems(payload: {
  primary_item_id: string;
  secondary_item_id: string;
  question: string;
  user_confirmed?: boolean;
}): Promise<VisualCompareResponse> {
  return requestJson<VisualCompareResponse>("/api/vision/memory/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function saveVisualMemoryToLongTerm(
  itemId: string,
  payload: {
    custom_note?: string;
    category?: "fact" | "project" | "workflow" | "preference" | "personal" | "general";
    user_confirmed: boolean;
  }
): Promise<VisualSaveMemoryResponse> {
  return requestJson<VisualSaveMemoryResponse>(
    `/api/vision/memory/${encodeURIComponent(itemId)}/save`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function deleteVisualMemoryItem(
  itemId: string
): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/vision/memory/${encodeURIComponent(itemId)}`, {
    method: "DELETE",
  });
}

export function clearVisualMemorySession(
  conversationId?: string
): Promise<{ cleared: number }> {
  const qs = conversationId ? `?conversation_id=${encodeURIComponent(conversationId)}` : "";
  return requestJson(`/api/vision/memory${qs}`, { method: "DELETE" });
}

export function fetchSystemOverview(): Promise<import("../types/jarvis").SystemOverviewResponse> {
  return requestJson("/api/system/overview");
}

export function controlSystemVolume(payload: {
  action: "volume_up" | "volume_down" | "volume_set" | "mute" | "unmute";
  volume_percent?: number;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/volume", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function controlSystemBrightness(payload: {
  action: "up" | "down" | "set" | "status" | "min" | "max";
  percent?: number;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/brightness", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function controlSystemWifi(payload: {
  action: "status" | "list" | "connect" | "disconnect" | "enable" | "disable";
  ssid?: string;
  user_confirmed?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/wifi", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function controlSystemBluetooth(payload: {
  action: "status" | "list" | "enable" | "disable" | "connect" | "disconnect";
  device_name?: string;
  user_confirmed?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/bluetooth", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function controlSystemPower(payload: {
  action: "status" | "lock" | "sleep" | "restart" | "shutdown" | "cancel_shutdown";
  delay_seconds?: number;
  user_confirmed?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/power", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchSystemProcesses(): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/processes");
}

export function controlSystemWindow(payload: {
  action: "focus" | "minimize" | "maximize";
  target: string;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/processes/window", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function closeSystemProcess(payload: {
  target: string;
  force?: boolean;
  user_confirmed?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/system/processes/close", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchProductivityOverview(): Promise<
  import("../types/jarvis").ProductivityOverviewResponse
> {
  return requestJson("/api/productivity/overview");
}

export function createProductivityTask(payload: {
  title: string;
  description?: string;
  due_date?: string | null;
  due_time?: string | null;
  due_text?: string;
  priority?: string;
  category?: string;
  tags?: string[];
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/tasks", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updateProductivityTask(
  taskId: string,
  payload: Record<string, unknown>
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/tasks/${encodeURIComponent(taskId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteProductivityTask(
  taskId: string,
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(
    `/api/productivity/tasks/${encodeURIComponent(taskId)}?user_confirmed=${userConfirmed}`,
    { method: "DELETE" }
  );
}

export function createProductivityReminder(payload: {
  title: string;
  when_text?: string;
  remind_at_utc?: string | null;
  recurrence?: string;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/reminders", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function snoozeProductivityReminder(
  reminderId: string,
  minutes = 15
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/reminders/${encodeURIComponent(reminderId)}/snooze`, {
    method: "POST",
    body: JSON.stringify({ minutes }),
  });
}

export function rescheduleProductivityReminder(
  reminderId: string,
  payload: { when_text?: string; remind_at_utc?: string | null }
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/reminders/${encodeURIComponent(reminderId)}/reschedule`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function setProductivityReminderStatus(
  reminderId: string,
  status: "dismissed" | "completed" | "cancelled"
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/reminders/${encodeURIComponent(reminderId)}/status`, {
    method: "POST",
    body: JSON.stringify({ status }),
  });
}

export function deleteProductivityReminder(
  reminderId: string,
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(
    `/api/productivity/reminders/${encodeURIComponent(reminderId)}?user_confirmed=${userConfirmed}`,
    { method: "DELETE" }
  );
}

export function fetchProductivityNotes(params?: {
  include_archived?: boolean;
  q?: string;
}): Promise<{ notes: import("../types/jarvis").ProductivityNote[] }> {
  const qs = new URLSearchParams();
  if (params?.include_archived) qs.set("include_archived", "true");
  if (params?.q?.trim()) qs.set("q", params.q.trim());
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson(`/api/productivity/notes${suffix}`);
}

export function createProductivityNote(payload: {
  title?: string;
  content: string;
  category?: string;
  tags?: string[];
  pinned?: boolean;
  save_to_memory?: boolean;
  memory_consent_given?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/notes", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updateProductivityNote(
  noteId: string,
  payload: Record<string, unknown>
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/notes/${encodeURIComponent(noteId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteProductivityNote(
  noteId: string,
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(
    `/api/productivity/notes/${encodeURIComponent(noteId)}?user_confirmed=${userConfirmed}`,
    { method: "DELETE" }
  );
}

export function createCalendarEvent(payload: {
  title: string;
  when_text?: string;
  start_at_utc?: string | null;
  duration_minutes?: number;
  category?: string;
  location?: string;
  recurrence?: string;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/calendar", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteCalendarEvent(
  eventId: string,
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(
    `/api/productivity/calendar/${encodeURIComponent(eventId)}?user_confirmed=${userConfirmed}`,
    { method: "DELETE" }
  );
}

export function startFocusSession(payload: {
  subject: string;
  duration_minutes?: number;
  mode?: string;
  task_id?: string | null;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/focus/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function pauseFocusSession(
  sessionId: string
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/focus/${encodeURIComponent(sessionId)}/pause`, {
    method: "POST",
  });
}

export function resumeFocusSession(
  sessionId: string
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/focus/${encodeURIComponent(sessionId)}/resume`, {
    method: "POST",
  });
}

export function finishFocusSession(
  sessionId: string,
  status: "completed" | "cancelled" = "completed"
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/focus/${encodeURIComponent(sessionId)}/finish`, {
    method: "POST",
    body: JSON.stringify({ status }),
  });
}

export function fetchDailyPlan(
  availableMinutes?: number
): Promise<{
  date: string;
  working_hours: string;
  blocks: Array<Record<string, unknown>>;
  top_priorities: Array<{ id: string; title: string; priority: string }>;
  overdue_count: number;
}> {
  const qs = availableMinutes ? `?available_minutes=${availableMinutes}` : "";
  return requestJson(`/api/productivity/plan${qs}`);
}

export function deferLowPriorityTasks(
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/plan/defer-low-priority", {
    method: "POST",
    body: JSON.stringify({ user_confirmed: userConfirmed }),
  });
}

export function fetchDailyBriefing(): Promise<{
  date: string;
  friendly_date: string;
  summary: string;
}> {
  return requestJson("/api/productivity/briefing");
}

export function updateNotificationStatus(
  notifId: string,
  status: "unread" | "acknowledged" | "snoozed" | "dismissed"
): Promise<{ notification: import("../types/jarvis").ProductivityNotificationRecord }> {
  return requestJson(`/api/productivity/notifications/${encodeURIComponent(notifId)}/status`, {
    method: "POST",
    body: JSON.stringify({ status }),
  });
}

export function updateNotificationPreferences(payload: Record<string, unknown>): Promise<{
  preferences: import("../types/jarvis").ProductivityOverviewResponse["notification_preferences"];
}> {
  return requestJson("/api/productivity/notifications/preferences", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function setProductivityPreference(payload: {
  key: string;
  value: unknown;
  consent_given?: boolean;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/preferences", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function createEmailDraft(payload: {
  recipient: string;
  subject: string;
  body: string;
}): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson("/api/productivity/email/drafts", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function sendEmailDraft(
  draftId: string,
  userConfirmed: boolean
): Promise<import("../types/jarvis").ToolExecutionResponse> {
  return requestJson(`/api/productivity/email/drafts/${encodeURIComponent(draftId)}/send`, {
    method: "POST",
    body: JSON.stringify({ user_confirmed: userConfirmed }),
  });
}

export function deleteEmailDraft(
  draftId: string,
  userConfirmed: boolean
): Promise<{ deleted: boolean; draft_id: string }> {
  return requestJson(
    `/api/productivity/email/drafts/${encodeURIComponent(draftId)}?user_confirmed=${userConfirmed}`,
    { method: "DELETE" }
  );
}
