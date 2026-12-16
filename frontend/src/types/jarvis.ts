export type AssistantState =
  | "idle"
  | "listening"
  | "processing"
  | "thinking"
  | "speaking"
  | "interrupted"
  | "executing_action"
  | "error"
  | "offline";

export type NavPageId =
  | "home"
  | "conversations"
  | "memory"
  | "automation"
  | "files"
  | "vision"
  | "productivity"
  | "monitor"
  | "settings"
  | "about";

export interface HealthResponse {
  status: "ok" | "degraded";
  app: string;
  version: string;
  env: string;
  state: AssistantState;
  turn_id: number;
  services: {
    backend: boolean;
    database: boolean;
    ai_configured: boolean;
    ai_connected: boolean;
    active_model: string | null;
    preferred_model_available: boolean;
    microphone_ready: boolean;
    voice_engine_ready: boolean;
    voice_mode?: string;
  };
  database_path: string;
  timestamp: string;
}

export type LanguagePreference = "auto" | "en" | "hi" | "hinglish";

export interface VoiceStatus {
  active: boolean;
  voice_mode: "off" | "wake_word" | "continuous";
  microphone_ready: boolean;
  microphone_error: string | null;
  microphone_name?: string;
  device_index: number | null;
  wake_word: string;
  wake_word_ready: boolean;
  wake_word_error: string | null;
  tts_ready: boolean;
  tts_error: string | null;
  is_speaking: boolean;
  sensitivity: number;
  conversation_timeout: number;
  ambient_rms: number;
  speech_threshold: number;
  last_transcript: string;
  last_error: string | null;
  tts_rate: number;
  tts_volume: number;
  tts_voice: string;
  tts_provider?: "f5_tts" | "edge_hindi" | "sapi5" | "pyttsx3" | "none";
  tts_provider_preferred?: "f5_tts" | "sapi5";
  tts_voice_profile?: string;
  tts_provider_status?: "connected" | "loading" | "fallback_active" | "error" | "unavailable";
  tts_provider_detail?: string;
  tts_fallback_voice?: string;
  tts_vram_mb?: number | null;
  tts_output_device_index?: number | null;
  tts_output_device_name?: string;
  audio_output_ready?: boolean;
  startup_phase?: string;
  auto_startup_greeting?: boolean;
  stt_provider?: string;
  language_mode?: LanguagePreference;
  detected_input_language?: string;
  current_response_language?: string;
  is_code_switched?: boolean;
}

export interface StartupMilestone {
  offset_ms: number;
  detail: string;
}

export interface StartupStatus {
  phase: "initializing" | "requested" | "synthesizing" | "playing" | "completed" | "failed";
  audio_output_device: string;
  error: string | null;
  milestones: Record<string, StartupMilestone>;
  missing: string[];
}

export interface MicCalibrationResult {
  status: string;
  mic_name?: string;
  ambient_rms?: number;
  speech_rms?: number;
  speech_peak?: number;
  estimated_snr_db?: number;
  clipping_percent?: number;
  clipping_detected?: boolean;
  recommended_threshold?: number;
  recommended_sensitivity?: number;
  signal_quality?: string;
  error?: string;
}

export interface VoiceDiagnostics {
  selected_mic_name: string;
  device_index: number | null;
  resolved_device_index: number | null;
  connection_status: string;
  input_sample_rate: number;
  target_sample_rate: number;
  input_channels: number;
  live_input_rms: number;
  noise_floor_rms: number;
  speech_threshold: number;
  vad_listening: boolean;
  recording: boolean;
  vad_engine?: string;
  vad_speech_prob?: number;
  vad_threshold?: number;
  pre_roll_ms?: number;
  post_roll_ms?: number;
  silence_timeout_short_ms?: number;
  silence_timeout_long_ms?: number;
  clipping_detected?: boolean;
  rejected_transcripts?: number;
  last_rejection_reason?: string | null;
  calibration?: MicCalibrationResult | null;
  last_transcript: string;
  stt_provider: string;
  stt_model?: string;
  stt_escalated?: boolean;
  stt_confidence_logprob?: number | null;
  stt_no_speech_prob?: number | null;
  transcription_duration_ms: number | null;
  recognition_error: string | null;
  microphone_error: string | null;
  output_device_index: number | null;
  output_device_name: string;
  audio_output_ready: boolean;
  diagnostic_audio_ready?: boolean;
  diagnostic_recording_consent?: boolean;
  host_api?: string;
  low_latency_ms?: number | null;
  mic_health?: string;
  dead_channels?: number[];
  channel_dc_offsets?: number[];
  phase_status?: string;
  pipeline_stage?: string;
  detected_intent?: string | null;
  identified_target?: string | null;
  planned_action?: string | null;
  execution_result?: string | null;
  raw_transcript?: string | null;
  normalized_transcript?: string | null;
  error_category?: string | null;
  stage_latencies?: Record<string, number>;
  latency_summary?: {
    sample_count: number;
    total_turns: number;
    failure_rate: number;
    timeout_rate: number;
    percentiles: Record<string, { p50?: number | null; p90?: number | null; p95?: number | null }>;
  };
  stt_reliability?: string;
  transcript_candidates?: string[];
  detected_input_language?: string;
  current_response_language?: string;
  raw_rms?: number;
  raw_peak?: number;
  processed_rms?: number;
  processed_peak?: number;
  per_channel_rms?: number[];
  estimated_snr_db?: number | null;
  clipping_percent?: number;
  audio_duration_ms?: number;
  resampling_quality?: string;
  vad_start_ms?: number | null;
  vad_end_ms?: number | null;
  startup?: StartupStatus;
}

export interface MicTestResult {
  status: string;
  transcript: string;
  raw_transcript?: string;
  expected_text?: string | null;
  wer?: number | null;
  cer?: number | null;
  detected_language?: string | null;
  reliability?: string;
  uncertain?: boolean;
  transcript_candidates?: string[];
  audio_quality_ok?: boolean;
  detected_intent?: string | null;
  identified_target?: string | null;
  parameters?: Record<string, unknown>;
  planned_action?: string | null;
  safe_to_execute?: boolean;
  confirmation_required?: boolean;
  uncertainty_reason?: string | null;
  provider: string;
  stt_model?: string;
  escalated?: boolean;
  avg_logprob?: number | null;
  no_speech_prob?: number | null;
  gate_reason?: string | null;
  duration_ms: number;
  nlu_ms?: number;
  processing_ms?: number;
  peak_rms: number;
  avg_rms: number;
  sample_rate: number;
  channels: number;
  mic_name: string;
  diagnostic_audio_ready?: boolean;
  raw_rms?: number;
  raw_peak?: number;
  processed_rms?: number;
  processed_peak?: number;
  per_channel_rms?: number[];
  estimated_snr_db?: number | null;
  clipping_percent?: number;
  audio_duration_ms?: number;
  resampling_quality?: string;
  vad_start_ms?: number | null;
  vad_end_ms?: number | null;
  error: string | null;
}

export interface AudioDevice {
  index: number;
  name: string;
  channels: number;
  default_samplerate: number;
  is_default: boolean;
  host_api?: string;
  low_latency_ms?: number | null;
}

export interface TtsVoiceInfo {
  id: string;
  name: string;
}

export interface AutomationApp {
  id: string;
  display_name: string;
  aliases: string[];
  available: boolean;
  resolved_path: string | null;
  source?: "registry" | "start_menu";
}

export interface ApprovedWebsite {
  id: string;
  name: string;
  category: string;
  base_url: string;
  search_url_template: string | null;
  search_support: "url_template" | "ai_query_url" | "open_only";
  requires_login: boolean;
  aliases: string[];
  custom: boolean;
}

export interface YouTubeVideoItem {
  index: number;
  title: string;
  url: string;
  channel: string;
  duration_seconds: number | null;
}

export interface MediaStatus {
  playback_state: "stopped" | "playing" | "paused";
  last_video: {
    title: string;
    url: string;
    channel: string;
    duration_seconds: number | null;
  } | null;
  volume_percent: number | null;
  muted: boolean | null;
  limitation_note: string;
}

export interface AuditRecord {
  id: number;
  conversation_id: string | null;
  action_name: string;
  request_json: string;
  permission_result: string;
  execution_result: string;
  detail: string;
  created_at: string;
}

export interface KnownFolder {
  key: string;
  label: string;
  path: string;
  exists: boolean;
}

export interface FileMatch {
  index: number;
  name: string;
  path: string;
  parent_dir: string;
  is_dir: boolean;
  size_bytes: number;
}

export interface ToolActionResponse {
  success: boolean;
  implemented: boolean;
  message: string;
  data: Record<string, unknown>;
}

export interface ChatMessage {
  id: number;
  conversation_id: string;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  action_status?: string | null;
  input_mode: "voice" | "text";
  interrupted: number;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  started_at: string;
  last_active_at: string;
  summary: string;
  is_active: number;
  message_count?: number;
}

export type MemoryCategory =
  | "preference"
  | "project"
  | "personal"
  | "fact"
  | "workflow"
  | "general";

export interface MemoryItem {
  id: number;
  category: MemoryCategory;
  content: string;
  keywords: string;
  source_conversation_id: string | null;
  consent_given: boolean;
  importance: number;
  created_at: string;
  updated_at: string;
}

export interface PublicSettings {
  app_name: string;
  env: string;
  ai_provider: string;
  groq_configured: boolean;
  groq_key_masked: string;
  groq_model: string;
  groq_fallback_model: string;
  active_model: string | null;
  preferred_model_available: boolean;
  active_model_available?: boolean;
  available_models?: string[];
  approved_chat_models?: string[];
  last_model_error?: string | null;
  model_migration_notices?: string[];
  vision_model: string;
  wake_word: string;
  conversation_timeout: number;
  tts_rate: number;
  tts_volume: number;
  auto_startup_greeting?: boolean;
  stt_primary_model?: string;
  stt_secondary_model?: string;
  custom_vocabulary?: string[];
  default_vocabulary?: string[];
  language_preference?: LanguagePreference;
  detected_input_language?: string;
  current_response_language?: string;
  is_code_switched?: boolean;
  active_stt_provider?: string;
  active_tts_provider?: string;
}

export interface VerifyAiResponse {
  connected: boolean;
  preferred_model: string;
  fallback_model?: string;
  active_model: string | null;
  preferred_available: boolean;
  available_models_count: number;
  available_models: string[];
  error_code: string | null;
  last_model_error?: string | null;
  message: string;
}

export interface WsEvent<T = Record<string, unknown>> {
  type: string;
  payload: T;
  timestamp: string;
}

export interface BackendLifecycleStatus {
  status: "starting" | "connected" | "error" | "stopped";
  message: string;
  url: string;
}

export interface JarvisDesktopBridge {
  platform: string;
  appLaunchId?: string;
  minimizeWindow: () => Promise<void>;
  toggleMaximizeWindow: () => Promise<boolean>;
  closeWindow: () => Promise<void>;
  isWindowMaximized: () => Promise<boolean>;
  getBackendStatus: () => Promise<BackendLifecycleStatus>;
  restartBackend: () => Promise<BackendLifecycleStatus>;
  showNotification?: (title: string, body: string) => Promise<boolean>;
  onBackendStatus: (cb: (status: BackendLifecycleStatus) => void) => () => void;
  onMaximizeChange: (cb: (isMaximized: boolean) => void) => () => void;
}

export interface VisionProviderInfo {
  configured: boolean;
  preferred_model: string;
  active_model: string | null;
  verified: boolean;
  available_models: string[];
  note: string;
}

export interface VisionStatus {
  provider: VisionProviderInfo;
  tesseract_available: boolean;
  ocr_available?: boolean;
  ocr_languages?: string[];
  screenshot_count: number;
  document_count?: number;
  image_count?: number;
  visual_memory_count?: number;
  detection_available?: boolean;
  scene_available?: boolean;
  face_detection_available?: boolean;
  permissions: {
    screenshot_capture: "allow" | "ask";
    image_analyze: "allow" | "ask";
    ocr_extract?: "allow" | "ask";
    camera_capture?: "allow" | "ask";
  };
}

export interface MonitorBounds {
  index: number;
  left: number;
  top: number;
  width: number;
  height: number;
  is_virtual: boolean;
}

export interface ScreenRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ScreenshotRecord {
  id: string;
  mode: "full" | "window" | "region";
  window_title: string;
  region: ScreenRegion | null;
  width: number;
  height: number;
  size_bytes: number;
  created_at: string;
  analyzed: boolean;
  last_question: string;
  last_answer: string;
  model_used: string;
  image_url: string;
}

export interface VisionAnalysis {
  success: boolean;
  answer: string;
  model_used: string | null;
  error_code: string | null;
  error_message: string;
  latency_ms: number;
  compressed_bytes: number;
  width: number;
  height: number;
}

export type DocumentTaskType =
  | "summarize"
  | "key_points"
  | "entities_dates"
  | "topics"
  | "tables_numbers"
  | "structured"
  | "qa";

export interface DocumentPageResult {
  page_number: number;
  extraction_method: "pdf_text" | "ocr" | "mixed";
  text: string;
  headings: string[];
  tables: string[];
  mean_confidence: number;
  word_count: number;
  low_confidence_count: number;
  warnings: string[];
}

export interface DocumentRecord {
  id: string;
  filename: string;
  source_type: "pdf" | "image" | "screenshot";
  mime_type: string;
  size_bytes: number;
  page_count: number;
  language: string;
  extraction_summary: string;
  mean_confidence: number;
  total_words: number;
  warnings: string[];
  created_at: string;
  sha256_prefix: string;
  last_ai_task: string;
  last_ai_answer: string;
  last_ai_model: string;
  preview_url: string;
}

export interface DocumentBundle {
  document: DocumentRecord;
  pages: DocumentPageResult[];
  full_text: string;
}

export interface DocumentAnalysisOutput {
  success: boolean;
  task: DocumentTaskType;
  answer: string;
  model_used: string | null;
  error_code: string | null;
  error_message: string;
  sent_chars: number;
  truncated: boolean;
  cloud_sent: boolean;
}

export interface OcrResult {
  text: string;
  language: string;
  mean_confidence: number;
  word_count: number;
  low_confidence_count: number;
  warnings: string[];
  width: number;
  height: number;
  preprocess?: {
    applied_steps: string[];
    osd_rotation_deg: number;
    deskew_angle_deg: number;
    processed_width: number;
    processed_height: number;
  } | null;
}

export type ImageAnalysisMode =
  | "describe"
  | "objects"
  | "scene"
  | "chart_diagram"
  | "screenshot"
  | "qa"
  | "compare";

export interface StoredImageRecord {
  id: string;
  filename: string;
  mime_type: string;
  format_name: string;
  width: number;
  height: number;
  size_bytes: number;
  sha256_prefix: string;
  created_at: string;
  last_mode: string;
  last_summary: string;
  last_model: string;
  preview_url: string;
}

export interface DetectedObjectItem {
  name: string;
  location: string;
  description: string;
  confidence: number | null;
}

export interface ImageUnderstandingOutput {
  success: boolean;
  mode: ImageAnalysisMode;
  summary: string;
  raw_answer: string;
  structured: {
    objects?: DetectedObjectItem[];
    sections?: Record<string, string>;
  };
  objects: DetectedObjectItem[];
  model_used: string | null;
  error_code: string | null;
  error_message: string;
  latency_ms: number;
  width: number;
  height: number;
  compressed_bytes: number;
  cloud_sent: boolean;
}

export type DetectionDevice = "auto" | "gpu" | "cpu";

export interface DetectedBox {
  object_index: number;
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  width: number;
  height: number;
  normalized_xyxy: [number, number, number, number];
}

export interface DetectionRecord {
  id: string;
  source_name: string;
  model_name: string;
  coordinate_convention: string;
  requested_device: string;
  execution_provider: string;
  confidence_threshold: number;
  image_width: number;
  image_height: number;
  total_count: number;
  counts_by_class: Record<string, number>;
  detections: DetectedBox[];
  inference_ms: number;
  class_filter: string[];
  created_at: string;
  preview_url: string;
}

export interface SceneCandidate {
  category: string;
  raw_label: string;
  confidence: number;
}

export interface SceneRecognitionResult {
  success: boolean;
  primary_scene: string;
  raw_label: string;
  confidence: number | null;
  uncertain: boolean;
  secondary_categories: SceneCandidate[];
  explanation: string;
  model_name: string;
  execution_provider: string;
  inference_ms: number;
  error_code: string | null;
  error_message: string;
}

export interface DetectionStatusResponse {
  detection: {
    model_name: string;
    model_license: string;
    model_available: boolean;
    supported_class_count: number;
    supported_classes: string[];
    coordinate_convention: string;
    default_device: string;
    available_providers: string[];
    gpu_available: boolean;
    preferred_execution_provider: string;
    history_count: number;
  };
  scene: {
    model_name: string;
    model_license: string;
    model_available: boolean;
    category_count: number;
    default_device: string;
  };
}

export interface DetectionAnalyzeResponse {
  detection: DetectionRecord;
  scene: SceneRecognitionResult | null;
  ai_interpretation: ImageUnderstandingOutput | null;
}

export interface CameraDeviceInfo {
  index: number;
  name: string;
  backend: string;
  width: number;
  height: number;
}

export interface DetectedFace {
  track_id: number | null;
  bbox_xyxy: [number, number, number, number];
  normalized_xyxy: [number, number, number, number];
  confidence: number;
  center: [number, number];
  normalized_center: [number, number];
  frame_region: string;
}

export interface WebcamStatus {
  active: boolean;
  device_index: number | null;
  device_name: string;
  resolution: { width: number; height: number };
  target_fps: number;
  actual_fps: number;
  latency_ms: number;
  confidence_threshold: number;
  face_present: boolean;
  face_count: number;
  faces: DetectedFace[];
  active_track_ids: number[];
  execution_provider: string;
  model_available: boolean;
  dropped_frames: number;
  error: string;
  permission?: "allow" | "ask";
  frame_jpeg_b64?: string;
}

export type VisualSourceType =
  | "screenshot"
  | "uploaded_image"
  | "document_ocr"
  | "object_detection"
  | "scene_recognition"
  | "webcam_snapshot";

export interface VisualContextItem {
  id: string;
  conversation_id: string | null;
  source_type: VisualSourceType;
  source_ref_id: string;
  title: string;
  thumbnail_url: string;
  width: number;
  height: number;
  ocr_summary: string;
  ocr_confidence: number | null;
  object_summary: string;
  object_counts: Record<string, number>;
  scene_category: string;
  scene_confidence: number | null;
  user_question: string;
  analysis_summary: string;
  provenance: Record<string, boolean>;
  saved_memory_id: number | null;
  is_temporary: boolean;
  saved_to_long_term: boolean;
  expires_at: string;
  created_at: string;
  updated_at: string;
}

export interface VisualFollowUpResponse {
  item: VisualContextItem;
  answer: string;
  used_vision_model: boolean;
  model_used: string;
}

export interface VisualCompareResponse {
  primary: VisualContextItem;
  secondary: VisualContextItem;
  answer: string;
  model_used: string;
  used_vision_model: boolean;
}

export interface VisualSaveMemoryResponse {
  item: VisualContextItem;
  memory: MemoryItem;
}

export interface SystemProcessWindow {
  hwnd: number;
  pid: number;
  process_name: string;
  title: string;
  is_foreground: boolean;
}

export interface SystemOverviewResponse {
  volume: {
    supported: boolean;
    volume_percent: number | null;
    muted: boolean | null;
    error: string | null;
  };
  brightness: {
    supported: boolean;
    brightness_percent: number | null;
    displays: Array<Record<string, unknown>>;
    error: string | null;
  };
  battery: {
    present: boolean;
    percent: number | null;
    charging: boolean | null;
    ac_connected: boolean | null;
    minutes_remaining: number | null;
    low_battery_warning: boolean | null;
    health_percent: number | null;
    error: string | null;
  };
  wifi: {
    supported: boolean;
    connected: boolean;
    state: string | null;
    ssid: string | null;
    interface_name: string | null;
    error: string | null;
  };
  bluetooth: {
    supported: boolean;
    enabled: boolean | null;
    state: string | null;
    devices: Array<Record<string, unknown>>;
    connected_devices: Array<Record<string, unknown>>;
    error: string | null;
  };
  system_info: {
    cpu_percent?: number;
    cpu_cores_logical?: number;
    ram_percent?: number;
    ram_used_gb?: number;
    ram_available_gb?: number;
    ram_total_gb?: number;
    disk_percent?: number;
    disk_free_gb?: number;
    disk_total_gb?: number;
    gpu?: {
      available: boolean;
      name: string | null;
      vram_total_mb?: number;
      vram_used_mb?: number;
      utilization_percent?: number;
      temperature_c?: number;
    };
    os_version?: string;
    uptime_hours?: number;
    system_time?: string;
    displays?: Array<{
      index: number;
      device: string;
      primary: boolean;
      width: number;
      height: number;
    }>;
    network_up?: boolean;
    error?: string;
  };
  active_application: SystemProcessWindow | null;
}

export interface ToolExecutionResponse {
  success: boolean;
  implemented: boolean;
  message: string;
  data: Record<string, unknown>;
}

export interface ProductivityTask {
  id: string;
  title: string;
  description: string;
  due_date: string | null;
  due_time: string | null;
  due_at_utc: string | null;
  priority: "low" | "medium" | "high" | "urgent";
  status: "pending" | "in_progress" | "completed" | "cancelled";
  category: string;
  tags: string[];
  recurrence: string;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProductivityReminder {
  id: string;
  title: string;
  message: string;
  remind_at_utc: string;
  timezone_name: string;
  recurrence: string;
  recurrence_rule: string;
  status: string;
  snoozed_until_utc: string | null;
  trigger_count: number;
}

export interface ProductivityNote {
  id: string;
  title: string;
  content: string;
  category: string;
  tags: string[];
  pinned: boolean;
  archived: boolean;
  linked_memory_id: number | null;
  created_at: string;
  updated_at: string;
}

export interface ProductivityCalendarEvent {
  id: string;
  title: string;
  description: string;
  category: string;
  start_at_utc: string;
  end_at_utc: string;
  location: string;
  recurrence: string;
  status: string;
  external_source: string;
  is_recurring_occurrence?: boolean;
}

export interface ProductivityFocusSession {
  id: string;
  subject: string;
  task_id: string | null;
  mode: "pomodoro" | "study" | "break" | "custom";
  planned_minutes: number;
  elapsed_seconds: number;
  remaining_seconds: number;
  progress_percent: number;
  status: "running" | "paused" | "completed" | "cancelled";
  notes: string;
  started_at_utc: string;
  ended_at_utc: string | null;
}

export interface ProductivityNotificationRecord {
  id: string;
  source_type: string;
  source_id: string;
  title: string;
  body: string;
  status: string;
  delivered_at_utc: string;
}

export interface ProductivityEmailDraft {
  id: string;
  recipient: string;
  subject: string;
  body: string;
  status: string;
  updated_at: string;
}

export interface ProductivityOverviewResponse {
  summary: {
    today_tasks_count: number;
    pending_tasks_count: number;
    completed_tasks_count: number;
    overdue_tasks_count: number;
    upcoming_reminders_count: number;
    today_events_count: number;
    notes_count: number;
    unread_notifications_count: number;
  };
  tasks: ProductivityTask[];
  today_tasks: ProductivityTask[];
  overdue_tasks: ProductivityTask[];
  reminders: ProductivityReminder[];
  notes: ProductivityNote[];
  calendar_today: ProductivityCalendarEvent[];
  calendar_week: ProductivityCalendarEvent[];
  calendar_sync: {
    external_calendar_connected: boolean;
    provider: string;
    message: string;
  };
  focus: {
    active_session: ProductivityFocusSession | null;
    history: ProductivityFocusSession[];
    stats: {
      days: number;
      today_focus_minutes: number;
      period_focus_minutes: number;
      period_focus_hours: number;
      completed_sessions: number;
    };
  };
  notifications: ProductivityNotificationRecord[];
  notification_preferences: {
    enabled: boolean;
    voice_announcements_enabled: boolean;
    desktop_toasts_enabled: boolean;
    deadline_lead_minutes: number;
    auto_morning_briefing: boolean;
  };
  productivity_preferences: Record<string, unknown>;
  email: {
    integration: {
      connected: boolean;
      provider: string;
      can_read_inbox: boolean;
      can_send_directly: boolean;
      message: string;
    };
    drafts: ProductivityEmailDraft[];
  };
}

declare global {
  interface Window {
    jarvisDesktop?: JarvisDesktopBridge;
  }
}
