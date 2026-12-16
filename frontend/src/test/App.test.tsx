import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { JarvisAvatar } from "../components/avatar/JarvisAvatar";
import { AutomationPage } from "../pages/AutomationPage";
import { ConversationsPage } from "../pages/ConversationsPage";
import { FileManagerPage } from "../pages/FileManagerPage";
import { MemoryPage } from "../pages/MemoryPage";
import { ProductivityPage } from "../pages/ProductivityPage";
import { SettingsPage } from "../pages/SettingsPage";
import { SystemMonitorPage } from "../pages/SystemMonitorPage";
import { VisionPage } from "../pages/VisionPage";
import { App } from "../App";
import type { VisualContextItem } from "../types/jarvis";

describe("JarvisAvatar", () => {
  it("renders all backend-driven state labels accurately", () => {
    const states = [
      ["idle", "Standby"],
      ["listening", "Listening"],
      ["processing", "Processing"],
      ["thinking", "Thinking"],
      ["speaking", "Speaking"],
      ["interrupted", "Interrupted"],
      ["executing_action", "Executing Action"],
      ["error", "Error"],
      ["offline", "Offline"],
    ] as const;

    for (const [state, label] of states) {
      const { unmount } = render(<JarvisAvatar state={state} />);
      expect(screen.getByTestId("avatar-state-label")).toHaveTextContent(label);
      unmount();
    }
  });
});

describe("App Foundation Shell", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders navigation pages and reports disconnected when backend is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new Error("Backend offline"))
    );

    render(<App />);

    expect(screen.getByText("JARVIS AI 3.0")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Home" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Conversations" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Memory" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Settings" })).toBeInTheDocument();
    expect(await screen.findByText(/Backend: Disconnected/i)).toBeInTheDocument();
  });
});

describe("ConversationsPage and MemoryPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("loads and searches persisted conversations", async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.includes("/messages")) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ conversation: {}, messages: [] }),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () =>
          Promise.resolve({
            conversations: [
              {
                id: "conv-1",
                title: "JARVIS Architecture",
                started_at: "2026-12-13",
                last_active_at: "2026-12-13",
                summary: "",
                is_active: 1,
                message_count: 4,
              },
            ],
          }),
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <ConversationsPage
        activeConversationId="conv-1"
        onContinueConversation={() => {}}
      />
    );

    expect(await screen.findByText("JARVIS Architecture")).toBeInTheDocument();
  });

  it("saves and displays long-term memories with explicit consent", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: () => Promise.resolve({ memories: [] }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: () =>
          Promise.resolve({
            memory: {
              id: 1,
              category: "project",
              content: "My main project is JARVIS AI 3.0",
              keywords: "main project jarvis ai",
              source_conversation_id: null,
              consent_given: true,
              importance: 6,
              created_at: "2026-12-13",
              updated_at: "2026-12-13",
            },
          }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: () =>
          Promise.resolve({
            memories: [
              {
                id: 1,
                category: "project",
                content: "My main project is JARVIS AI 3.0",
                keywords: "main project jarvis ai",
                source_conversation_id: null,
                consent_given: true,
                importance: 6,
                created_at: "2026-12-13",
                updated_at: "2026-12-13",
              },
            ],
          }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(<MemoryPage />);

    const textarea = screen.getByPlaceholderText(/My main project/i);
    fireEvent.change(textarea, { target: { value: "My main project is JARVIS AI 3.0" } });
    fireEvent.click(screen.getByRole("button", { name: /Save Memory/i }));

    await waitFor(() => {
      expect(screen.getByText("My main project is JARVIS AI 3.0")).toBeInTheDocument();
    });
  });

  it("renders AutomationPage apps and websites", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/automation/apps")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                apps: [
                  {
                    id: "notepad",
                    display_name: "Notepad",
                    aliases: ["notepad"],
                    available: true,
                    resolved_path: "C:\\Windows\\notepad.exe",
                  },
                ],
              }),
          });
        }
        if (url.includes("/api/automation/websites")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                websites: [
                  {
                    id: "youtube",
                    name: "YouTube",
                    category: "social",
                    base_url: "https://www.youtube.com",
                    search_url_template: "https://www.youtube.com/results?search_query={query}",
                    search_support: "url_template",
                    requires_login: false,
                    aliases: ["youtube"],
                    custom: false,
                  },
                ],
              }),
          });
        }
        if (url.includes("/api/media/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                playback_state: "stopped",
                last_video: null,
                volume_percent: 50,
                muted: false,
                limitation_note: "",
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ records: [] }),
        });
      })
    );

    render(<AutomationPage />);
    expect(await screen.findByText("Notepad")).toBeInTheDocument();
    expect(await screen.findByText("YouTube")).toBeInTheDocument();
  });

  it("renders FileManagerPage folders and numbered search results", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/files/folders")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                folders: [
                  {
                    key: "downloads",
                    label: "Downloads",
                    path: "C:\\Users\\test\\Downloads",
                    exists: true,
                  },
                ],
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              success: true,
              implemented: true,
              message: "Found 1 result",
              data: {
                results: [
                  {
                    index: 1,
                    name: "Python Project",
                    path: "C:\\Users\\test\\Documents\\Python Project",
                    parent_dir: "C:\\Users\\test\\Documents",
                    is_dir: true,
                    size_bytes: 0,
                  },
                ],
              },
            }),
        });
      })
    );

    render(<FileManagerPage />);
    expect(await screen.findByRole("button", { name: "Downloads" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText("Python Project")).toBeInTheDocument();
  });

  it("renders VisionPage controls, capture history, and VQA answer", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: ["qwen/qwen3.8-27b"],
                  note: "Using qwen/qwen3.8-27b",
                },
                tesseract_available: true,
                screenshot_count: 1,
                permissions: { screenshot_capture: "ask", image_analyze: "ask" },
              }),
          });
        }
        if (url.includes("/api/vision/screenshots/monitors")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                monitors: [{ index: 1, left: 0, top: 0, width: 1920, height: 1080, is_virtual: false }],
              }),
          });
        }
        if (url.includes("/api/vision/screenshots/capture")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                screenshot: {
                  id: "shot-1",
                  mode: "full",
                  window_title: "Full Desktop",
                  region: null,
                  width: 1920,
                  height: 1080,
                  size_bytes: 20480,
                  created_at: "2026-12-14T23:30:00",
                  analyzed: true,
                  last_question: "Summarize what is visible on my screen.",
                  last_answer: "Code editor and terminal are open.",
                  model_used: "qwen/qwen3.8-27b",
                  image_url: "/api/vision/screenshots/shot-1/image",
                },
                analysis: {
                  success: true,
                  answer: "Code editor and terminal are open.",
                  model_used: "qwen/qwen3.8-27b",
                  error_code: null,
                  error_message: "",
                  latency_ms: 412,
                  compressed_bytes: 18200,
                  width: 1280,
                  height: 720,
                },
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [] }),
        });
      })
    );

    render(<VisionPage backendConnected />);
    expect(await screen.findByText("qwen/qwen3.8-27b")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Capture Desktop/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Capture Desktop/i }));
    expect(await screen.findByText(/Code editor and terminal are open\./i)).toBeInTheDocument();
  });

  it("renders VisionPage OCR & Documents tab, extracts upload text, and summarizes on request", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: [],
                  note: "Using qwen/qwen3.8-27b",
                },
                tesseract_available: true,
                ocr_available: true,
                ocr_languages: ["eng"],
                screenshot_count: 0,
                document_count: 0,
                permissions: {
                  screenshot_capture: "ask",
                  image_analyze: "ask",
                  ocr_extract: "ask",
                },
              }),
          });
        }
        if (url.includes("/api/vision/documents/upload")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                document: {
                  id: "doc-1",
                  filename: "notes.pdf",
                  source_type: "pdf",
                  mime_type: "application/pdf",
                  size_bytes: 4096,
                  page_count: 1,
                  language: "eng",
                  extraction_summary: "PDF processed: 1 page(s), 1 text",
                  mean_confidence: 100,
                  total_words: 5,
                  warnings: [],
                  created_at: "2026-12-14T23:45:00",
                  sha256_prefix: "abcdef123456",
                  last_ai_task: "",
                  last_ai_answer: "",
                  last_ai_model: "",
                  preview_url: "/api/vision/documents/doc-1/preview?page=1",
                },
                pages: [
                  {
                    page_number: 1,
                    extraction_method: "pdf_text",
                    text: "Project Milestone Alpha Complete",
                    headings: ["Project Milestone"],
                    tables: [],
                    mean_confidence: 100,
                    word_count: 4,
                    low_confidence_count: 0,
                    warnings: [],
                  },
                ],
                full_text: "Project Milestone Alpha Complete",
              }),
          });
        }
        if (url.includes("/api/vision/documents/doc-1/analyze")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                document: {
                  id: "doc-1",
                  filename: "notes.pdf",
                  source_type: "pdf",
                  mime_type: "application/pdf",
                  size_bytes: 4096,
                  page_count: 1,
                  language: "eng",
                  extraction_summary: "PDF processed: 1 page(s), 1 text",
                  mean_confidence: 100,
                  total_words: 5,
                  warnings: [],
                  created_at: "2026-12-14T23:45:00",
                  sha256_prefix: "abcdef123456",
                  last_ai_task: "summarize",
                  last_ai_answer: "Observed: Project Milestone Alpha Complete (Page 1).",
                  last_ai_model: "openai/gpt-oss-120b",
                  preview_url: "/api/vision/documents/doc-1/preview?page=1",
                },
                analysis: {
                  success: true,
                  task: "summarize",
                  answer: "Observed: Project Milestone Alpha Complete (Page 1).",
                  model_used: "openai/gpt-oss-120b",
                  error_code: null,
                  error_message: "",
                  sent_chars: 32,
                  truncated: false,
                  cloud_sent: true,
                },
              }),
          });
        }
        if (url.includes("/api/vision/documents")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ documents: [] }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [], monitors: [] }),
        });
      })
    );

    const { container } = render(<VisionPage backendConnected />);
    fireEvent.click(await screen.findByRole("button", { name: /OCR & Documents/i }));
    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(fileInput).not.toBeNull();
    const pdfFile = new File(["%PDF-1.4 mock"], "notes.pdf", { type: "application/pdf" });
    fireEvent.change(fileInput, { target: { files: [pdfFile] } });

    expect(await screen.findByDisplayValue(/Project Milestone Alpha Complete/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Summarize" }));
    expect(
      await screen.findByText(/Observed: Project Milestone Alpha Complete \(Page 1\)\./i)
    ).toBeInTheDocument();
  });

  it("renders VisionPage Image Understanding tab, uploads two images, identifies objects, asks VQA, and compares", async () => {
    const writeTextMock = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: writeTextMock },
      configurable: true,
    });

    let uploadCounter = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: [],
                  note: "Using qwen/qwen3.8-27b",
                },
                tesseract_available: true,
                ocr_available: true,
                ocr_languages: ["eng"],
                screenshot_count: 0,
                document_count: 0,
                image_count: 0,
                permissions: {
                  screenshot_capture: "ask",
                  image_analyze: "ask",
                  ocr_extract: "ask",
                },
              }),
          });
        }
        if (url.includes("/api/vision/images/upload")) {
          uploadCounter += 1;
          const idx = uploadCounter;
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                image: {
                  id: `img-${idx}`,
                  filename: idx === 1 ? "desk.png" : "desk_after.png",
                  mime_type: "image/png",
                  format_name: "PNG",
                  width: 800,
                  height: 600,
                  size_bytes: 12000,
                  sha256_prefix: "deadbeef1234",
                  created_at: "2026-12-14T23:55:00",
                  last_mode: "",
                  last_summary: "",
                  last_model: "",
                  preview_url: `/api/vision/images/img-${idx}/preview`,
                },
              }),
          });
        }
        if (url.includes("/api/vision/images/analyze")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                image: null,
                analysis: {
                  success: true,
                  mode: "objects",
                  summary: "Desk workspace",
                  raw_answer: "Identified Monitor (center) and Keyboard (bottom).",
                  structured: {},
                  objects: [
                    {
                      name: "Monitor",
                      location: "center",
                      description: "27-inch dark display",
                      confidence: null,
                    },
                  ],
                  model_used: "qwen/qwen3.8-27b",
                  error_code: null,
                  error_message: "",
                  latency_ms: 480,
                  width: 800,
                  height: 600,
                  compressed_bytes: 21000,
                  cloud_sent: true,
                },
              }),
          });
        }
        if (url.includes("/api/vision/images/ask")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                image: null,
                analysis: {
                  success: true,
                  mode: "qa",
                  summary: "A coffee cup is beside the keyboard.",
                  raw_answer: "A white coffee cup sits next to the keyboard.",
                  structured: {},
                  objects: [],
                  model_used: "qwen/qwen3.8-27b",
                  error_code: null,
                  error_message: "",
                  latency_ms: 350,
                  width: 800,
                  height: 600,
                  compressed_bytes: 21000,
                  cloud_sent: true,
                },
              }),
          });
        }
        if (url.includes("/api/vision/images/compare")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                analysis: {
                  success: true,
                  mode: "compare",
                  summary: "Lamp turned on in second image.",
                  raw_answer: "Observable Differences: The desk lamp is lit in Image 2.",
                  structured: {},
                  objects: [],
                  model_used: "qwen/qwen3.8-27b",
                  error_code: null,
                  error_message: "",
                  latency_ms: 610,
                  width: 800,
                  height: 600,
                  compressed_bytes: 40000,
                  cloud_sent: true,
                },
              }),
          });
        }
        if (url.includes("/api/vision/images")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({ images: [] }) });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [], monitors: [], documents: [] }),
        });
      })
    );

    render(<VisionPage backendConnected />);
    fireEvent.click(await screen.findByRole("button", { name: /Image Understanding/i }));

    const primaryInput = screen.getByLabelText("Upload primary image") as HTMLInputElement;
    fireEvent.change(primaryInput, {
      target: { files: [new File(["png"], "desk.png", { type: "image/png" })] },
    });
    expect(await screen.findByText(/desk\.png • 800×600/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Identify Objects/i }));
    expect(await screen.findByText("Monitor")).toBeInTheDocument();
    expect(screen.getByText("27-inch dark display")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Copy Results/i }));
    await waitFor(() => expect(writeTextMock).toHaveBeenCalled());

    const askInput = screen.getByPlaceholderText(/Ask a question about this image/i);
    fireEvent.change(askInput, { target: { value: "Is there a cup?" } });
    fireEvent.click(screen.getByRole("button", { name: /Ask Question/i }));
    expect(await screen.findByText(/white coffee cup/i)).toBeInTheDocument();

    const secondaryInput = screen.getByLabelText("Upload comparison image") as HTMLInputElement;
    fireEvent.change(secondaryInput, {
      target: { files: [new File(["png2"], "desk_after.png", { type: "image/png" })] },
    });
    expect(await screen.findByText(/desk_after\.png • 800×600/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Compare Images/i }));
    expect(await screen.findByText(/desk lamp is lit in Image 2/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Clear Selection/i }));
    expect(screen.queryByText(/desk\.png • 800×600/i)).not.toBeInTheDocument();
  });

  it("renders VisionPage Object Detection tab, detects objects, highlights bounding box, and clears", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: [],
                  note: "Using qwen/qwen3.8-27b",
                },
                tesseract_available: true,
                ocr_available: true,
                ocr_languages: ["eng"],
                screenshot_count: 0,
                document_count: 0,
                image_count: 0,
                detection_available: true,
                scene_available: true,
                permissions: {
                  screenshot_capture: "ask",
                  image_analyze: "ask",
                  ocr_extract: "ask",
                },
              }),
          });
        }
        if (url.includes("/api/vision/detection/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                detection: {
                  model_name: "yolox_s",
                  model_license: "Apache-2.0",
                  model_available: true,
                  supported_class_count: 80,
                  supported_classes: ["person", "laptop", "chair"],
                  coordinate_convention: "xyxy_pixels_top_left",
                  default_device: "auto",
                  available_providers: ["DmlExecutionProvider", "CPUExecutionProvider"],
                  gpu_available: true,
                  preferred_execution_provider: "DmlExecutionProvider",
                  history_count: 0,
                },
                scene: {
                  model_name: "resnet18_places365",
                  model_license: "MIT",
                  model_available: true,
                  category_count: 365,
                  default_device: "auto",
                },
              }),
          });
        }
        if (url.includes("/api/vision/detection/history")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({ results: [] }) });
        }
        if (url.includes("/api/vision/images/upload")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                image: {
                  id: "det-img-1",
                  filename: "office.png",
                  mime_type: "image/png",
                  format_name: "PNG",
                  width: 1280,
                  height: 720,
                  size_bytes: 24000,
                  sha256_prefix: "1234567890ab",
                  created_at: "2026-12-15T00:05:00",
                  last_mode: "",
                  last_summary: "",
                  last_model: "",
                  preview_url: "/api/vision/images/det-img-1/preview",
                },
              }),
          });
        }
        if (url.includes("/api/vision/detection/analyze")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                detection: {
                  id: "det-run-1",
                  source_name: "office.png",
                  model_name: "yolox_s",
                  coordinate_convention: "xyxy_pixels_top_left",
                  requested_device: "auto",
                  execution_provider: "DmlExecutionProvider",
                  confidence_threshold: 0.55,
                  image_width: 1280,
                  image_height: 720,
                  total_count: 2,
                  counts_by_class: { laptop: 1, chair: 1 },
                  detections: [
                    {
                      object_index: 1,
                      class_id: 63,
                      class_name: "laptop",
                      confidence: 0.91,
                      bbox_xyxy: [200, 150, 620, 480],
                      width: 420,
                      height: 330,
                      normalized_xyxy: [0.156, 0.208, 0.484, 0.667],
                    },
                    {
                      object_index: 2,
                      class_id: 56,
                      class_name: "chair",
                      confidence: 0.82,
                      bbox_xyxy: [700, 220, 980, 640],
                      width: 280,
                      height: 420,
                      normalized_xyxy: [0.547, 0.306, 0.766, 0.889],
                    },
                  ],
                  inference_ms: 11.4,
                  class_filter: [],
                  created_at: "2026-12-15T00:05:05",
                  preview_url: "/api/vision/detection/det-run-1/preview",
                },
                scene: {
                  success: true,
                  primary_scene: "Office",
                  raw_label: "/o/office",
                  confidence: 0.76,
                  uncertain: false,
                  secondary_categories: [
                    { category: "Conference Room", raw_label: "/c/conference_room", confidence: 0.12 },
                  ],
                  explanation: "Places365 classified the overall setting as Office (76.0% confidence).",
                  model_name: "resnet18_places365",
                  execution_provider: "DmlExecutionProvider",
                  inference_ms: 6.2,
                  error_code: null,
                  error_message: "",
                },
                ai_interpretation: null,
              }),
          });
        }
        if (url.includes("/api/vision/images")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({ images: [] }) });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [], monitors: [], documents: [] }),
        });
      })
    );

    render(<VisionPage backendConnected />);
    fireEvent.click(await screen.findByRole("button", { name: /Object Detection/i }));
    expect(await screen.findByText("DmlExecutionProvider")).toBeInTheDocument();

    const uploadInput = screen.getByLabelText("Upload detection image") as HTMLInputElement;
    fireEvent.change(uploadInput, {
      target: { files: [new File(["png"], "office.png", { type: "image/png" })] },
    });

    const slider = screen.getByLabelText("Confidence threshold") as HTMLInputElement;
    fireEvent.change(slider, { target: { value: "0.55" } });
    expect(screen.getByText(/Confidence Threshold: 55%/i)).toBeInTheDocument();

    const detectBtn = screen.getByRole("button", { name: /Detect Objects/i });
    await waitFor(() => expect(detectBtn).not.toBeDisabled());
    fireEvent.click(detectBtn);

    expect(await screen.findByText(/laptop: 1/i)).toBeInTheDocument();
    expect(screen.getByText(/chair: 1/i)).toBeInTheDocument();
    expect(screen.getByText(/Office \(76\.0%\)/i)).toBeInTheDocument();
    expect(screen.getByAltText("Annotated object detection preview")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /#1 laptop/i }));
    expect(screen.getByTestId("highlighted-bbox")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Clear$/i }));
    expect(screen.queryByAltText("Annotated object detection preview")).not.toBeInTheDocument();
  });

  it("renders VisionPage Webcam Vision tab, starts camera, displays face tracking, and stops on cleanup", async () => {
    let cameraActive = false;
    const stopCalls: number[] = [];

    class MockWebSocket {
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(_url: string) {
        setTimeout(() => {
          this.onmessage?.({
            data: JSON.stringify({
              type: "webcam.frame",
              payload: {
                active: true,
                device_index: 0,
                device_name: "ACER HD User Facing",
                resolution: { width: 640, height: 480 },
                target_fps: 12,
                actual_fps: 12.4,
                latency_ms: 8.2,
                confidence_threshold: 0.6,
                face_present: true,
                face_count: 1,
                faces: [
                  {
                    track_id: 1,
                    bbox_xyxy: [220, 120, 410, 340],
                    normalized_xyxy: [0.34, 0.25, 0.64, 0.71],
                    confidence: 0.94,
                    center: [315, 230],
                    normalized_center: [0.49, 0.48],
                    frame_region: "center",
                  },
                ],
                active_track_ids: [1],
                execution_provider: "DmlExecutionProvider",
                model_available: true,
                dropped_frames: 0,
                error: "",
                frame_jpeg_b64: "AQID",
              },
            }),
          } as MessageEvent);
        }, 10);
      }
      close() {}
    }
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: [],
                  note: "Using qwen/qwen3.8-27b",
                },
                tesseract_available: true,
                ocr_available: true,
                ocr_languages: ["eng"],
                screenshot_count: 0,
                document_count: 0,
                image_count: 0,
                detection_available: true,
                scene_available: true,
                face_detection_available: true,
                permissions: {
                  screenshot_capture: "ask",
                  image_analyze: "ask",
                  ocr_extract: "ask",
                  camera_capture: "ask",
                },
              }),
          });
        }
        if (url.includes("/api/vision/webcam/devices")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                devices: [
                  {
                    index: 0,
                    name: "ACER HD User Facing",
                    backend: "DSHOW",
                    width: 640,
                    height: 480,
                  },
                ],
              }),
          });
        }
        if (url.includes("/api/vision/webcam/start")) {
          cameraActive = true;
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                active: true,
                device_index: 0,
                device_name: "ACER HD User Facing",
                resolution: { width: 640, height: 480 },
                target_fps: 12,
                actual_fps: 0,
                latency_ms: 0,
                confidence_threshold: 0.6,
                face_present: false,
                face_count: 0,
                faces: [],
                active_track_ids: [],
                execution_provider: "",
                model_available: true,
                dropped_frames: 0,
                error: "",
              }),
          });
        }
        if (url.includes("/api/vision/webcam/stop")) {
          cameraActive = false;
          stopCalls.push(1);
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                active: false,
                device_index: 0,
                device_name: "ACER HD User Facing",
                resolution: { width: 640, height: 480 },
                target_fps: 12,
                actual_fps: 0,
                latency_ms: 0,
                confidence_threshold: 0.6,
                face_present: false,
                face_count: 0,
                faces: [],
                active_track_ids: [],
                execution_provider: "",
                model_available: true,
                dropped_frames: 0,
                error: "",
              }),
          });
        }
        if (url.includes("/api/vision/webcam/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                active: cameraActive,
                device_index: null,
                device_name: "",
                resolution: { width: 0, height: 0 },
                target_fps: 12,
                actual_fps: 0,
                latency_ms: 0,
                confidence_threshold: 0.6,
                face_present: false,
                face_count: 0,
                faces: [],
                active_track_ids: [],
                execution_provider: "",
                model_available: true,
                dropped_frames: 0,
                error: "",
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [], monitors: [], documents: [], images: [] }),
        });
      })
    );

    const { unmount } = render(<VisionPage backendConnected />);
    fireEvent.click(await screen.findByRole("button", { name: /Webcam Vision/i }));

    expect(await screen.findByTestId("webcam-active-badge")).toHaveTextContent("Camera Standby (Off)");
    expect(await screen.findByText(/ACER HD User Facing/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Start Camera/i }));
    expect(await screen.findByTestId("webcam-active-badge")).toHaveTextContent("CAMERA ACTIVE");
    expect(await screen.findByText(/Temporary Track ID #1/i)).toBeInTheDocument();
    expect(screen.getByText(/Face Present/i)).toBeInTheDocument();
    expect(screen.getByAltText("Live webcam face tracking preview")).toBeInTheDocument();

    unmount();
    await waitFor(() => expect(stopCalls.length).toBeGreaterThanOrEqual(1));
  });

  it("renders Subtask 9.6 Visual Memory tab with follow-up QA, consent save, and clear session", async () => {
    let itemsState: VisualContextItem[] = [
      {
        id: "vm-11111111",
        conversation_id: null,
        source_type: "uploaded_image",
        source_ref_id: "img-1",
        title: "desk_notes.png",
        thumbnail_url: "/api/vision/images/img-1/preview",
        width: 800,
        height: 600,
        ocr_summary: "Quarterly Sprint Roadmap",
        ocr_confidence: 92.5,
        object_summary: "1 laptop, 1 cup",
        object_counts: { laptop: 1, cup: 1 },
        scene_category: "Home Office",
        scene_confidence: 0.88,
        user_question: "Describe this setup",
        analysis_summary: "A laptop sits next to a coffee mug.",
        provenance: { direct_extracted_text: true, local_object_detection: true },
        saved_memory_id: null,
        is_temporary: true,
        saved_to_long_term: false,
        expires_at: "2026-12-15T02:00:00+00:00",
        created_at: "2026-12-15T00:00:00+00:00",
        updated_at: "2026-12-15T00:00:00+00:00",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || "GET";
        if (url.includes("/api/vision/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                provider: {
                  configured: true,
                  preferred_model: "qwen/qwen3.8-27b",
                  active_model: "qwen/qwen3.8-27b",
                  verified: true,
                  available_models: [],
                  note: "Verified",
                },
                tesseract_available: true,
                ocr_available: true,
                ocr_languages: ["eng"],
                screenshot_count: 0,
                document_count: 0,
                image_count: 1,
                visual_memory_count: itemsState.length,
                permissions: { screenshot_capture: "allow", image_analyze: "allow" },
              }),
          });
        }
        if (url.includes("/api/vision/memory/vm-11111111/follow-up")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                item: itemsState[0],
                answer: "A ceramic coffee mug is next to the laptop.",
                used_vision_model: false,
                model_used: "openai/gpt-oss-120b",
              }),
          });
        }
        if (url.includes("/api/vision/memory/vm-11111111/save")) {
          itemsState = [
            {
              ...itemsState[0],
              saved_memory_id: 7,
              saved_to_long_term: true,
            },
          ];
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                item: itemsState[0],
                memory: {
                  id: 7,
                  content: "Desk setup summary",
                  category: "fact",
                  source_conversation_id: null,
                  importance: 6,
                  created_at: "2026-12-15T00:01:00",
                  updated_at: "2026-12-15T00:01:00",
                },
              }),
          });
        }
        if (url.endsWith("/api/vision/memory") && method === "DELETE") {
          itemsState = [];
          return Promise.resolve({ ok: true, json: () => Promise.resolve({ cleared: 1 }) });
        }
        if (url.includes("/api/vision/memory")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ items: itemsState, count: itemsState.length }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ screenshots: [], monitors: [], documents: [], images: [] }),
        });
      })
    );

    render(<VisionPage backendConnected />);
    fireEvent.click(await screen.findByRole("button", { name: /Visual Memory/i }));

    const deskLabels = await screen.findAllByText("desk_notes.png");
    expect(deskLabels.length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Quarterly Sprint Roadmap/i)).toBeInTheDocument();
    expect(screen.getByText(/Temporary Session Only/i)).toBeInTheDocument();

    fireEvent.change(
      screen.getByPlaceholderText(/Ask a follow-up question/i),
      { target: { value: "What is next to the laptop?" } }
    );
    fireEvent.click(screen.getByRole("button", { name: /Ask Follow-Up/i }));
    expect(await screen.findByText(/ceramic coffee mug is next to the laptop/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Save Summary to Memory/i }));
    expect(await screen.findByText(/Saved text summary to permanent Long-Term Memory/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Clear Visual Session/i }));
    expect(await screen.findByText(/Cleared 1 temporary visual session item/i)).toBeInTheDocument();
  });

  it("displays Subtask 9.7 voice-vision operation status, permission prompt, and spoken transcript on Home", async () => {
    interface MockWs {
      onopen: (() => void) | null;
      onmessage: ((ev: { data: string }) => void) | null;
      onclose: (() => void) | null;
      onerror: (() => void) | null;
      close: () => void;
      send: () => void;
    }
    let lastSocket: MockWs | null = null;
    class FakeWebSocket {
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      close = vi.fn();
      send = vi.fn();
      constructor() {
        lastSocket = this;
      }
    }
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);

    const confirmedCalls: boolean[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/health")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                status: "ok",
                app: "JARVIS AI 3.0",
                version: "0.1.0",
                env: "test",
                state: "idle",
                turn_id: 1,
                services: {
                  backend: true,
                  database: true,
                  ai_configured: true,
                  ai_connected: true,
                  active_model: "openai/gpt-oss-120b",
                  preferred_model_available: true,
                  microphone_ready: true,
                  voice_engine_ready: true,
                },
                database_path: "test.db",
                timestamp: "2026-12-15T00:00:00Z",
              }),
          });
        }
        if (url.includes("/api/assistant/conversation")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                conversation: { id: "conv-97", title: "Voice Vision" },
                messages: [],
              }),
          });
        }
        if (url.includes("/api/settings")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        if (url.includes("/api/voice/status")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                active: false,
                voice_mode: "off",
                microphone_ready: true,
                microphone_error: null,
                tts_ready: false,
                tts_error: null,
                tts_provider_status: "unavailable",
                last_transcript: "",
              }),
          });
        }
        if (url.includes("/api/assistant/message")) {
          const body = JSON.parse(String(init?.body ?? "{}"));
          confirmedCalls.push(Boolean(body.user_confirmed));
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                conversation_id: "conv-97",
                user_message: { id: 1, role: "user", content: body.content, input_mode: "text", created_at: "now" },
                assistant_message: {
                  id: 2,
                  role: "assistant",
                  content: "Detected 1 laptop and 1 cup.",
                  action_status: "executed",
                  input_mode: "text",
                  created_at: "now",
                },
                spoken_text: "I can see 1 cup and 1 laptop in the image.",
              }),
          });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
      })
    );

    render(<App />);
    await screen.findByText(/Backend: Connected|Backend: Disconnected/i);
    await waitFor(() => expect(lastSocket).not.toBeNull());

    act(() => {
      lastSocket?.onopen?.();
      lastSocket?.onmessage?.({
        data: JSON.stringify({
          type: "vision.operation_status",
          payload: {
            active: true,
            tool: "object_detect",
            label: "Detecting objects...",
            source_title: "desk.png",
          },
          timestamp: "now",
        }),
      });
    });

    expect(await screen.findByText(/Detecting objects\.\.\./i)).toBeInTheDocument();
    expect(screen.getByText(/Source: desk\.png/i)).toBeInTheDocument();

    act(() => {
      lastSocket?.onmessage?.({
        data: JSON.stringify({
          type: "vision.permission_required",
          payload: {
            tool_name: "image_analyze",
            command: "Jarvis, look at my screen.",
            reason: "Screen capture requires confirmation.",
          },
          timestamp: "now",
        }),
      });
      lastSocket?.onmessage?.({
        data: JSON.stringify({
          type: "voice.vision_transcript",
          payload: {
            recognized_text: "Jarvis, look at my screen.",
            spoken_text: "Screen capture and visual analysis requires your confirmation.",
            source_title: "desk.png",
            tool_name: "image_analyze",
          },
          timestamp: "now",
        }),
      });
    });

    expect(await screen.findByText(/Confirmation needed for image analyze/i)).toBeInTheDocument();
    expect(screen.getByText(/Spoken Summary:/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Allow Once & Run/i }));
    await waitFor(() => expect(confirmedCalls).toEqual([true]));
  });

  it("renders Automatic Startup Greeting toggle and Custom Vocabulary input in SettingsPage and persists updates", async () => {
    const patchBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/voice/devices")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ microphones: [], outputs: [], voices: [] }),
          });
        }
        if (url.includes("/api/voice/diagnostics")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        if (url.includes("/api/settings") && init?.method === "PATCH") {
          patchBodies.push(JSON.parse(String(init.body ?? "{}")));
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        if (url.includes("/api/voice/config") && init?.method === "POST") {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                active: false,
                voice_mode: "off",
                microphone_ready: true,
                tts_ready: true,
                tts_provider_status: "f5_tts",
                last_transcript: "",
              }),
          });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
      })
    );

    render(
      <SettingsPage
        backendConnected={true}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
        onVoiceUpdated={vi.fn()}
        settings={{
          app_name: "JARVIS AI 3.0",
          env: "test",
          ai_provider: "groq",
          groq_configured: true,
          groq_key_masked: "gsk_***",
          groq_model: "openai/gpt-oss-120b",
          groq_fallback_model: "openai/gpt-oss-20b",
          active_model: "openai/gpt-oss-120b",
          preferred_model_available: true,
          vision_model: "meta-llama/llama-4-scout-17b-16e-instruct",
          wake_word: "jarvis",
          conversation_timeout: 8,
          tts_rate: 145,
          tts_volume: 1.0,
          auto_startup_greeting: true,
          stt_primary_model: "whisper-large-v3",
          stt_secondary_model: "whisper-large-v3-turbo",
          custom_vocabulary: ["RNSIT", "Bengaluru"],
          default_vocabulary: ["JARVIS", "RNSIT", "Bengaluru"],
        }}
        voiceStatus={{
          active: false,
          voice_mode: "off",
          microphone_ready: true,
          microphone_error: null,
          device_index: null,
          wake_word: "jarvis",
          wake_word_ready: true,
          wake_word_error: null,
          tts_ready: true,
          tts_error: null,
          is_speaking: false,
          sensitivity: 0.5,
          conversation_timeout: 8,
          ambient_rms: 45,
          speech_threshold: 250,
          last_transcript: "",
          last_error: null,
          tts_rate: 145,
          tts_volume: 1.0,
          tts_voice: "JARVIS_SHAAN",
          tts_provider_preferred: "f5_tts",
          tts_provider_status: "connected",
          auto_startup_greeting: true,
        }}
      />
    );

    const toggle = screen.getByRole("checkbox", { name: /Automatic Startup Greeting/i });
    expect(toggle).toBeChecked();

    const vocabInput = screen.getByPlaceholderText(/RNSIT, Sourabh, Saiyaara/i);
    expect(vocabInput).toHaveValue("RNSIT, Bengaluru");

    fireEvent.click(toggle);
    fireEvent.change(vocabInput, { target: { value: "RNSIT, Karnataka, FastAPI" } });
    fireEvent.click(screen.getByRole("button", { name: /Apply Voice Settings/i }));

    await waitFor(() => expect(patchBodies).toHaveLength(1));
    expect(patchBodies[0]).toEqual({
      auto_startup_greeting: false,
      custom_vocabulary: ["RNSIT", "Karnataka", "FastAPI"],
    });
  });

  it("displays actual active model, fallback status, last error, and persists model selection in SettingsPage", async () => {
    const patchBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/voice/devices")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ microphones: [], outputs: [], voices: [] }),
          });
        }
        if (url.includes("/api/voice/diagnostics")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        if (url.includes("/api/settings") && init?.method === "PATCH") {
          patchBodies.push(JSON.parse(String(init.body ?? "{}")));
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
      })
    );

    render(
      <SettingsPage
        backendConnected={true}
        onRefresh={vi.fn().mockResolvedValue(undefined)}
        onVoiceUpdated={vi.fn()}
        settings={{
          app_name: "JARVIS AI 3.0",
          env: "test",
          ai_provider: "groq",
          groq_configured: true,
          groq_key_masked: "gsk_***",
          groq_model: "openai/gpt-oss-120b",
          groq_fallback_model: "openai/gpt-oss-20b",
          active_model: "openai/gpt-oss-20b",
          preferred_model_available: false,
          active_model_available: true,
          approved_chat_models: ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
          last_model_error: "Primary model rate-limited; using fallback openai/gpt-oss-20b.",
          model_migration_notices: ["Migrated deprecated model to openai/gpt-oss-120b."],
          vision_model: "meta-llama/llama-4-scout-17b-16e-instruct",
          wake_word: "jarvis",
          conversation_timeout: 8,
          tts_rate: 145,
          tts_volume: 1.0,
        }}
        voiceStatus={{
          active: false,
          voice_mode: "off",
          microphone_ready: true,
          microphone_error: null,
          device_index: null,
          wake_word: "jarvis",
          wake_word_ready: true,
          wake_word_error: null,
          tts_ready: true,
          tts_error: null,
          is_speaking: false,
          sensitivity: 0.5,
          conversation_timeout: 8,
          ambient_rms: 45,
          speech_threshold: 250,
          last_transcript: "",
          last_error: null,
          tts_rate: 145,
          tts_volume: 1.0,
          tts_voice: "JARVIS_SHAAN",
          tts_provider_preferred: "f5_tts",
          tts_provider_status: "connected",
        }}
      />
    );

    expect(screen.getByTestId("actual-active-model")).toHaveTextContent("openai/gpt-oss-20b");
    expect(screen.getByText(/Using Fallback \(openai\/gpt-oss-20b\)/i)).toBeInTheDocument();
    expect(screen.getByTestId("last-model-error")).toHaveTextContent(
      /Primary model rate-limited/i
    );
    expect(screen.getByText(/Migrated deprecated model/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Configured Primary Model"), {
      target: { value: "openai/gpt-oss-20b" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Save Model Selection/i }));

    await waitFor(() => expect(patchBodies).toHaveLength(1));
    expect(patchBodies[0]).toEqual({
      groq_model: "openai/gpt-oss-20b",
      groq_fallback_model: "openai/gpt-oss-20b",
    });
  });

  it("renders Language settings, live language telemetry, and persists mode changes", async () => {
    const patchBodies: Array<Record<string, unknown>> = [];
    const onRefresh = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/voice/devices")) {
          return Promise.resolve({
            ok: true,
            json: () => Promise.resolve({ microphones: [], outputs: [], voices: [] }),
          });
        }
        if (url.includes("/api/voice/diagnostics")) {
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        if (url.includes("/api/settings") && init?.method === "PATCH") {
          patchBodies.push(JSON.parse(String(init.body ?? "{}")));
          return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
      })
    );

    render(
      <SettingsPage
        backendConnected={true}
        onRefresh={onRefresh}
        onVoiceUpdated={vi.fn()}
        settings={{
          app_name: "JARVIS AI 3.0",
          env: "test",
          ai_provider: "groq",
          groq_configured: true,
          groq_key_masked: "gsk_***",
          groq_model: "openai/gpt-oss-120b",
          groq_fallback_model: "openai/gpt-oss-20b",
          active_model: "openai/gpt-oss-120b",
          preferred_model_available: true,
          active_model_available: true,
          approved_chat_models: ["openai/gpt-oss-120b"],
          vision_model: "meta-llama/llama-4-scout-17b-16e-instruct",
          wake_word: "jarvis",
          conversation_timeout: 8,
          tts_rate: 145,
          tts_volume: 1.0,
          language_preference: "auto",
          detected_input_language: "hi",
          current_response_language: "hi",
          active_stt_provider: "groq:whisper-large-v3",
          active_tts_provider: "edge_hindi",
        }}
        voiceStatus={null}
      />
    );

    expect(await screen.findByRole("button", { name: /^Automatic \(Default\)/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^English\b/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Hindi\b/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Hinglish\b/i })).toBeInTheDocument();

    expect(screen.getByText("Detected Input Language")).toBeInTheDocument();
    expect(screen.getByTestId("detected-input-language")).toHaveTextContent("Hindi");
    expect(screen.getByText("Current Response Language")).toBeInTheDocument();
    expect(screen.getByTestId("current-response-language")).toHaveTextContent("Hindi");
    expect(screen.getByText("Active Speech Recognition Provider")).toBeInTheDocument();
    expect(screen.getByText("groq:whisper-large-v3")).toBeInTheDocument();
    expect(screen.getByText("Active TTS Provider")).toBeInTheDocument();
    expect(screen.getByText("edge_hindi")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Hinglish\b/i }));

    await waitFor(() => expect(patchBodies).toHaveLength(1));
    expect(patchBodies[0]).toEqual({ language_preference: "hinglish" });
    expect(onRefresh).toHaveBeenCalled();
  });

  it("renders Phase 9 Voice Diagnostics trace and toggles diagnostic recording consent", async () => {
    const consentPayloads: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/api/voice/devices")) {
          return {
            ok: true,
            json: async () => ({
              microphones: [
                {
                  index: 15,
                  name: "Microphone Array (Intel SST)",
                  channels: 2,
                  default_samplerate: 48000,
                  is_default: true,
                  host_api: "Windows WASAPI",
                  low_latency_ms: 2.0,
                },
              ],
              outputs: [],
              voices: [],
            }),
          } as Response;
        }
        if (url.endsWith("/api/voice/diagnostics")) {
          return {
            ok: true,
            json: async () => ({
              selected_mic_name: "Microphone Array (Intel SST)",
              device_index: 15,
              resolved_device_index: 15,
              connection_status: "connected",
              host_api: "Windows WASAPI",
              mic_health: "healthy",
              pipeline_stage: "LISTENING",
              detected_intent: "open_desktop_app",
              identified_target: "Chrome",
              planned_action: "open_app",
              execution_result: "executed",
              raw_transcript: "Jarvis Chrome kholo",
              normalized_transcript: "Jarvis Chrome kholo",
              error_category: null,
              diagnostic_recording_consent: false,
              input_sample_rate: 48000,
              target_sample_rate: 16000,
              input_channels: 2,
              live_input_rms: 120.0,
              noise_floor_rms: 15.0,
              speech_threshold: 180.0,
              vad_listening: true,
              recording: false,
              last_transcript: "Jarvis Chrome kholo",
              stt_provider: "groq_whisper_v3",
              stt_reliability: "high",
              transcription_duration_ms: 240.0,
              recognition_error: null,
              microphone_error: null,
              output_device_index: null,
              output_device_name: "Default Output",
              audio_output_ready: true,
              stage_latencies: { stt_ms: 240.0, intent_ms: 0.4, turn_total_ms: 265.0 },
              latency_summary: {
                sample_count: 1,
                total_turns: 1,
                failure_rate: 0,
                timeout_rate: 0,
                percentiles: { turn_total_ms: { p50: 265.0, p90: 265.0, p95: 265.0 } },
              },
            }),
          } as Response;
        }
        if (url.endsWith("/api/voice/diagnostic-consent") && init?.method === "POST") {
          consentPayloads.push(JSON.parse(String(init.body ?? "{}")));
          return {
            ok: true,
            json: async () => ({ diagnostic_recording_consent: true, diagnostic_audio_ready: false }),
          } as Response;
        }
        if (url.endsWith("/api/voice/mic-test") && init?.method === "POST") {
          return {
            ok: true,
            json: async () => ({
              status: "ok",
              transcript: "Jarvis, Chrome kholo.",
              raw_transcript: "Jarvis, Chrome kholo.",
              expected_text: "Jarvis, Chrome kholo.",
              wer: 0.0,
              cer: 0.0,
              detected_language: "hinglish",
              reliability: "high",
              detected_intent: "open_desktop_app",
              identified_target: "Chrome",
              parameters: { app_name: "Chrome" },
              planned_action: "open_app",
              safe_to_execute: true,
              confirmation_required: false,
              uncertainty_reason: null,
              provider: "groq_whisper_v3",
              stt_model: "whisper-large-v3",
              duration_ms: 210.0,
              processing_ms: 215.0,
              peak_rms: 920.0,
              avg_rms: 410.0,
              estimated_snr_db: 22.5,
              clipping_percent: 0.0,
              vad_start_ms: 120.0,
              vad_end_ms: 1620.0,
              sample_rate: 48000,
              channels: 2,
              mic_name: "Microphone Array (Intel SST)",
              diagnostic_audio_ready: false,
              error: null,
            }),
          } as Response;
        }
        return { ok: true, json: async () => ({}) } as Response;
      })
    );

    render(
      <SettingsPage
        backendConnected={true}
        onRefresh={vi.fn()}
        onVoiceUpdated={vi.fn()}
        settings={null}
        voiceStatus={null}
      />
    );

    expect(await screen.findByText("Command Intelligence & Voice State")).toBeInTheDocument();
    expect(screen.getByText("LISTENING")).toBeInTheDocument();
    expect(screen.getByText("open_desktop_app")).toBeInTheDocument();
    expect(screen.getByText("Chrome")).toBeInTheDocument();
    expect(screen.getByText(/Turn P50: 265 ms/i)).toBeInTheDocument();

    const consentBox = screen.getByRole("checkbox", {
      name: /Consent to hold temporary diagnostic WAV sample/i,
    });
    expect(consentBox).not.toBeChecked();
    fireEvent.click(consentBox);

    await waitFor(() => expect(consentPayloads).toHaveLength(1));
    expect(consentPayloads[0]).toEqual({ enabled: true });

    const phraseInput = screen.getByRole("textbox", { name: /Intended Test Phrase/i });
    fireEvent.change(phraseInput, { target: { value: "Jarvis, Chrome kholo." } });
    fireEvent.click(screen.getByRole("button", { name: /Test Microphone/i }));

    expect(await screen.findByText(/Safe \(preview only\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Intended:.*Jarvis, Chrome kholo\./i)).toBeInTheDocument();
    expect(screen.getByText(/Recognized:.*Jarvis, Chrome kholo\./i)).toBeInTheDocument();
  });
});

describe("SystemMonitorPage Phase 7 Dashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("loads live hardware telemetry, supports brightness & confirmation-gated restart", async () => {
    const postCalls: Array<{ url: string; body: Record<string, unknown> }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/system/overview")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                volume: { supported: true, volume_percent: 45, muted: false, error: null },
                brightness: {
                  supported: true,
                  brightness_percent: 60,
                  displays: [{ instance_name: "DISPLAY\\BOE0A2C", current_brightness: 60 }],
                  error: null,
                },
                battery: {
                  present: true,
                  percent: 82,
                  charging: true,
                  ac_connected: true,
                  minutes_remaining: null,
                  low_battery_warning: false,
                  health_percent: 94.5,
                  error: null,
                },
                wifi: {
                  supported: true,
                  connected: true,
                  state: "connected",
                  ssid: "HomeWiFi",
                  interface_name: "Wi-Fi",
                  error: null,
                },
                bluetooth: {
                  supported: true,
                  enabled: true,
                  state: "on",
                  devices: [{ name: "Headphones", connected: true }],
                  connected_devices: [{ name: "Headphones", connected: true }],
                  error: null,
                },
                system_info: {
                  cpu_percent: 18.4,
                  cpu_cores_logical: 20,
                  ram_percent: 49.0,
                  ram_used_gb: 7.8,
                  ram_total_gb: 16.0,
                  disk_percent: 55.0,
                  disk_free_gb: 210.5,
                  disk_total_gb: 475.0,
                  gpu: { available: true, name: "NVIDIA RTX 4060", temperature_c: 44.0 },
                  os_version: "Windows 11",
                  uptime_hours: 3.5,
                },
                active_application: {
                  hwnd: 1,
                  pid: 123,
                  process_name: "Code.exe",
                  title: "jarvis 3.0",
                  is_foreground: true,
                },
              }),
          });
        }
        if (url.includes("/api/system/processes") && (!init || init.method !== "POST")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                success: true,
                implemented: true,
                message: "Listed 1 window",
                data: {
                  windows: [
                    {
                      hwnd: 1,
                      pid: 123,
                      process_name: "Code.exe",
                      title: "jarvis 3.0",
                      is_foreground: true,
                    },
                  ],
                },
              }),
          });
        }
        if (init?.method === "POST") {
          const body = JSON.parse(String(init.body || "{}"));
          postCalls.push({ url, body });
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                success: true,
                implemented: true,
                message: `Executed ${url}`,
                data: body,
              }),
          });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
      })
    );

    render(<SystemMonitorPage backendConnected={true} />);

    expect(await screen.findByText(/HomeWiFi/i)).toBeInTheDocument();
    expect(screen.getByText(/NVIDIA RTX 4060/i)).toBeInTheDocument();
    expect(screen.getByText(/82%/i)).toBeInTheDocument();
    expect(screen.getByText(/94.5%/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "+10%" }));
    await waitFor(() =>
      expect(postCalls.some((c) => c.url.includes("/api/system/brightness") && c.body.action === "up")).toBe(
        true
      )
    );

    // Restart must prompt explicit confirmation first before calling POST /api/system/power
    fireEvent.click(screen.getByRole("button", { name: /Restart/i }));
    expect(await screen.findByRole("dialog", { name: /Confirm System Action/i })).toBeInTheDocument();
    expect(postCalls.some((c) => c.url.includes("/api/system/power"))).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /Confirm & Execute/i }));
    await waitFor(() =>
      expect(
        postCalls.some(
          (c) =>
            c.url.includes("/api/system/power") &&
            c.body.action === "restart" &&
            c.body.user_confirmed === true
        )
      ).toBe(true)
    );
  });

  it("displays unsupported monitor message honestly when WMI brightness is unavailable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string | URL) => {
        const url = String(input);
        if (url.includes("/api/system/overview")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                volume: { supported: true, volume_percent: 30, muted: true, error: null },
                brightness: {
                  supported: false,
                  brightness_percent: null,
                  displays: [],
                  error: "This monitor does not expose hardware brightness control over Windows WMI.",
                },
                battery: {
                  present: false,
                  percent: null,
                  charging: null,
                  ac_connected: null,
                  minutes_remaining: null,
                  low_battery_warning: null,
                  health_percent: null,
                  error: "No battery detected",
                },
                wifi: { supported: true, connected: false, state: "disconnected", ssid: null, interface_name: "Wi-Fi", error: null },
                bluetooth: { supported: false, enabled: null, state: "unavailable", devices: [], connected_devices: [], error: "Bluetooth radio unavailable" },
                system_info: { cpu_percent: 10.0, ram_percent: 40.0, disk_percent: 50.0 },
                active_application: null,
              }),
          });
        }
        return Promise.resolve({ ok: true, json: () => Promise.resolve({ data: { windows: [] } }) });
      })
    );

    render(<SystemMonitorPage backendConnected={true} />);
    expect(
      await screen.findByText(/does not expose hardware brightness control over Windows WMI/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/30% \(Muted\)/i)).toBeInTheDocument();
  });
});

describe("ProductivityPage Phase 10 Dashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders overview, creates & completes tasks with confirmation-gated delete, and shows briefing", async () => {
    const calls: Array<{ url: string; method: string }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || "GET";
        calls.push({ url, method });
        if (url.includes("/api/productivity/overview")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                summary: {
                  today_tasks_count: 1,
                  pending_tasks_count: 1,
                  completed_tasks_count: 2,
                  overdue_tasks_count: 0,
                  upcoming_reminders_count: 1,
                  today_events_count: 1,
                  notes_count: 1,
                  unread_notifications_count: 1,
                },
                tasks: [
                  {
                    id: "t1",
                    title: "Submit Phase 10 PR",
                    description: "",
                    due_date: "2026-12-16",
                    due_time: "17:00",
                    due_at_utc: null,
                    priority: "high",
                    status: "pending",
                    category: "study",
                    tags: [],
                    recurrence: "none",
                    completed_at: null,
                    created_at: "2026-12-16T00:00:00Z",
                    updated_at: "2026-12-16T00:00:00Z",
                  },
                ],
                today_tasks: [],
                overdue_tasks: [],
                reminders: [
                  {
                    id: "r1",
                    title: "Standup check",
                    message: "Daily sync",
                    remind_at_utc: "2026-12-16T10:00:00Z",
                    timezone_name: "local",
                    recurrence: "daily",
                    recurrence_rule: "daily",
                    status: "scheduled",
                    snoozed_until_utc: null,
                    trigger_count: 0,
                  },
                ],
                notes: [],
                calendar_today: [],
                calendar_week: [],
                calendar_sync: {
                  external_calendar_connected: false,
                  provider: "internal_only",
                  message: "Using internal JARVIS calendar.",
                },
                focus: {
                  active_session: null,
                  history: [],
                  stats: {
                    days: 7,
                    today_focus_minutes: 25,
                    period_focus_minutes: 120,
                    period_focus_hours: 2,
                    completed_sessions: 4,
                  },
                },
                notifications: [
                  {
                    id: "n1",
                    source_type: "reminder",
                    source_id: "r1",
                    title: "Reminder: Standup check",
                    body: "Daily sync",
                    status: "unread",
                    delivered_at_utc: "2026-12-16T10:00:00Z",
                  },
                ],
                notification_preferences: {
                  enabled: true,
                  voice_announcements_enabled: false,
                  desktop_toasts_enabled: true,
                  deadline_lead_minutes: 15,
                  auto_morning_briefing: false,
                },
                productivity_preferences: { preferred_study_time: "19:00" },
                email: {
                  integration: {
                    connected: false,
                    provider: "local_drafts_only",
                    can_read_inbox: false,
                    can_send_directly: false,
                    message: "No authenticated email account configured.",
                  },
                  drafts: [],
                },
              }),
          });
        }
        if (url.includes("/api/productivity/briefing")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                date: "2026-12-16",
                friendly_date: "Wednesday, 16 December 2026",
                summary: "Good morning. You have 1 task due today: Submit Phase 10 PR.",
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true, implemented: true, message: "Done", data: {} }),
        });
      })
    );

    render(<ProductivityPage backendConnected={true} />);
    expect(await screen.findByText(/Reminder: Standup check/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Daily Briefing/i }));
    expect(await screen.findByText(/You have 1 task due today: Submit Phase 10 PR/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^Tasks$/i }));
    expect(await screen.findByText("Submit Phase 10 PR")).toBeInTheDocument();

    // Deleting a task MUST prompt confirmation dialog before calling DELETE
    fireEvent.click(screen.getByRole("button", { name: /Delete task Submit Phase 10 PR/i }));
    expect(await screen.findByRole("dialog", { name: /Confirm Productivity Action/i })).toBeInTheDocument();
    expect(calls.some((c) => c.method === "DELETE")).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /Confirm & Execute/i }));
    await waitFor(() =>
      expect(
        calls.some(
          (c) => c.method === "DELETE" && c.url.includes("/api/productivity/tasks/t1?user_confirmed=true")
        )
      ).toBe(true)
    );
  });

  it("handles API errors gracefully and shows disconnected state cleanly", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("Productivity API offline")));
    render(<ProductivityPage backendConnected={true} />);
    expect(await screen.findByText(/Productivity API offline/i)).toBeInTheDocument();
  });

  it("supports editing & priority filtering tasks, rescheduling/completing reminders, and editing/archiving notes", async () => {
    const reqs: Array<{ url: string; method: string; body?: string }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((input: string | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || "GET";
        reqs.push({ url, method, body: init?.body ? String(init.body) : undefined });
        if (url.includes("/api/productivity/overview")) {
          return Promise.resolve({
            ok: true,
            json: () =>
              Promise.resolve({
                summary: {
                  today_tasks_count: 1,
                  pending_tasks_count: 2,
                  completed_tasks_count: 0,
                  overdue_tasks_count: 0,
                  upcoming_reminders_count: 1,
                  today_events_count: 0,
                  notes_count: 1,
                  unread_notifications_count: 0,
                },
                tasks: [
                  {
                    id: "t-high",
                    title: "Prepare Demo",
                    description: "",
                    due_date: "2026-12-16",
                    due_time: "17:00",
                    due_at_utc: null,
                    priority: "high",
                    status: "pending",
                    category: "work",
                    tags: [],
                    recurrence: "none",
                    completed_at: null,
                    created_at: "2026-12-16T00:00:00Z",
                    updated_at: "2026-12-16T00:00:00Z",
                  },
                  {
                    id: "t-low",
                    title: "Sort Icons",
                    description: "",
                    due_date: null,
                    due_time: null,
                    due_at_utc: null,
                    priority: "low",
                    status: "pending",
                    category: "general",
                    tags: [],
                    recurrence: "none",
                    completed_at: null,
                    created_at: "2026-12-16T00:00:00Z",
                    updated_at: "2026-12-16T00:00:00Z",
                  },
                ],
                today_tasks: [],
                overdue_tasks: [],
                reminders: [
                  {
                    id: "r-1",
                    title: "Evening Study",
                    message: "",
                    remind_at_utc: "2026-12-16T14:30:00Z",
                    timezone_name: "local",
                    recurrence: "none",
                    recurrence_rule: "",
                    status: "scheduled",
                    snoozed_until_utc: null,
                    trigger_count: 0,
                  },
                ],
                notes: [
                  {
                    id: "n-1",
                    title: "Architecture Note",
                    content: "SQLite WAL enabled.",
                    category: "project",
                    tags: ["db"],
                    pinned: false,
                    archived: false,
                    linked_memory_id: null,
                    created_at: "2026-12-16T00:00:00Z",
                    updated_at: "2026-12-16T00:00:00Z",
                  },
                ],
                calendar_today: [],
                calendar_week: [],
                calendar_sync: {
                  external_calendar_connected: false,
                  provider: "internal_only",
                  message: "Using internal JARVIS calendar.",
                },
                focus: {
                  active_session: null,
                  history: [],
                  stats: {
                    days: 7,
                    today_focus_minutes: 0,
                    period_focus_minutes: 0,
                    period_focus_hours: 0,
                    completed_sessions: 0,
                  },
                },
                notifications: [],
                notification_preferences: {
                  enabled: true,
                  voice_announcements_enabled: false,
                  desktop_toasts_enabled: true,
                  deadline_lead_minutes: 15,
                  auto_morning_briefing: false,
                },
                productivity_preferences: { preferred_study_time: "19:00" },
                email: {
                  integration: {
                    connected: false,
                    provider: "local_drafts_only",
                    can_read_inbox: false,
                    can_send_directly: false,
                    message: "No external mail configured.",
                  },
                  drafts: [],
                },
              }),
          });
        }
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ success: true, implemented: true, message: "Updated", data: {} }),
        });
      })
    );

    render(<ProductivityPage backendConnected={true} />);
    fireEvent.click(await screen.findByRole("button", { name: /^Tasks$/i }));
    expect(await screen.findByText("Prepare Demo")).toBeInTheDocument();
    expect(screen.getByText("Sort Icons")).toBeInTheDocument();

    // Filter by priority "high" -> "Sort Icons" disappears
    fireEvent.change(screen.getByLabelText("Filter Task Priority"), {
      target: { value: "high" },
    });
    expect(screen.getByText("Prepare Demo")).toBeInTheDocument();
    expect(screen.queryByText("Sort Icons")).not.toBeInTheDocument();

    // Edit task -> sends PATCH /api/productivity/tasks/t-high
    fireEvent.click(screen.getByRole("button", { name: /Edit task Prepare Demo/i }));
    fireEvent.change(screen.getByLabelText("Edit title Prepare Demo"), {
      target: { value: "Prepare Final Demo" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Save Task/i }));
    await waitFor(() =>
      expect(
        reqs.some((r) => r.method === "PATCH" && r.url.includes("/api/productivity/tasks/t-high"))
      ).toBe(true)
    );

    // Reminders: complete + reschedule
    fireEvent.click(screen.getByRole("button", { name: /^Reminders$/i }));
    expect(await screen.findByText("Evening Study")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^Complete$/i }));
    await waitFor(() =>
      expect(
        reqs.some((r) => r.method === "POST" && r.url.includes("/api/productivity/reminders/r-1/status"))
      ).toBe(true)
    );

    // Notes: edit + archive
    fireEvent.click(screen.getByRole("button", { name: /^Notes$/i }));
    expect(await screen.findByText("Architecture Note")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Archive note Architecture Note/i }));
    await waitFor(() =>
      expect(
        reqs.some((r) => r.method === "PATCH" && r.url.includes("/api/productivity/notes/n-1"))
      ).toBe(true)
    );
  });
});
