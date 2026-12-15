"""Integration tests for restart persistence, memory CRUD, AI retrieval, and WebSocket."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from ai_engine.groq_client import GroqClient
from automation.media_control import YouTubeVideo
from main import create_app


class _EchoFakeGroq:
    def __init__(self) -> None:
        self.seen_messages: list[list[dict[str, str]]] = []
        self.models = SimpleNamespace(list=self._list_models)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

    async def _list_models(self):
        return SimpleNamespace(data=[SimpleNamespace(id="openai/gpt-oss-120b")])

    async def _create_completion(self, **kwargs):
        msgs = kwargs["messages"]
        self.seen_messages.append(msgs)
        system_prompt = msgs[0]["content"]
        last_user = msgs[-1]["content"]
        if "Relevant user-approved long-term memories" in system_prompt:
            reply = f"Using memory context -> {last_user}"
        elif len(msgs) > 3:
            reply = f"Follow-up context preserved ({len(msgs)} msgs): {last_user}"
        else:
            reply = f"AI reply to: {last_user}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def test_health_and_settings_never_expose_api_key(test_app) -> None:
    with TestClient(test_app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["services"]["database"] is True
        assert health["services"]["ai_connected"] is False

        settings_resp = client.get("/api/settings")
        assert settings_resp.status_code == 200
        settings = settings_resp.json()
        assert "groq_api_key" not in settings
        assert settings["groq_model"] == "openai/gpt-oss-120b"


def test_websocket_connection_and_ping_pong(test_app) -> None:
    with TestClient(test_app) as client:
        with client.websocket_connect("/ws") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "connection.ready"
            assert ready["payload"]["state"] == "idle"

            ws.send_json({"type": "ping", "payload": {"seq": 1}})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert pong["payload"]["echo"] == {"seq": 1}


def test_assistant_pipeline_handles_chat_context_and_tools(test_settings) -> None:
    fake_sdk = _EchoFakeGroq()
    app = create_app(test_settings)

    with TestClient(app) as client:
        app.state.container.groq_client = GroqClient(
            api_key="gsk_test_mock",
            preferred_model="openai/gpt-oss-120b",
            client_factory=lambda **_: fake_sdk,
        )
        app.state.container.conversation_engine._groq = app.state.container.groq_client

        verify_resp = client.post("/api/assistant/verify-ai")
        assert verify_resp.status_code == 200
        assert verify_resp.json()["connected"] is True

        turn1 = client.post(
            "/api/assistant/message",
            json={"content": "What is artificial intelligence?"},
        ).json()
        assert turn1["intent"]["intent"] == "chat"
        assert turn1["model_used"] == "openai/gpt-oss-120b"

        turn2 = client.post(
            "/api/assistant/message",
            json={
                "content": "Give me an example.",
                "conversation_id": turn1["conversation_id"],
            },
        ).json()
        assert "Follow-up context preserved" in turn2["assistant_message"]["content"]

        tool_turn = client.post(
            "/api/assistant/message",
            json={"content": "What time is it?"},
        ).json()
        assert tool_turn["intent"]["intent"] == "time"
        assert "current local time" in tool_turn["assistant_message"]["content"].lower()


def test_phase3_persistence_restart_and_memory_lifecycle(test_settings) -> None:
    fake_sdk = _EchoFakeGroq()

    # Run 1: Create multiple conversations, send messages, save long-term memory
    app1 = create_app(test_settings)
    with TestClient(app1) as client1:
        c1 = client1.post("/api/conversations", json={"title": "Session One"}).json()[
            "conversation"
        ]
        client1.post(
            "/api/assistant/message",
            json={
                "content": "Remember that my main project is JARVIS AI 3.0.",
                "conversation_id": c1["id"],
            },
        )
        c2 = client1.post("/api/conversations", json={"title": "Session Two"}).json()[
            "conversation"
        ]
        client1.post(
            "/api/assistant/message",
            json={"content": "Second session message", "conversation_id": c2["id"]},
        )

    # Run 2: Simulated full application restart on the exact same SQLite database
    app2 = create_app(test_settings)
    with TestClient(app2) as client2:
        app2.state.container.groq_client = GroqClient(
            api_key="gsk_test_mock",
            preferred_model="openai/gpt-oss-120b",
            client_factory=lambda **_: fake_sdk,
        )
        app2.state.container.conversation_engine._groq = app2.state.container.groq_client

        convs = client2.get("/api/conversations").json()["conversations"]
        assert len(convs) == 2

        # Retrieve Session One after restart
        s1_msgs = client2.get(f"/api/conversations/{c1['id']}/messages").json()["messages"]
        assert len(s1_msgs) == 2
        assert "JARVIS AI 3.0" in s1_msgs[0]["content"]

        # Direct memory retrieval tool
        recall = client2.post(
            "/api/assistant/message",
            json={"content": "What is my main project?", "conversation_id": c1["id"]},
        ).json()
        assert recall["intent"]["intent"] == "memory_retrieve"
        assert "JARVIS AI 3.0" in recall["assistant_message"]["content"]

        # Chat turn using context-aware MemoryRetriever injection
        chat_with_mem = client2.post(
            "/api/assistant/message",
            json={
                "content": "Summarize how I should test my main project.",
                "conversation_id": c2["id"],
            },
        ).json()
        assert "Using memory context" in chat_with_mem["assistant_message"]["content"]

        # Update and delete memory via REST API
        mems = client2.get("/api/memory?q=JARVIS").json()["memories"]
        assert len(mems) == 1
        mem_id = mems[0]["id"]

        upd = client2.patch(
            f"/api/memory/{mem_id}",
            json={"content": "My main project is JARVIS AI 3.0 Enterprise."},
        )
        assert upd.status_code == 200
        assert "Enterprise" in upd.json()["memory"]["content"]

        del_resp = client2.delete(f"/api/memory/{mem_id}")
        assert del_resp.status_code == 200
        assert client2.get("/api/memory?q=Enterprise").json()["memories"] == []


def test_voice_routes_status_config_and_interrupt(test_app) -> None:
    with TestClient(test_app) as client:
        status_resp = client.get("/api/voice/status")
        assert status_resp.status_code == 200
        status = status_resp.json()
        assert status["voice_mode"] == "off"
        assert status["wake_word"] == "jarvis"

        devices_resp = client.get("/api/voice/devices")
        assert devices_resp.status_code == 200
        assert "microphones" in devices_resp.json()
        assert "outputs" in devices_resp.json()
        assert "voices" in devices_resp.json()

        startup_resp = client.get("/api/voice/startup-status")
        assert startup_resp.status_code == 200
        assert "milestones" in startup_resp.json()
        assert "backend_ready" in startup_resp.json()["milestones"]

        diag_resp = client.get("/api/voice/diagnostics")
        assert diag_resp.status_code == 200
        assert "noise_floor_rms" in diag_resp.json()
        assert "stt_provider" in diag_resp.json()
        assert "output_device_name" in diag_resp.json()

        test_app.state.container.voice_manager.run_mic_test = lambda duration_seconds=4.5: {
            "status": "ok",
            "transcript": "hello jarvis",
            "provider": "groq_whisper_turbo",
            "duration_ms": 120.5,
            "peak_rms": 2400.0,
            "avg_rms": 510.2,
            "sample_rate": 44100,
            "channels": 4,
            "mic_name": "Microphone Array",
            "error": None,
        }
        mic_test_resp = client.post("/api/voice/mic-test", json={"duration_seconds": 2.0})
        assert mic_test_resp.status_code == 200
        assert mic_test_resp.json()["transcript"] == "hello jarvis"
        assert mic_test_resp.json()["provider"] == "groq_whisper_turbo"

        assert client.get("/api/voice/diagnostic-audio").status_code == 404
        test_app.state.container.voice_manager._last_diag_wav = b"RIFFtestwav"
        wav_resp = client.get("/api/voice/diagnostic-audio")
        assert wav_resp.status_code == 200
        assert wav_resp.content == b"RIFFtestwav"
        del_wav = client.delete("/api/voice/diagnostic-audio")
        assert del_wav.status_code == 200
        assert del_wav.json()["diagnostic_audio_ready"] is False

        cfg_resp = client.patch(
            "/api/voice/config",
            json={"sensitivity": 0.7, "conversation_timeout": 10.0, "tts_rate": 200},
        )
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["sensitivity"] == 0.7
        assert cfg_resp.json()["conversation_timeout"] == 10.0
        assert cfg_resp.json()["tts_rate"] == 200

        stop_resp = client.post("/api/voice/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["active"] is False

        # Startup greeting endpoint must execute without error and stay idempotent per session
        g1 = client.post("/api/voice/startup-greeting", json={})
        assert g1.status_code == 200
        assert "already_triggered" in g1.json()
        g2 = client.post("/api/voice/startup-greeting", json={})
        assert g2.status_code == 200
        if g1.json()["started"]:
            assert g2.json()["already_triggered"] is True


def test_phase5_automation_and_file_routes_with_safe_mocks(test_app, tmp_path, monkeypatch) -> None:
    opened_urls: list[str] = []
    launched_cmds: list[list[str]] = []
    opened_files: list[str] = []

    docs = tmp_path / "Documents"
    docs.mkdir()
    sample = docs / "Python Project.py"
    sample.write_text("print('jarvis')", encoding="utf-8")

    with TestClient(test_app) as client:
        container = test_app.state.container
        container.browser_automation._opener = lambda url: opened_urls.append(url) or True
        container.app_launcher._spawner = lambda cmd: (
            launched_cmds.append(cmd) or SimpleNamespace(pid=9999)
        )
        container.file_manager._search_roots = [docs]
        container.file_manager._known_folders = {"documents": docs}
        container.file_manager._opener = lambda p: opened_files.append(p) or True

        # 1. "Open YouTube" via assistant message pipeline
        yt_turn = client.post("/api/assistant/message", json={"content": "Open YouTube"}).json()
        assert yt_turn["intent"]["intent"] == "open_platform"
        assert yt_turn["assistant_message"]["action_status"] == "executed"
        assert opened_urls == ["https://www.youtube.com"]

        # 2. "Open Notepad." via assistant message pipeline
        np_turn = client.post("/api/assistant/message", json={"content": "Open Notepad."}).json()
        assert np_turn["intent"]["intent"] == "open_desktop_app"
        assert np_turn["assistant_message"]["action_status"] == "executed"
        assert len(launched_cmds) == 1

        # 3. "Google Python FastAPI" via assistant message pipeline
        gs_turn = client.post(
            "/api/assistant/message", json={"content": "Search Google for Python FastAPI"}
        ).json()
        assert gs_turn["intent"]["intent"] == "search_web"
        assert "google.com/search?q=Python+FastAPI" in opened_urls[-1]

        # 4. File search + numbered selection follow-up ("Open number 1")
        fs_turn = client.post(
            "/api/assistant/message", json={"content": "Find my Python Project"}
        ).json()
        assert fs_turn["intent"]["intent"] == "file_search"
        assert "1. Python Project.py" in fs_turn["assistant_message"]["content"]

        sel_turn = client.post("/api/assistant/message", json={"content": "Open number 1"}).json()
        assert sel_turn["intent"]["intent"] == "file_select"
        assert sel_turn["assistant_message"]["action_status"] == "executed"
        assert opened_files == [str(sample)]

        # 5. Unconfirmed file delete must be rejected (403)
        del_denied = client.post(
            "/api/files/delete", json={"path": str(sample), "confirmed": False}
        )
        assert del_denied.status_code == 403
        assert sample.exists()

        # 6. Audit logs record executions and denials
        audit_resp = client.get("/api/automation/audit").json()
        assert len(audit_resp["records"]) >= 5


def test_phase6_universal_platforms_and_youtube_media_routes(test_app) -> None:
    opened_urls: list[str] = []
    keys_sent: list[int] = []

    with TestClient(test_app) as client:
        container = test_app.state.container
        container.browser_automation._opener = lambda url: opened_urls.append(url) or True
        container.media_controller._key_sender = lambda vk: keys_sent.append(vk)
        container.media_controller._yt_extractor = lambda q, limit: [
            YouTubeVideo(
                index=1,
                title=f"{q} Track",
                url="https://www.youtube.com/watch?v=abc123",
                channel="Music",
                duration_seconds=195,
            )
        ][:limit]

        assert (
            client.post("/api/assistant/message", json={"content": "Open ChatGPT"}).json()[
                "assistant_message"
            ]["action_status"]
            == "executed"
        )
        assert opened_urls[-1] == "https://chatgpt.com"

        gh = client.post(
            "/api/assistant/message",
            json={"content": "Search GitHub for MERN stack projects"},
        ).json()
        assert gh["intent"]["intent"] == "search_platform"
        assert "github.com/search?q=MERN+stack+projects" in opened_urls[-1]

        play = client.post("/api/assistant/message", json={"content": "Play Saiyaara"}).json()
        assert play["intent"]["intent"] == "youtube_play"
        assert play["assistant_message"]["action_status"] == "executed"
        assert opened_urls[-1] == "https://www.youtube.com/watch?v=abc123"

        pause = client.post("/api/assistant/message", json={"content": "Pause music"}).json()
        assert pause["intent"]["intent"] == "media_control"
        assert len(keys_sent) == 1

        added = client.post(
            "/api/automation/platforms",
            json={
                "name": "DevDocs",
                "base_url": "https://devdocs.io",
                "search_url_template": "https://devdocs.io/#q={query}",
            },
        )
        assert added.status_code == 200
        assert added.json()["platform"]["id"] == "devdocs"

        # Ambiguous song request must ask for song title instead of empty-query error
        ambig = client.post(
            "/api/assistant/message",
            json={"content": "Please, I have a song."},
        )
        assert ambig.status_code == 200
        ambig_body = ambig.json()
        assert ambig_body["assistant_message"]["action_status"] == "clarification_needed"
        assert "which song" in ambig_body["assistant_message"]["content"].lower()

        # Contextual follow-ups: Play Saiyaara -> Do you hear anything? (sees Verified Media State)
        # -> Play another one -> Search for that artist
        captured_prompts: list[str] = []

        async def _fake_chat(messages, **_kwargs):
            captured_prompts.append(messages[0]["content"])
            return (
                "YouTube playback was opened in your browser, "
                "and I cannot hear your computer's speaker output.",
                "mock",
            )

        container.groq_client.chat_completion = _fake_chat  # type: ignore[method-assign]

        hear = client.post(
            "/api/assistant/message",
            json={
                "content": "Do you hear anything?",
                "conversation_id": play["conversation_id"],
            },
        )
        assert hear.status_code == 200
        assert any("Verified Media Session State" in p for p in captured_prompts)
        assert any("Saiyaara Track" in p for p in captured_prompts)

        search_artist = client.post(
            "/api/assistant/message",
            json={
                "content": "Search for that artist.",
                "conversation_id": play["conversation_id"],
            },
        )
        assert search_artist.status_code == 200
        assert search_artist.json()["assistant_message"]["action_status"] == "executed"
        assert "youtube.com/results" in opened_urls[-1]

        # Invalid action recovery must never expose raw Pydantic tracebacks
        container.media_controller._last_video = None
        async def _bad_play_intent(_text: str):
            from ai_engine.intent import IntentResult, IntentType

            return IntentResult(
                intent=IntentType.YOUTUBE_PLAY,
                confidence=0.9,
                parameters={"query": ""},
                source="rule",
            )

        orig_rec = container.intent_recognizer.recognize
        container.intent_recognizer.recognize = _bad_play_intent  # type: ignore[method-assign]
        try:
            rec_resp = client.post("/api/assistant/message", json={"content": "Broken test"})
            assert rec_resp.status_code == 200
            assert rec_resp.json()["assistant_message"]["action_status"] == "plan_rejected"
            assert "validation error" not in rec_resp.json()["assistant_message"]["content"].lower()
        finally:
            container.intent_recognizer.recognize = orig_rec  # type: ignore[method-assign]


def test_vision_subtask91_api_capture_permission_and_vqa_flow(test_settings) -> None:
    from PIL import Image

    from vision.screenshot import MonitorBounds

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container
        container.screenshot_service._monitors_fn = lambda: [  # noqa: SLF001
            MonitorBounds(index=0, left=0, top=0, width=1280, height=720, is_virtual=True),
            MonitorBounds(index=1, left=0, top=0, width=1280, height=720, is_virtual=False),
        ]
        container.screenshot_service._grabber = (  # noqa: SLF001
            lambda _l, _t, w, h: Image.new("RGB", (w, h), color=(40, 120, 200))
        )
        fake_sdk = SimpleNamespace(
            models=SimpleNamespace(
                list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen/qwen3.8-27b")])
            ),
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="Dashboard is visible on screen.")
                            )
                        ]
                    )
                )
            ),
        )
        from vision.vision_provider import VisionProvider

        container.vision_provider = VisionProvider(
            api_key="gsk_test_vision",
            preferred_model="qwen/qwen3.8-27b",
            client_factory=lambda **_: fake_sdk,
        )

        st = client.get("/api/vision/status")
        assert st.status_code == 200
        assert st.json()["permissions"]["screenshot_capture"] == "ask"

        verify = client.post("/api/vision/verify-provider")
        assert verify.status_code == 200
        assert verify.json()["verified"] is True
        assert verify.json()["active_model"] == "qwen/qwen3.8-27b"

        # Unconfirmed capture via API must return 403
        denied = client.post(
            "/api/vision/screenshots/capture",
            json={"mode": "full", "user_confirmed": False},
        )
        assert denied.status_code == 403

        # Explicit confirmed capture + VQA succeeds and serves PNG bytes safely
        ok_cap = client.post(
            "/api/vision/screenshots/capture",
            json={
                "mode": "region",
                "region": {"x": 10, "y": 20, "width": 320, "height": 200},
                "analyze": True,
                "question": "What is visible?",
                "user_confirmed": True,
            },
        )
        assert ok_cap.status_code == 200
        payload = ok_cap.json()
        sid = payload["screenshot"]["id"]
        assert payload["analysis"]["success"] is True
        assert "Dashboard is visible" in payload["analysis"]["answer"]

        img_resp = client.get(f"/api/vision/screenshots/{sid}/image")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

        ask_resp = client.post(
            f"/api/vision/screenshots/{sid}/ask",
            json={"question": "Summarize again."},
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["analysis"]["success"] is True

        # Opt-in voice/chat permission then revert cleanly
        perm_on = client.post(
            "/api/vision/permissions",
            json={"screenshot_capture": "allow", "image_analyze": "allow"},
        )
        assert perm_on.status_code == 200
        assert perm_on.json()["permissions"]["screenshot_capture"] == "allow"

        del_resp = client.delete(f"/api/vision/screenshots/{sid}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True


def test_vision_subtask92_document_upload_ocr_and_qa_flow(test_settings) -> None:
    import pymupdf as fitz

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container

        status_resp = client.get("/api/vision/status")
        assert status_resp.status_code == 200
        st_json = status_resp.json()
        assert "ocr_available" in st_json
        assert st_json["permissions"]["ocr_extract"] == "ask"

        # Verify spoofed .exe bytes disguised as .pdf are rejected cleanly
        bad_resp = client.post(
            "/api/vision/documents/upload",
            files={"file": ("payload.pdf", b"MZ\x90\x00not-pdf", "application/pdf")},
        )
        assert bad_resp.status_code == 400

        # Create a 2-page text PDF and verify extraction happens locally without touching Groq
        pdf = fitz.open()
        p1 = pdf.new_page()
        p1.insert_text((72, 72), "JARVIS Contract Summary\nRenewal Date: January 10", fontsize=14)
        p2 = pdf.new_page()
        p2.insert_text((72, 72), "Appendix Page Two", fontsize=14)
        pdf_bytes = pdf.tobytes()

        called_cloud: list[bool] = []

        async def _fake_doc_chat(messages, **_kwargs):
            called_cloud.append(True)
            return ("Observed: Renewal Date January 10 (Page 1).", "mock-doc-model")

        container.groq_client = SimpleNamespace(  # type: ignore[assignment]
            is_configured=True,
            chat_completion=_fake_doc_chat,
        )
        from vision.document_qa import DocumentAnalyzer

        container.document_analyzer = DocumentAnalyzer(container.groq_client)  # type: ignore[arg-type]

        up_resp = client.post(
            "/api/vision/documents/upload",
            files={"file": ("contract.pdf", pdf_bytes, "application/pdf")},
            data={"language": "eng", "preprocess": "true"},
        )
        assert up_resp.status_code == 200
        up_json = up_resp.json()
        doc_id = up_json["document"]["id"]
        assert up_json["document"]["page_count"] == 2
        assert "Renewal Date" in up_json["full_text"]
        assert called_cloud == []  # Cloud AI must never run automatically on upload

        prev_resp = client.get(f"/api/vision/documents/{doc_id}/preview?page=2")
        assert prev_resp.status_code == 200
        assert prev_resp.headers["content-type"] == "image/png"

        # Explicit AI Q&A triggers Groq once
        qa_resp = client.post(
            f"/api/vision/documents/{doc_id}/analyze",
            json={"task": "qa", "question": "When is the renewal date?"},
        )
        assert qa_resp.status_code == 200
        assert qa_resp.json()["analysis"]["success"] is True
        assert "January 10" in qa_resp.json()["analysis"]["answer"]
        assert called_cloud == [True]

        # Permission toggle for ocr_extract works
        perm_resp = client.post("/api/vision/permissions", json={"ocr_extract": "allow"})
        assert perm_resp.status_code == 200
        assert perm_resp.json()["permissions"]["ocr_extract"] == "allow"

        # Delete removes stored document cleanly
        del_resp = client.delete(f"/api/vision/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert client.get(f"/api/vision/documents/{doc_id}").status_code == 404


def test_vision_subtask93_image_upload_understanding_and_compare_flow(test_settings) -> None:
    import io

    from PIL import Image

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container
        called_cloud: list[int] = []

        def _fake_create(**kwargs):
            msgs = kwargs["messages"]
            called_cloud.append(len(msgs))
            user_content = msgs[-1]["content"]
            img_count = sum(
                1
                for part in user_content
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
            if img_count == 2:
                txt = "- Observable Differences: Red vs Green square."
            else:
                txt = "- Main Subject: Geometric test image."
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=txt))])

        fake_sdk = SimpleNamespace(
            models=SimpleNamespace(
                list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen/qwen3.8-27b")])
            ),
            chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)),
        )
        from vision.image_understanding import ImageUnderstandingService
        from vision.vision_provider import VisionProvider

        vp = VisionProvider(
            api_key="gsk_test_93",
            preferred_model="qwen/qwen3.8-27b",
            client_factory=lambda **_: fake_sdk,
        )
        container.vision_provider = vp
        container.image_understanding = ImageUnderstandingService(
            test_settings.captures_dir, vp
        )

        # Invalid spoofed image upload rejected
        bad_up = client.post(
            "/api/vision/images/upload",
            files={"file": ("malware.png", b"MZ\x90\x00notpng", "image/png")},
        )
        assert bad_up.status_code == 400

        buf1 = io.BytesIO()
        Image.new("RGB", (180, 120), (200, 30, 30)).save(buf1, format="PNG")
        up1 = client.post(
            "/api/vision/images/upload",
            files={"file": ("red.png", buf1.getvalue(), "image/png")},
        )
        assert up1.status_code == 200
        id1 = up1.json()["image"]["id"]

        buf2 = io.BytesIO()
        Image.new("RGB", (180, 120), (30, 180, 40)).save(buf2, format="WEBP")
        up2 = client.post(
            "/api/vision/images/upload",
            files={"file": ("green.webp", buf2.getvalue(), "image/webp")},
        )
        assert up2.status_code == 200
        id2 = up2.json()["image"]["id"]
        assert called_cloud == []  # Never automatically uploads on image load

        # Unconfirmed analysis blocked by policy (403)
        denied = client.post(
            "/api/vision/images/analyze",
            json={"image_id": id1, "mode": "describe", "user_confirmed": False},
        )
        assert denied.status_code == 403

        # Confirmed describe & ask & compare succeed cleanly
        ok_desc = client.post(
            "/api/vision/images/analyze",
            json={"image_id": id1, "mode": "describe", "user_confirmed": True},
        )
        assert ok_desc.status_code == 200
        assert ok_desc.json()["analysis"]["success"] is True

        ok_ask = client.post(
            "/api/vision/images/ask",
            json={"image_id": id1, "question": "What color is this?", "user_confirmed": True},
        )
        assert ok_ask.status_code == 200
        assert ok_ask.json()["analysis"]["success"] is True

        ok_cmp = client.post(
            "/api/vision/images/compare",
            json={
                "primary_image_id": id1,
                "secondary_image_id": id2,
                "question": "What changed?",
                "user_confirmed": True,
            },
        )
        assert ok_cmp.status_code == 200
        assert "Red vs Green" in ok_cmp.json()["analysis"]["raw_answer"]

        assert client.delete(f"/api/vision/images/{id1}").json()["deleted"] is True
        assert client.delete(f"/api/vision/images/{id2}").json()["deleted"] is True


def test_vision_subtask94_detection_scene_and_permissions_flow(test_settings) -> None:
    import io
    import math

    import numpy as np
    from PIL import Image

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container

        # Mock ONNX runners on container services for deterministic API testing
        out = np.zeros((1, 8400, 85), dtype=np.float32)
        out[0, 0, 0] = 15.0
        out[0, 0, 1] = 15.0
        out[0, 0, 2] = math.log(10.0)
        out[0, 0, 3] = math.log(20.0)
        out[0, 0, 4] = 0.88
        out[0, 0, 5] = 1.0  # COCO person

        container.object_detector._session_runner = (  # noqa: SLF001
            lambda _inp, dev: (out, f"MockExec({dev})")
        )
        scene_logits = np.zeros((1, 365), dtype=np.float32)
        scene_logits[0, 0] = 5.0
        container.scene_recognizer._runner = (  # noqa: SLF001
            lambda _inp, dev: (scene_logits, f"MockExec({dev})")
        )

        st_resp = client.get("/api/vision/detection/status")
        assert st_resp.status_code == 200
        assert "detection" in st_resp.json()
        assert "scene" in st_resp.json()

        buf = io.BytesIO()
        Image.new("RGB", (320, 240), (30, 80, 140)).save(buf, format="PNG")
        up = client.post(
            "/api/vision/images/upload",
            files={"file": ("scene.png", buf.getvalue(), "image/png")},
        )
        assert up.status_code == 200
        img_id = up.json()["image"]["id"]

        # Local-only detection & scene analysis works without requiring cloud permission
        det_resp = client.post(
            "/api/vision/detection/analyze",
            json={
                "image_id": img_id,
                "confidence_threshold": 0.4,
                "include_scene": True,
                "include_vlm_summary": False,
            },
        )
        assert det_resp.status_code == 200
        det_json = det_resp.json()
        assert det_json["detection"]["total_count"] == 1
        assert det_json["detection"]["counts_by_class"] == {"person": 1}
        assert det_json["ai_interpretation"] is None
        assert det_json["scene"]["success"] is True

        rid = det_json["detection"]["id"]
        prev = client.get(f"/api/vision/detection/{rid}/preview")
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "image/png"

        # Requesting cloud AI interpretation without user_confirmed=True returns 403
        denied_vlm = client.post(
            "/api/vision/detection/analyze",
            json={
                "image_id": img_id,
                "include_vlm_summary": True,
                "user_confirmed": False,
            },
        )
        assert denied_vlm.status_code == 403

        scene_only = client.post(
            "/api/vision/scene/analyze",
            json={"image_id": img_id, "top_k": 3},
        )
        assert scene_only.status_code == 200
        assert scene_only.json()["scene"]["success"] is True

        assert client.delete(f"/api/vision/detection/{rid}").json()["deleted"] is True
        assert client.delete(f"/api/vision/images/{img_id}").json()["deleted"] is True


def test_vision_subtask95_webcam_rest_ws_permissions_and_shutdown(test_settings) -> None:
    import math
    import time

    import numpy as np

    from vision.webcam import CameraDeviceInfo

    class _MockCap:
        def __init__(self) -> None:
            self.released = False
            self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def isOpened(self) -> bool:
            return not self.released

        def get(self, prop_id: int) -> float:
            return 640.0 if prop_id == 3 else 480.0

        def read(self):
            return (False, None) if self.released else (True, self.frame.copy())

        def release(self) -> None:
            self.released = True

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container
        mock_cap = _MockCap()

        outs = {}
        for stride in (8, 16, 32):
            n = (640 // stride) * (640 // stride)
            outs[f"cls_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
            outs[f"obj_{stride}"] = np.zeros((1, n, 1), dtype=np.float32)
            outs[f"bbox_{stride}"] = np.zeros((1, n, 4), dtype=np.float32)
            outs[f"kps_{stride}"] = np.zeros((1, n, 10), dtype=np.float32)
        outs["cls_8"][0, 40, 0] = 0.91
        outs["obj_8"][0, 40, 0] = 0.91
        outs["bbox_8"][0, 40, 2] = math.log(12.0)
        outs["bbox_8"][0, 40, 3] = math.log(14.0)

        container.face_detector._runner = lambda _i, _d: (outs, "MockExec")  # noqa: SLF001
        container.webcam_service._probe_fn = lambda: [  # noqa: SLF001
            CameraDeviceInfo(0, "Mock HD Webcam", "DSHOW", 640, 480)
        ]
        container.webcam_service._capture_factory = lambda _i, _w, _h: mock_cap  # noqa: SLF001

        assert client.get("/api/vision/webcam/status").json()["active"] is False
        assert client.get("/api/vision/webcam/snapshot").status_code == 409

        devs = client.get("/api/vision/webcam/devices").json()["devices"]
        assert devs[0]["name"] == "Mock HD Webcam"

        denied = client.post(
            "/api/vision/webcam/start",
            json={"device_index": 0, "user_confirmed": False},
        )
        assert denied.status_code == 403

        started = client.post(
            "/api/vision/webcam/start",
            json={"device_index": 0, "target_fps": 15, "user_confirmed": True},
        )
        assert started.status_code == 200
        assert started.json()["active"] is True

        with client.websocket_connect("/api/vision/webcam/ws") as ws:
            first_msg = ws.receive_json()
            assert first_msg["type"] in ("webcam.status", "webcam.frame")
            deadline = time.monotonic() + 2.0
            got_frame = first_msg["type"] == "webcam.frame"
            while not got_frame and time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "webcam.frame":
                    got_frame = True
                    assert msg["payload"]["face_count"] == 1
            assert got_frame is True

        stopped = client.post("/api/vision/webcam/stop")
        assert stopped.status_code == 200
        assert stopped.json()["active"] is False
        assert mock_cap.released is True


def test_vision_subtask96_visual_memory_and_consent_lifecycle(test_settings) -> None:
    import io

    from PIL import Image

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container

        class _FakeClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**_kwargs):
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="The image shows a blue mug beside a laptop."
                                    )
                                )
                            ]
                        )

        container.vision_provider._verified = True  # noqa: SLF001
        container.vision_provider._active_model = "qwen/qwen3.8-27b"  # noqa: SLF001
        container.vision_provider._client = _FakeClient()  # noqa: SLF001
        container.vision_provider._api_key = "gsk_test_96"  # noqa: SLF001
        container.groq_client._api_key = "gsk_test_96"  # noqa: SLF001

        async def _fake_chat(messages, **_kwargs):
            joined = "\n".join(str(m.get("content", "")) for m in messages)
            assert "blue mug" in joined.lower()
            return "The blue mug is next to the laptop.", "mock-model"

        container.groq_client.chat_completion = _fake_chat  # type: ignore[method-assign]

        buf = io.BytesIO()
        Image.new("RGB", (240, 180), (40, 90, 180)).save(buf, format="PNG")
        up = client.post(
            "/api/vision/images/upload",
            files={"file": ("workspace.png", buf.getvalue(), "image/png")},
        )
        assert up.status_code == 200
        img_id = up.json()["image"]["id"]

        ask = client.post(
            "/api/vision/images/ask",
            json={
                "image_id": img_id,
                "question": "Describe this desk setup.",
                "user_confirmed": True,
            },
        )
        assert ask.status_code == 200

        mem_list = client.get("/api/vision/memory")
        assert mem_list.status_code == 200
        items = mem_list.json()["items"]
        assert len(items) == 1
        vm_id = items[0]["id"]
        assert items[0]["is_temporary"] is True
        assert items[0]["saved_to_long_term"] is False

        fu = client.post(
            f"/api/vision/memory/{vm_id}/follow-up",
            json={"question": "What is beside the laptop?"},
        )
        assert fu.status_code == 200
        assert "blue mug" in fu.json()["answer"].lower()

        # Promoting to long-term memory requires explicit consent
        denied_save = client.post(
            f"/api/vision/memory/{vm_id}/save",
            json={"user_confirmed": False},
        )
        assert denied_save.status_code == 403

        ok_save = client.post(
            f"/api/vision/memory/{vm_id}/save",
            json={"custom_note": "Desk layout", "category": "fact", "user_confirmed": True},
        )
        assert ok_save.status_code == 200
        assert ok_save.json()["item"]["saved_to_long_term"] is True

        # Deleting the underlying uploaded image purges temporary visual context
        del_img = client.delete(f"/api/vision/images/{img_id}")
        assert del_img.status_code == 200
        assert client.get("/api/vision/memory").json()["items"] == []

        # Explicitly saved summary remains in LongTermMemory
        mems = client.get("/api/memory").json()["memories"]
        assert any("Desk layout" in m["content"] for m in mems)


def test_vision_subtask97_voice_vision_api_ws_and_consent(test_settings) -> None:
    from PIL import Image, ImageDraw

    from vision.screenshot import MonitorBounds

    app = create_app(test_settings)
    with TestClient(app) as client:
        container = app.state.container

        img = Image.new("RGB", (480, 140), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((24, 48), "JARVIS OCR PASS 97", fill=(0, 0, 0))

        container.screenshot_service._grabber = lambda _l, _t, _w, _h: img.copy()  # noqa: SLF001
        container.screenshot_service._monitors_fn = lambda: [  # noqa: SLF001
            MonitorBounds(1, 0, 0, 480, 140, False)
        ]

        with client.websocket_connect("/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "connection.ready"

            # Unconfirmed screen OCR command is rejected by ToolRegistry permission policy
            denied = client.post(
                "/api/assistant/message",
                json={"content": "Read the text on my screen."},
            )
            assert denied.status_code == 200
            d_json = denied.json()
            assert d_json["error_code"] == "permission_denied"
            assert "requires your confirmation" in d_json["spoken_text"].lower()

            # Confirm via follow-up 'Yes, allow once' runs pending OCR once
            allowed = client.post(
                "/api/assistant/message",
                json={"content": "Yes, allow once"},
            )
            assert allowed.status_code == 200
            a_json = allowed.json()
            assert a_json["assistant_message"]["action_status"] == "executed"
            assert a_json["spoken_text"]
            assert len(client.get("/api/vision/memory").json()["items"]) == 1

            seen_types: set[str] = set()
            for _ in range(20):
                ev = ws.receive_json()
                seen_types.add(ev["type"])
                if {
                    "vision.permission_required",
                    "vision.operation_status",
                    "voice.vision_transcript",
                }.issubset(seen_types):
                    break
            assert "vision.permission_required" in seen_types
            assert "vision.operation_status" in seen_types
            assert "voice.vision_transcript" in seen_types
