"""REST endpoints for Subtask 9.1 Screenshot Capture and Screen Understanding."""

import asyncio
from typing import Literal

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, Field

from ai_engine.groq_client import AIServiceError
from api.deps import ContainerDep
from core.events import EventBus
from security.permissions import PolicyAction, RiskLevel
from vision.document_qa import DocumentTaskType
from vision.documents import DocumentValidationError
from vision.image_understanding import ImageAnalysisMode, ImageUnderstandingError
from vision.object_detection import DevicePreference, ObjectDetectionError
from vision.ocr import OcrError
from vision.scene_recognition import SceneRecognitionError
from vision.screenshot import ScreenRegion, VisionCaptureError
from vision.visual_memory import VisualMemoryError
from vision.webcam import WebcamError

router = APIRouter(prefix="/api/vision", tags=["vision"])


class ScreenRegionPayload(BaseModel):
    x: int
    y: int
    width: int = Field(ge=32, le=8000)
    height: int = Field(ge=32, le=8000)


class ScreenshotCaptureRequest(BaseModel):
    mode: Literal["full", "window", "region"] = "full"
    region: ScreenRegionPayload | None = None
    analyze: bool = False
    question: str = Field(
        default="Describe what is visible on this screen, including open apps or errors.",
        max_length=1000,
    )
    user_confirmed: bool = False


class ScreenshotAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class VisionPermissionRequest(BaseModel):
    screenshot_capture: Literal["allow", "ask"] | None = None
    image_analyze: Literal["allow", "ask"] | None = None
    ocr_extract: Literal["allow", "ask"] | None = None
    camera_capture: Literal["allow", "ask"] | None = None


class ScreenshotOcrRequest(BaseModel):
    language: str = Field(default="eng", max_length=24)
    preprocess: bool = True
    region: ScreenRegionPayload | None = None


class DocumentAnalyzeRequest(BaseModel):
    task: DocumentTaskType = "summarize"
    question: str = Field(default="", max_length=1000)


class ImageUnderstandRequest(BaseModel):
    image_id: str | None = None
    screenshot_id: str | None = None
    mode: Literal["describe", "objects", "scene", "chart_diagram", "screenshot", "qa"] = (
        "describe"
    )
    question: str = Field(default="", max_length=1000)
    user_confirmed: bool = False


class ImageAskRequest(BaseModel):
    image_id: str | None = None
    screenshot_id: str | None = None
    question: str = Field(min_length=1, max_length=1000)
    user_confirmed: bool = False


class ImageCompareRequest(BaseModel):
    primary_image_id: str | None = None
    primary_screenshot_id: str | None = None
    secondary_image_id: str | None = None
    secondary_screenshot_id: str | None = None
    question: str = Field(
        default="What changed or differs between these two images?",
        max_length=1000,
    )
    user_confirmed: bool = False


class DetectionAnalyzeRequest(BaseModel):
    image_id: str | None = None
    screenshot_id: str | None = None
    confidence_threshold: float = Field(default=0.4, ge=0.05, le=0.95)
    class_filter: list[str] = Field(default_factory=list)
    device: DevicePreference = "auto"
    include_scene: bool = True
    include_vlm_summary: bool = False
    user_confirmed: bool = False


class SceneAnalyzeRequest(BaseModel):
    image_id: str | None = None
    screenshot_id: str | None = None
    device: DevicePreference = "auto"
    top_k: int = Field(default=5, ge=1, le=10)


class WebcamStartRequest(BaseModel):
    device_index: int = Field(default=0, ge=0, le=16)
    width: int = Field(default=640, ge=160, le=1920)
    height: int = Field(default=480, ge=120, le=1080)
    target_fps: int = Field(default=12, ge=2, le=30)
    confidence_threshold: float = Field(default=0.6, ge=0.2, le=0.95)
    device: DevicePreference = "auto"
    user_confirmed: bool = False


class VisualFollowUpRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = None
    use_vision: bool = False
    user_confirmed: bool = False


class VisualCompareRequest(BaseModel):
    primary_item_id: str = Field(min_length=8, max_length=64)
    secondary_item_id: str = Field(min_length=8, max_length=64)
    question: str = Field(
        default="What changed or differs between these two visuals?",
        min_length=1,
        max_length=1000,
    )
    user_confirmed: bool = False


class VisualSaveMemoryRequest(BaseModel):
    custom_note: str = Field(default="", max_length=400)
    category: Literal["preference", "project", "personal", "fact", "workflow", "general"] = "fact"
    user_confirmed: bool = False


async def _publish_vision_event(bus: EventBus, event_type: str, payload: dict[str, object]) -> None:
    await bus.publish(event_type, payload)


@router.get("/status")
async def get_vision_status(container: ContainerDep) -> dict[str, object]:
    """Return modular vision provider availability, Tesseract status, and permission state."""
    vp_status = container.vision_provider.status()
    tess = container.settings.resolved_tesseract_cmd
    cap_dec = container.permissions.evaluate(
        "screenshot_capture", RiskLevel.SENSITIVE, user_confirmed=False
    )
    ana_dec = container.permissions.evaluate(
        "image_analyze", RiskLevel.SENSITIVE, user_confirmed=False
    )
    ocr_dec = container.permissions.evaluate(
        "ocr_extract", RiskLevel.SENSITIVE, user_confirmed=False
    )
    cam_dec = container.permissions.evaluate(
        "camera_capture", RiskLevel.SENSITIVE, user_confirmed=False
    )
    return {
        "provider": {
            "configured": vp_status.configured,
            "preferred_model": vp_status.preferred_model,
            "active_model": vp_status.active_model,
            "verified": vp_status.verified,
            "available_models": vp_status.available_models[:20],
            "note": vp_status.note,
        },
        "tesseract_available": bool(tess and tess.exists()),
        "ocr_available": container.ocr_service.is_available,
        "ocr_languages": container.ocr_service.available_languages(),
        "screenshot_count": len(container.screenshot_service.list_screenshots()),
        "document_count": len(container.document_service.list_documents()),
        "image_count": len(container.image_understanding.list_images()),
        "visual_memory_count": len(await container.visual_memory.list_context(limit=50)),
        "detection_available": container.object_detector.model_available,
        "scene_available": container.scene_recognizer.model_available,
        "face_detection_available": container.face_detector.model_available,
        "permissions": {
            "screenshot_capture": "allow" if cap_dec.allowed else "ask",
            "image_analyze": "allow" if ana_dec.allowed else "ask",
            "ocr_extract": "allow" if ocr_dec.allowed else "ask",
            "camera_capture": "allow" if cam_dec.allowed else "ask",
        },
    }


@router.post("/permissions")
async def update_vision_permissions(
    body: VisionPermissionRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Allow explicit user opt-in/revocation for voice/chat screen capture, VQA, OCR & camera."""
    if body.screenshot_capture is not None:
        container.permissions.set_policy(
            "screenshot_capture",
            PolicyAction.ALLOW if body.screenshot_capture == "allow" else PolicyAction.ASK,
        )
    if body.image_analyze is not None:
        container.permissions.set_policy(
            "image_analyze",
            PolicyAction.ALLOW if body.image_analyze == "allow" else PolicyAction.ASK,
        )
    if body.ocr_extract is not None:
        container.permissions.set_policy(
            "ocr_extract",
            PolicyAction.ALLOW if body.ocr_extract == "allow" else PolicyAction.ASK,
        )
    if body.camera_capture is not None:
        container.permissions.set_policy(
            "camera_capture",
            PolicyAction.ALLOW if body.camera_capture == "allow" else PolicyAction.ASK,
        )
    return await get_vision_status(container)


@router.post("/verify-provider")
async def verify_vision_provider(container: ContainerDep) -> dict[str, object]:
    """Verify configured Groq vision model accessibility against the live account."""
    st = await container.vision_provider.verify()
    return {
        "configured": st.configured,
        "preferred_model": st.preferred_model,
        "active_model": st.active_model,
        "verified": st.verified,
        "available_models": st.available_models[:20],
        "note": st.note,
    }


@router.get("/screenshots/monitors")
async def list_monitors(container: ContainerDep) -> dict[str, object]:
    """Return available desktop monitor geometry for region selection."""
    try:
        monitors = container.screenshot_service.list_monitors()
    except VisionCaptureError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"monitors": monitors}


@router.get("/screenshots")
async def list_screenshots(container: ContainerDep) -> dict[str, object]:
    """List retained screenshots newest-first without exposing host paths."""
    return {"screenshots": container.screenshot_service.list_screenshots()}


@router.post("/screenshots/capture")
async def capture_screenshot(
    body: ScreenshotCaptureRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Capture desktop, active window, or region after explicit user confirmation."""
    decision = container.permissions.evaluate(
        "screenshot_capture",
        RiskLevel.SENSITIVE,
        user_confirmed=body.user_confirmed,
    )
    if not decision.allowed:
        raise HTTPException(status_code=403, detail=decision.reason)

    region = (
        ScreenRegion(
            x=body.region.x,
            y=body.region.y,
            width=body.region.width,
            height=body.region.height,
        )
        if body.region is not None
        else None
    )
    try:
        rec = container.screenshot_service.capture(mode=body.mode, region=region)
    except VisionCaptureError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    public_rec = rec.to_public_dict()
    await _publish_vision_event(
        container.event_bus,
        "vision.screenshot_captured",
        {"screenshot": public_rec},
    )

    analysis: dict[str, object] | None = None
    if body.analyze:
        raw_bytes = container.screenshot_service.get_image_bytes(rec.id)
        res = await container.vision_provider.analyze_image(raw_bytes, body.question)
        if res.success:
            public_rec = container.screenshot_service.update_analysis(
                rec.id,
                question=body.question,
                answer=res.answer,
                model_used=res.model_used or "",
            )
        analysis = {
            "success": res.success,
            "answer": res.answer,
            "model_used": res.model_used,
            "error_code": res.error_code,
            "error_message": res.error_message,
            "latency_ms": res.latency_ms,
            "compressed_bytes": res.compressed_bytes,
            "width": res.width,
            "height": res.height,
        }

    visual_item = await container.visual_memory.record_context(
        source_type="screenshot",
        source_ref_id=rec.id,
        title=rec.window_title or f"Screenshot ({rec.mode})",
        thumbnail_url=f"/api/vision/screenshots/{rec.id}/image",
        width=rec.width,
        height=rec.height,
        user_question=body.question if analysis and analysis.get("success") else "",
        analysis_summary=str(analysis["answer"]) if analysis and analysis.get("success") else "",
        provenance={"cloud_ai_interpretation": bool(analysis and analysis.get("success"))},
    )
    return {"screenshot": public_rec, "analysis": analysis, "visual_memory_item": visual_item}


@router.get("/screenshots/{screenshot_id}/image")
async def get_screenshot_image(screenshot_id: str, container: ContainerDep) -> Response:
    """Serve retained screenshot PNG bytes safely by validated ID."""
    try:
        raw = container.screenshot_service.get_image_bytes(screenshot_id)
    except VisionCaptureError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=raw, media_type="image/png")


@router.post("/screenshots/{screenshot_id}/ask")
async def ask_about_screenshot(
    screenshot_id: str,
    body: ScreenshotAskRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Run visual question answering on a captured screenshot via VisionProvider."""
    try:
        raw = container.screenshot_service.get_image_bytes(screenshot_id)
    except VisionCaptureError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    res = await container.vision_provider.analyze_image(raw, body.question)
    updated = container.screenshot_service.get_record(screenshot_id).to_public_dict()
    if res.success:
        updated = container.screenshot_service.update_analysis(
            screenshot_id,
            question=body.question,
            answer=res.answer,
            model_used=res.model_used or "",
        )
        rec = container.screenshot_service.get_record(screenshot_id)
        await container.visual_memory.record_context(
            source_type="screenshot",
            source_ref_id=screenshot_id,
            title=rec.window_title or f"Screenshot ({rec.mode})",
            thumbnail_url=f"/api/vision/screenshots/{screenshot_id}/image",
            width=rec.width,
            height=rec.height,
            user_question=body.question,
            analysis_summary=res.answer,
            provenance={"cloud_ai_interpretation": True},
        )
        await _publish_vision_event(
            container.event_bus,
            "vision.analysis_completed",
            {"screenshot": updated, "question": body.question, "answer": res.answer},
        )
    return {
        "screenshot": updated,
        "analysis": {
            "success": res.success,
            "answer": res.answer,
            "model_used": res.model_used,
            "error_code": res.error_code,
            "error_message": res.error_message,
            "latency_ms": res.latency_ms,
            "compressed_bytes": res.compressed_bytes,
            "width": res.width,
            "height": res.height,
        },
    }


@router.delete("/screenshots/{screenshot_id}")
async def delete_screenshot(screenshot_id: str, container: ContainerDep) -> dict[str, object]:
    """Delete a specific retained screenshot."""
    try:
        deleted = container.screenshot_service.delete_screenshot(screenshot_id)
    except VisionCaptureError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Screenshot not found")
    await container.visual_memory.remove_by_source_ref(screenshot_id)
    return {"deleted": True, "id": screenshot_id}


@router.delete("/screenshots")
async def clear_screenshots(container: ContainerDep) -> dict[str, object]:
    """Clear all retained screenshots."""
    count = container.screenshot_service.clear_history()
    await container.visual_memory.clear_by_source_types(("screenshot",))
    return {"cleared": count}


@router.post("/screenshots/{screenshot_id}/ocr")
async def ocr_screenshot(
    screenshot_id: str,
    body: ScreenshotOcrRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Run local Tesseract OCR on an existing screenshot without automatic cloud upload."""
    try:
        raw = container.screenshot_service.get_image_bytes(screenshot_id)
        rec = container.screenshot_service.get_record(screenshot_id)
    except VisionCaptureError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    region_tuple = (
        (body.region.x, body.region.y, body.region.width, body.region.height)
        if body.region is not None
        else None
    )
    try:
        ocr_res = await asyncio.to_thread(
            container.ocr_service.extract_from_bytes,
            raw,
            language=body.language,
            preprocess=body.preprocess,
            region=region_tuple,
        )
        bundle = await asyncio.to_thread(
            container.document_service.process_screenshot_ocr,
            screenshot_name=f"screenshot_{rec.id[:8]}.png",
            raw_bytes=raw,
            language=body.language,
            preprocess=body.preprocess,
            region=region_tuple,
        )
    except (OcrError, DocumentValidationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await container.visual_memory.record_context(
        source_type="screenshot",
        source_ref_id=rec.id,
        title=rec.window_title or f"Screenshot ({rec.mode})",
        thumbnail_url=f"/api/vision/screenshots/{rec.id}/image",
        width=rec.width,
        height=rec.height,
        ocr_summary=ocr_res.text,
        ocr_confidence=ocr_res.mean_confidence,
        provenance={"cloud_ai_interpretation": False},
    )
    return {"ocr": ocr_res.to_dict(include_words=True), "document_bundle": bundle}


@router.post("/documents/upload")
async def upload_and_extract_document(
    container: ContainerDep,
    file: UploadFile = File(...),  # noqa: B008
    language: str = Form(default="eng"),
    preprocess: bool = Form(default=True),
) -> dict[str, object]:
    """Validate uploaded image/PDF locally and extract text/tables cleanly (never sends to AI)."""
    raw_bytes = await file.read()
    try:
        bundle = await asyncio.to_thread(
            container.document_service.process_upload,
            filename=file.filename or "document",
            content_type=file.content_type,
            raw_bytes=raw_bytes,
            language=language,
            preprocess=preprocess,
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_meta = bundle["document"]
    await container.visual_memory.record_context(
        source_type="document_ocr",
        source_ref_id=str(doc_meta["id"]),
        title=str(doc_meta.get("filename") or "Uploaded Document"),
        thumbnail_url=f"/api/vision/documents/{doc_meta['id']}/preview?page=1",
        ocr_summary=str(bundle.get("full_text") or "")[:1500],
        ocr_confidence=(
            float(doc_meta["mean_confidence"])
            if doc_meta.get("mean_confidence") is not None
            else None
        ),
        provenance={"cloud_ai_interpretation": False},
    )
    await _publish_vision_event(
        container.event_bus,
        "vision.document_extracted",
        {"document": doc_meta},
    )
    return bundle


@router.get("/documents")
async def list_documents(container: ContainerDep) -> dict[str, object]:
    """List extracted documents newest-first."""
    return {"documents": container.document_service.list_documents()}


@router.get("/documents/{doc_id}")
async def get_document(doc_id: str, container: ContainerDep) -> dict[str, object]:
    """Fetch full extracted pages, warnings, headings, and tables for a document."""
    try:
        return container.document_service.get_document_bundle(doc_id)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/documents/{doc_id}/preview")
async def get_document_preview(
    doc_id: str,
    container: ContainerDep,
    page: int = Query(default=1, ge=1, le=200),
) -> Response:
    """Serve rendered PNG preview for a PDF page or uploaded image safely."""
    try:
        png = await asyncio.to_thread(
            container.document_service.render_page_preview_png, doc_id, page
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png, media_type="image/png")


@router.post("/documents/{doc_id}/analyze")
async def analyze_document_with_groq(
    doc_id: str,
    body: DocumentAnalyzeRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Explicit user-requested cloud Groq understanding on locally extracted document text."""
    try:
        rec = container.document_service.get_record(doc_id)
        pages = container.document_service.get_pages(doc_id)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    out = await container.document_analyzer.analyze(
        rec,
        pages,
        task=body.task,
        question=body.question,
    )
    if out.success:
        container.document_service.update_ai_result(
            doc_id,
            task=body.task,
            answer=out.answer,
            model=out.model_used or "",
        )
        await container.visual_memory.record_context(
            source_type="document_ocr",
            source_ref_id=doc_id,
            title=rec.filename,
            thumbnail_url=f"/api/vision/documents/{doc_id}/preview?page=1",
            user_question=body.question or body.task,
            analysis_summary=out.answer,
            provenance={"cloud_ai_interpretation": True},
        )
    return {
        "document": container.document_service.get_record(doc_id).to_public_dict(),
        "analysis": {
            "success": out.success,
            "task": out.task,
            "answer": out.answer,
            "model_used": out.model_used,
            "error_code": out.error_code,
            "error_message": out.error_message,
            "sent_chars": out.sent_chars,
            "truncated": out.truncated,
            "cloud_sent": True,
        },
    }


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, container: ContainerDep) -> dict[str, object]:
    """Delete one stored document and its extracted pages."""
    try:
        deleted = container.document_service.delete_document(doc_id)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    await container.visual_memory.remove_by_source_ref(doc_id)
    return {"deleted": True, "id": doc_id}


@router.delete("/documents")
async def clear_documents(container: ContainerDep) -> dict[str, object]:
    """Delete all stored documents and extracted OCR pages."""
    count = container.document_service.clear_history()
    await container.visual_memory.clear_by_source_types(("document_ocr",))
    return {"cleared": count}


def _resolve_image_bytes(
    container: ContainerDep,
    *,
    image_id: str | None,
    screenshot_id: str | None,
) -> tuple[bytes, str | None]:
    if image_id:
        try:
            return container.image_understanding.get_image_bytes(image_id), image_id
        except ImageUnderstandingError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if screenshot_id:
        try:
            return container.screenshot_service.get_image_bytes(screenshot_id), None
        except VisionCaptureError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail="Provide either image_id or screenshot_id.")


@router.post("/images/upload")
async def upload_image_for_understanding(
    container: ContainerDep,
    file: UploadFile = File(...),  # noqa: B008
) -> dict[str, object]:
    """Validate and store an image locally without sending it to cloud AI."""
    raw = await file.read()
    try:
        rec = await asyncio.to_thread(
            container.image_understanding.store_upload,
            filename=file.filename or "image.png",
            content_type=file.content_type,
            raw_bytes=raw,
        )
    except ImageUnderstandingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await container.visual_memory.record_context(
        source_type="uploaded_image",
        source_ref_id=rec.id,
        title=rec.filename,
        thumbnail_url=f"/api/vision/images/{rec.id}/preview",
        width=rec.width,
        height=rec.height,
        provenance={"cloud_ai_interpretation": False},
    )
    return {"image": rec.to_public_dict()}


@router.get("/images")
async def list_understanding_images(container: ContainerDep) -> dict[str, object]:
    """List uploaded images newest-first without exposing host paths."""
    return {"images": container.image_understanding.list_images()}


@router.get("/images/{image_id}/preview")
async def get_understanding_image_preview(
    image_id: str, container: ContainerDep
) -> Response:
    """Serve decoded PNG preview bytes safely without executing uploaded data."""
    try:
        png = await asyncio.to_thread(
            container.image_understanding.get_preview_png, image_id
        )
    except ImageUnderstandingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png, media_type="image/png")


@router.post("/images/analyze")
async def analyze_image_endpoint(
    body: ImageUnderstandRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Analyze a selected image/screenshot after explicit user permission confirmation."""
    decision = container.permissions.evaluate(
        "image_analyze",
        RiskLevel.SENSITIVE,
        user_confirmed=body.user_confirmed,
    )
    if not decision.allowed:
        raise HTTPException(status_code=403, detail=decision.reason)

    raw_bytes, used_img_id = _resolve_image_bytes(
        container, image_id=body.image_id, screenshot_id=body.screenshot_id
    )
    mode_val: ImageAnalysisMode = body.mode
    out = await container.image_understanding.analyze_bytes(
        raw_bytes,
        mode=mode_val,
        question=body.question,
        image_id=used_img_id,
    )
    if out.success:
        ref_id = used_img_id or body.screenshot_id or ""
        if used_img_id:
            img_rec = container.image_understanding.get_record(used_img_id)
            v_title, v_w, v_h = img_rec.filename, img_rec.width, img_rec.height
            v_thumb = f"/api/vision/images/{used_img_id}/preview"
            v_type = "uploaded_image"
        elif body.screenshot_id:
            shot_rec = container.screenshot_service.get_record(body.screenshot_id)
            v_title = shot_rec.window_title or "Screenshot"
            v_w, v_h = shot_rec.width, shot_rec.height
            v_thumb = f"/api/vision/screenshots/{body.screenshot_id}/image"
            v_type = "screenshot"
        else:
            v_title, v_w, v_h, v_thumb, v_type = "Image analysis", 0, 0, "", "uploaded_image"
        await container.visual_memory.record_context(
            source_type=v_type,
            source_ref_id=ref_id,
            title=v_title,
            thumbnail_url=v_thumb,
            width=v_w,
            height=v_h,
            object_summary=", ".join(obj.name for obj in out.objects),
            scene_category=str(
                out.structured.get("Environment")
                or out.structured.get("Scene Type")
                or ""
            ),
            user_question=body.question or mode_val,
            analysis_summary=out.raw_answer,
            provenance={"cloud_ai_interpretation": True},
        )
    await _publish_vision_event(
        container.event_bus,
        "vision.image_analyzed",
        {"mode": mode_val, "success": out.success, "model_used": out.model_used},
    )
    return {
        "analysis": out.to_dict(),
        "image": (
            container.image_understanding.get_record(used_img_id).to_public_dict()
            if used_img_id
            else None
        ),
    }


@router.post("/images/ask")
async def ask_image_endpoint(
    body: ImageAskRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Answer a visual question grounded in the selected uploaded image or screenshot."""
    decision = container.permissions.evaluate(
        "image_analyze",
        RiskLevel.SENSITIVE,
        user_confirmed=body.user_confirmed,
    )
    if not decision.allowed:
        raise HTTPException(status_code=403, detail=decision.reason)

    raw_bytes, used_img_id = _resolve_image_bytes(
        container, image_id=body.image_id, screenshot_id=body.screenshot_id
    )
    out = await container.image_understanding.analyze_bytes(
        raw_bytes,
        mode="qa",
        question=body.question,
        image_id=used_img_id,
    )
    if out.success:
        ref_id = used_img_id or body.screenshot_id or ""
        await container.visual_memory.record_context(
            source_type="uploaded_image" if used_img_id else "screenshot",
            source_ref_id=ref_id,
            thumbnail_url=(
                f"/api/vision/images/{used_img_id}/preview"
                if used_img_id
                else f"/api/vision/screenshots/{body.screenshot_id}/image"
            ),
            user_question=body.question,
            analysis_summary=out.raw_answer,
            provenance={"cloud_ai_interpretation": True},
        )
    return {
        "analysis": out.to_dict(),
        "image": (
            container.image_understanding.get_record(used_img_id).to_public_dict()
            if used_img_id
            else None
        ),
    }


@router.post("/images/compare")
async def compare_images_endpoint(
    body: ImageCompareRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Compare two uploaded images or screenshots visually after user confirmation."""
    decision = container.permissions.evaluate(
        "image_analyze",
        RiskLevel.SENSITIVE,
        user_confirmed=body.user_confirmed,
    )
    if not decision.allowed:
        raise HTTPException(status_code=403, detail=decision.reason)

    first_bytes, first_img_id = _resolve_image_bytes(
        container,
        image_id=body.primary_image_id,
        screenshot_id=body.primary_screenshot_id,
    )
    second_bytes, _ = _resolve_image_bytes(
        container,
        image_id=body.secondary_image_id,
        screenshot_id=body.secondary_screenshot_id,
    )
    out = await container.image_understanding.compare_bytes(
        first_bytes,
        second_bytes,
        question=body.question,
        primary_image_id=first_img_id,
    )
    return {"analysis": out.to_dict()}


@router.delete("/images/{image_id}")
async def delete_understanding_image(
    image_id: str, container: ContainerDep
) -> dict[str, object]:
    """Delete one stored uploaded image."""
    try:
        deleted = container.image_understanding.delete_image(image_id)
    except ImageUnderstandingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Image not found")
    await container.visual_memory.remove_by_source_ref(image_id)
    return {"deleted": True, "id": image_id}


@router.delete("/images")
async def clear_understanding_images(container: ContainerDep) -> dict[str, object]:
    """Clear all uploaded understanding images."""
    count = container.image_understanding.clear_history()
    await container.visual_memory.clear_by_source_types(("uploaded_image",))
    return {"cleared": count}


@router.get("/detection/status")
async def get_detection_status(container: ContainerDep) -> dict[str, object]:
    """Return local object detector and scene classifier readiness and GPU providers."""
    return {
        "detection": container.object_detector.status(),
        "scene": container.scene_recognizer.status(),
    }


@router.get("/detection/history")
async def list_detection_history(container: ContainerDep) -> dict[str, object]:
    """List retained detection runs newest-first without exposing host paths."""
    return {"results": container.object_detector.list_results()}


@router.post("/detection/analyze")
async def analyze_detection_endpoint(
    body: DetectionAnalyzeRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Run local ONNX object detection + scene recognition cleanly off event loop."""
    if body.include_vlm_summary:
        decision = container.permissions.evaluate(
            "image_analyze",
            RiskLevel.SENSITIVE,
            user_confirmed=body.user_confirmed,
        )
        if not decision.allowed:
            raise HTTPException(status_code=403, detail=decision.reason)

    raw_bytes, used_img_id = _resolve_image_bytes(
        container, image_id=body.image_id, screenshot_id=body.screenshot_id
    )
    source_name = (
        container.image_understanding.get_record(used_img_id).filename
        if used_img_id
        else "screenshot.png"
    )

    try:
        det_rec = await asyncio.to_thread(
            container.object_detector.detect_bytes,
            raw_bytes,
            source_name=source_name,
            confidence_threshold=body.confidence_threshold,
            class_filter=body.class_filter,
            device=body.device,
        )
    except ObjectDetectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    scene_dict: dict[str, object] | None = None
    if body.include_scene:
        try:
            scene_res = await asyncio.to_thread(
                container.scene_recognizer.classify_bytes,
                raw_bytes,
                device=body.device,
            )
            scene_dict = scene_res.to_dict()
        except SceneRecognitionError as exc:
            scene_dict = {
                "success": False,
                "primary_scene": "Unavailable",
                "raw_label": "",
                "confidence": None,
                "uncertain": True,
                "secondary_categories": [],
                "explanation": str(exc),
                "error_code": "scene_error",
                "error_message": str(exc),
            }

    ai_interpretation: dict[str, object] | None = None
    if body.include_vlm_summary:
        prompt_hint = (
            f"Local object detector found: {det_rec.counts_by_class}. "
            + (
                f"Scene model predicted: {scene_dict.get('primary_scene')}. "
                if scene_dict
                else ""
            )
            + "Explain the overall environment and interactions among visible objects."
        )
        vlm_out = await container.image_understanding.analyze_bytes(
            raw_bytes,
            mode="describe",
            question=prompt_hint,
            image_id=used_img_id,
        )
        ai_interpretation = vlm_out.to_dict()

    pub_det = det_rec.to_public_dict()
    obj_summary = ", ".join(
        f"{cnt} {cls}" for cls, cnt in sorted(det_rec.counts_by_class.items())
    ) or f"{det_rec.total_count} object(s)"
    sc_cat = (
        str(scene_dict.get("primary_scene") or "")
        if scene_dict and scene_dict.get("success")
        else ""
    )
    sc_conf_raw = scene_dict.get("confidence") if scene_dict and scene_dict.get("success") else None
    sc_conf = float(sc_conf_raw) if isinstance(sc_conf_raw, int | float) else None
    ai_ans = (
        str(ai_interpretation.get("raw_answer") or "")
        if ai_interpretation and ai_interpretation.get("success")
        else ""
    )
    await container.visual_memory.record_context(
        source_type="object_detection",
        source_ref_id=used_img_id or body.screenshot_id or det_rec.id,
        title=source_name,
        thumbnail_url=f"/api/vision/detection/{det_rec.id}/preview",
        width=det_rec.image_width,
        height=det_rec.image_height,
        object_summary=obj_summary,
        object_counts=dict(det_rec.counts_by_class),
        scene_category=sc_cat,
        scene_confidence=sc_conf,
        analysis_summary=ai_ans,
        provenance={"cloud_ai_interpretation": bool(ai_ans)},
    )
    await _publish_vision_event(
        container.event_bus,
        "vision.objects_detected",
        {"result_id": det_rec.id, "total_count": det_rec.total_count},
    )
    return {
        "detection": pub_det,
        "scene": scene_dict,
        "ai_interpretation": ai_interpretation,
    }


@router.get("/detection/{result_id}")
async def get_detection_result(result_id: str, container: ContainerDep) -> dict[str, object]:
    """Retrieve a retained local detection record by ID."""
    try:
        return {"detection": container.object_detector.get_record(result_id).to_public_dict()}
    except ObjectDetectionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/detection/{result_id}/preview")
async def get_detection_preview_png(result_id: str, container: ContainerDep) -> Response:
    """Serve annotated PNG bounding-box preview safely."""
    try:
        png = await asyncio.to_thread(container.object_detector.get_annotated_png, result_id)
    except ObjectDetectionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png, media_type="image/png")


@router.delete("/detection/{result_id}")
async def delete_detection_result(result_id: str, container: ContainerDep) -> dict[str, object]:
    """Delete one stored detection result and its annotated preview PNG."""
    try:
        deleted = container.object_detector.delete_result(result_id)
    except ObjectDetectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Detection result not found")
    await container.visual_memory.remove_by_source_ref(result_id)
    return {"deleted": True, "id": result_id}


@router.delete("/detection")
async def clear_detection_history(container: ContainerDep) -> dict[str, object]:
    """Delete all stored detection results."""
    cleared = container.object_detector.clear_history()
    await container.visual_memory.clear_by_source_types(("object_detection",))
    return {"cleared": cleared}


@router.post("/scene/analyze")
async def analyze_scene_endpoint(
    body: SceneAnalyzeRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Run local Places365 scene classification on a stored image or screenshot."""
    raw_bytes, used_img_id = _resolve_image_bytes(
        container, image_id=body.image_id, screenshot_id=body.screenshot_id
    )
    try:
        res = await asyncio.to_thread(
            container.scene_recognizer.classify_bytes,
            raw_bytes,
            device=body.device,
            top_k=body.top_k,
        )
    except SceneRecognitionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await container.visual_memory.record_context(
        source_type="scene_recognition",
        source_ref_id=used_img_id or body.screenshot_id or "",
        title="Scene recognition",
        thumbnail_url=(
            f"/api/vision/images/{used_img_id}/preview"
            if used_img_id
            else (
                f"/api/vision/screenshots/{body.screenshot_id}/image"
                if body.screenshot_id
                else ""
            )
        ),
        scene_category=res.primary_scene,
        scene_confidence=res.confidence,
        provenance={"cloud_ai_interpretation": False},
    )
    return {"scene": res.to_dict()}


@router.get("/webcam/devices")
async def list_webcam_devices(
    container: ContainerDep,
    refresh: bool = Query(default=False),
) -> dict[str, object]:
    """Discover connected Windows webcams without starting any video stream."""
    devices = await asyncio.to_thread(container.webcam_service.discover_devices, refresh=refresh)
    return {"devices": devices}


@router.get("/webcam/status")
async def get_webcam_status(container: ContainerDep) -> dict[str, object]:
    """Return live webcam active state, FPS, latency, face count, and temporary track IDs."""
    st = container.webcam_service.status()
    cam_dec = container.permissions.evaluate(
        "camera_capture", RiskLevel.SENSITIVE, user_confirmed=False
    )
    st["permission"] = "allow" if cam_dec.allowed else "ask"
    return st


@router.post("/webcam/start")
async def start_webcam(body: WebcamStartRequest, container: ContainerDep) -> dict[str, object]:
    """Explicitly start webcam vision & face tracking after user permission check."""
    decision = container.permissions.evaluate(
        "camera_capture",
        RiskLevel.SENSITIVE,
        user_confirmed=body.user_confirmed,
    )
    if not decision.allowed:
        raise HTTPException(status_code=403, detail=decision.reason)

    try:
        st = await asyncio.to_thread(
            container.webcam_service.start,
            device_index=body.device_index,
            width=body.width,
            height=body.height,
            target_fps=body.target_fps,
            confidence_threshold=body.confidence_threshold,
            device=body.device,
        )
    except WebcamError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await _publish_vision_event(
        container.event_bus,
        "vision.webcam_started",
        {"device_index": body.device_index, "resolution": st["resolution"]},
    )
    return st


@router.post("/webcam/stop")
async def stop_webcam(container: ContainerDep) -> dict[str, object]:
    """Immediately stop active webcam stream and release hardware device."""
    st = await asyncio.to_thread(container.webcam_service.stop)
    await _publish_vision_event(container.event_bus, "vision.webcam_stopped", {})
    return st


@router.get("/webcam/snapshot")
async def get_webcam_snapshot(
    container: ContainerDep,
    save_context: bool = Query(default=False),
) -> dict[str, object]:
    """Return latest in-memory annotated webcam frame only when camera is already active."""
    try:
        snap = container.webcam_service.latest_snapshot()
    except WebcamError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if save_context:
        res_info = snap.get("resolution") if isinstance(snap.get("resolution"), dict) else {}
        await container.visual_memory.record_context(
            source_type="webcam_snapshot",
            title="Explicit webcam snapshot",
            width=int(res_info.get("width", 0)),
            height=int(res_info.get("height", 0)),
            object_summary=f"Faces detected: {int(snap.get('face_count', 0))}",
            object_counts={"face": int(snap.get("face_count", 0))},
            provenance={"cloud_ai_interpretation": False},
        )
    return snap


@router.websocket("/webcam/ws")
async def webcam_stream_ws(websocket: WebSocket) -> None:
    """Stream live annotated webcam frames and temporary face tracks over WebSocket."""
    await websocket.accept()
    container = websocket.app.state.container
    await websocket.send_json(
        {"type": "webcam.status", "payload": container.webcam_service.status()}
    )

    async def _push_frames() -> None:
        async for msg in container.webcam_service.subscribe():
            await websocket.send_json(msg)

    push_task = asyncio.create_task(_push_frames())
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        push_task.cancel()


@router.get("/memory")
async def list_visual_memory(
    container: ContainerDep,
    conversation_id: str | None = Query(default=None),
    q: str = Query(default=""),
    limit: int = Query(default=25, ge=1, le=50),
) -> dict[str, object]:
    """List or search active temporary session visual memory items."""
    if q.strip():
        items = await container.visual_memory.search_context(
            q.strip(), conversation_id=conversation_id, limit=limit
        )
    else:
        items = await container.visual_memory.list_context(
            conversation_id=conversation_id, limit=limit
        )
    return {"items": items, "count": len(items)}


@router.post("/memory/{item_id}/follow-up")
async def follow_up_visual_memory(
    item_id: str,
    body: VisualFollowUpRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Answer a follow-up question grounded in one temporary visual memory item."""
    item = await container.visual_memory.get_item(item_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail="Visual context item not found or has expired/been deleted.",
        )

    img_bytes = container.visual_memory.get_source_image_bytes(item)
    if body.use_vision and img_bytes is not None:
        decision = container.permissions.evaluate(
            "image_analyze",
            RiskLevel.SENSITIVE,
            user_confirmed=body.user_confirmed,
        )
        if not decision.allowed:
            raise HTTPException(status_code=403, detail=decision.reason)
        out = await container.image_understanding.analyze_bytes(
            img_bytes,
            mode="qa",
            question=body.question,
            image_id=item["source_ref_id"] if item["source_type"] == "uploaded_image" else None,
        )
        if not out.success:
            raise HTTPException(
                status_code=502, detail=out.error_message or "Vision analysis failed"
            )
        updated = await container.visual_memory.record_context(
            source_type=item["source_type"],
            source_ref_id=item["source_ref_id"],
            conversation_id=body.conversation_id or item["conversation_id"],
            user_question=body.question,
            analysis_summary=out.raw_answer,
            provenance={"cloud_ai_interpretation": True},
        )
        return {
            "item": updated,
            "answer": out.raw_answer,
            "used_vision_model": True,
            "model_used": out.model_used,
        }

    prompt_ctx = container.visual_memory.format_for_prompt(item)
    if not container.groq_client.is_configured:
        return {
            "item": item,
            "answer": prompt_ctx,
            "used_vision_model": False,
            "model_used": "local_summary",
        }
    try:
        answer, model_used = await container.groq_client.chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        "Answer the follow-up question accurately using the verified visual "
                        "context below. Distinguish directly extracted OCR text or local "
                        "detections from prior AI interpretation. Do not guess unverified details."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{prompt_ctx}\n\nFollow-up question: {body.question}",
                },
            ],
            temperature=0.2,
            max_tokens=700,
        )
    except AIServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "item": item,
        "answer": answer,
        "used_vision_model": False,
        "model_used": model_used,
    }


@router.post("/memory/compare")
async def compare_visual_memory_items(
    body: VisualCompareRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Compare two visual session items (explicit permission required for cloud VLM)."""
    first = await container.visual_memory.get_item(body.primary_item_id)
    second = await container.visual_memory.get_item(body.secondary_item_id)
    if first is None or second is None:
        raise HTTPException(
            status_code=404,
            detail="One or both visual context items were not found or have expired/been deleted.",
        )

    bytes_a = container.visual_memory.get_source_image_bytes(first)
    bytes_b = container.visual_memory.get_source_image_bytes(second)
    if bytes_a and bytes_b:
        decision = container.permissions.evaluate(
            "image_analyze",
            RiskLevel.SENSITIVE,
            user_confirmed=body.user_confirmed,
        )
        if not decision.allowed:
            raise HTTPException(status_code=403, detail=decision.reason)
        out = await container.image_understanding.compare_bytes(
            bytes_a,
            bytes_b,
            question=body.question,
            primary_image_id=first["source_ref_id"] or None,
        )
        if not out.success:
            raise HTTPException(status_code=502, detail=out.error_message or "Comparison failed")
        return {
            "primary": first,
            "secondary": second,
            "answer": out.raw_answer,
            "model_used": out.model_used,
            "used_vision_model": True,
        }

    return {
        "primary": first,
        "secondary": second,
        "answer": (
            "[Primary Visual Metadata]\n"
            + container.visual_memory.format_for_prompt(first)
            + "\n\n[Secondary Visual Metadata]\n"
            + container.visual_memory.format_for_prompt(second)
        ),
        "model_used": "local_summary",
        "used_vision_model": False,
    }


@router.post("/memory/{item_id}/save")
async def save_visual_memory_to_long_term(
    item_id: str,
    body: VisualSaveMemoryRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Promote one temporary visual summary to permanent LongTermMemory after consent."""
    if not body.user_confirmed:
        raise HTTPException(
            status_code=403,
            detail=(
                "Explicit user confirmation is required before saving visual summaries "
                "to permanent long-term memory."
            ),
        )
    try:
        return await container.visual_memory.save_to_long_term_memory(
            item_id,
            user_confirmed=True,
            custom_note=body.custom_note,
            category=body.category,
        )
    except VisualMemoryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/memory/{item_id}")
async def delete_visual_memory_item(
    item_id: str, container: ContainerDep
) -> dict[str, object]:
    """Delete one temporary visual session item cleanly."""
    try:
        deleted = await container.visual_memory.delete_item(item_id)
    except VisualMemoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Visual context item not found.")
    return {"deleted": True, "id": item_id}


@router.delete("/memory")
async def clear_visual_memory_session(
    container: ContainerDep,
    conversation_id: str | None = Query(default=None),
) -> dict[str, object]:
    """Clear temporary visual session context without deleting permanent data."""
    cleared = await container.visual_memory.clear_session(conversation_id=conversation_id)
    return {"cleared": cleared}
