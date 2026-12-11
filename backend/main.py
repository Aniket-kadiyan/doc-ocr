"""
Local in-house OCR API — PaddleOCR + TrOCR (no cloud APIs).

Run: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
from enum import Enum
from functools import partial
from threading import Lock, Thread
from time import perf_counter
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from auth_routes import require_protected_request, router as auth_router
from auth_service import AuthenticatedSession
from cad_documents import CadDocumentError, convert_cad_to_dxf, convert_cad_to_pdf
from checksheet_converter import (
    ChecksheetConfigurationError,
    save_checksheet_template,
)
from checksheet_index import (
    ChecksheetIndexError,
    register_template_if_missing,
)
from checksheet_routes import router as checksheet_router
from checksheet_storage import initialize_checksheet_storage
from app_logging import (
    configure_logging,
    get_logger,
    log_context,
    request_id,
    safe_exception_details,
    shutdown_logging,
)
from client_diagnostics import ClientDiagnosticEvent, record_client_diagnostic
from config_env import get_bool, load_env_files, load_runtime_config
from cors_config import install_unrestricted_cors
from debug_dump import dump_status
from database import DatabaseManager
from demo_lock import DemoAccessWindow, DemoLockMiddleware
import callout_detector
from gdt_routes import router as gdt_router
from inference_gate import inference_priority
from ocr_capacity import build_ocr_capacity_status
from ocr_pipeline import get_pipeline
from page_layout import analyze_page_layout
from page_layout_cache import PageLayoutCache
import run_report
from scan_jobs import ProgressReporter, ScanJobManager, _ScanJobCancelled
from scan_timing import ScanSummary, write_summary
from source_images import SourceImageError, render_source_page
from text_layer_scan import scan_result_from_text_layer
from transport_security import resolve_transport_security
from yolo_scan import scan_with_detector

# Draw config from the project's root .env.local / .env (same file the frontend
# uses). Done before reading any OCR_* setting below.
load_env_files()
runtime_config = load_runtime_config()
model_scan_enabled = get_bool("OCR_MODEL_SCAN_ENABLED", default=True)
transport_security = resolve_transport_security(runtime_config)
log_path = configure_logging(runtime_config)
run_reports_dir = run_report.configure_run_reports(
    runtime_config.log_dir,
    keep=runtime_config.run_report_keep,
)
logger = get_logger("api")

app = FastAPI(
    title="Doc OCR Box — PaddleOCR + TrOCR",
    description="Self-hosted engineering drawing OCR",
    version="0.2.0",
)
demo_access_window = DemoAccessWindow(
    enabled=runtime_config.demo_lock_enabled,
    start_at=runtime_config.demo_start_at,
    duration_hours=runtime_config.demo_duration_hours,
)
# Install this before diagnostics and CORS. Those outer layers still attach
# request IDs, logs and browser CORS headers to a blocked response.
app.add_middleware(DemoLockMiddleware, access_window=demo_access_window)
app.state.demo_access_window = demo_access_window
auth_database_manager = (
    DatabaseManager(runtime_config.database_url)
    if runtime_config.database_url
    else None
)
app.state.auth_database_manager = auth_database_manager
app.state.auth_session_hours = runtime_config.auth_session_hours
# Secure cookies follow the transport that actually started, not merely the
# requested flag. A certificate failure therefore keeps HTTP fallback usable.
app.state.auth_cookie_secure = transport_security.active
app.include_router(auth_router)
protected_request = [Depends(require_protected_request)]
app.include_router(checksheet_router, dependencies=protected_request)
app.include_router(gdt_router, dependencies=protected_request)


@app.middleware("http")
async def request_diagnostics(request: Request, call_next):
    """Correlate each request without recording its query string or body."""

    correlation_id = request_id(request.headers.get("X-Request-ID"))
    started = perf_counter()
    client_ip = request.client.host if request.client else ""
    fields = {
        "request_id": correlation_id,
        "method": request.method,
        "path": request.url.path,
        "client_ip": client_ip,
    }
    with log_context(**fields):
        quiet_request = request.url.path == "/health" or (
            request.method == "GET"
            and request.url.path.startswith("/ocr/scan-jobs/")
        )
        logger.debug("HTTP request started", extra={"event": "request_started"})
        try:
            response = await call_next(request)
        except Exception as error:
            logger.error(
                "HTTP request failed",
                extra={
                    "event": "request_failed",
                    "status_code": 500,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    **safe_exception_details(error),
                },
            )
            raise
        response.headers["X-Request-ID"] = correlation_id
        completion_level = (
            logging.ERROR if response.status_code >= 500
            else logging.WARNING if response.status_code >= 400
            else logging.DEBUG if quiet_request
            else logging.INFO
        )
        logger.log(
            completion_level,
            "HTTP request completed",
            extra={
                "event": "request_completed",
                "status_code": response.status_code,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
        return response

# Scan workers prepare jobs independently from the model pool. Paddle calls
# still pass through the model-capacity gate, so extra workers cannot make one
# loaded bundle run unsafe concurrent inference calls.
scan_job_manager: ScanJobManager | None = None
_scan_job_manager_lock = Lock()
page_layout_cache = PageLayoutCache(max_entries=8)
MAX_EXISTING_VALUE_BOXES = 5000


def _get_scan_job_manager() -> ScanJobManager:
    global scan_job_manager
    if scan_job_manager is not None:
        return scan_job_manager
    with _scan_job_manager_lock:
        if scan_job_manager is None:
            get_pipeline()
            scan_job_manager = ScanJobManager(
                max_workers=runtime_config.ocr_scan_workers
            )
    return scan_job_manager

_raster_response_headers = [
    "X-Document-Page-Count",
    "X-Document-Page-Width",
    "X-Document-Page-Height",
    "X-Document-Format",
    "X-Cad-Content-Bounds",
    "X-Cad-Text-Height",
    "X-Request-ID",
]
install_unrestricted_cors(app, expose_headers=_raster_response_headers)


class DimensionType(str, Enum):
    diameter = "Diameter"
    radius = "Radius"
    angle = "Angle"
    tolerance = "Tolerance"
    linear = "Linear"
    note = "Note"
    unknown = "Unknown"


class ChecksheetTemplateRequest(BaseModel):
    """Inspection export and filename used to generate one template."""

    source_json: dict[str, Any]
    source_file_name: str = Field(min_length=1, max_length=255)


@app.post(
    "/diagnostics/client-events",
    status_code=204,
    dependencies=protected_request,
)
def client_diagnostic(event: ClientDiagnosticEvent) -> Response:
    """Persist allow-listed frontend failure metadata for local support."""

    record_client_diagnostic(event, get_logger("frontend"))
    return Response(status_code=204)


@app.post("/documents/raster-page", dependencies=protected_request)
async def raster_document_page(
    file: UploadFile = File(...),
    page: int = Form(1),
) -> Response:
    """Return one PNG page from a validated PNG, JPEG, or TIFF drawing.

    PNG and JPEG normally decode in the browser. The same endpoint supports
    them as a validated fallback, while TIFF always uses this route so that
    multi-page drawings work consistently in Chromium-based browsers.
    """

    data = await file.read()
    try:
        rendered = await run_in_threadpool(
            render_source_page,
            data,
            page=page,
            filename=file.filename or "",
            content_type=file.content_type or "",
        )
    except SourceImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return Response(
        content=rendered.png,
        media_type="image/png",
        headers={
            "X-Document-Page-Count": str(rendered.page_count),
            "X-Document-Page-Width": str(rendered.width),
            "X-Document-Page-Height": str(rendered.height),
            "X-Document-Format": rendered.format,
        },
    )


@app.post("/documents/cad-to-pdf", dependencies=protected_request)
async def cad_document_to_pdf(file: UploadFile = File(...)) -> Response:
    """Convert a validated DWG or DXF drawing to a vector PDF."""

    max_bytes = runtime_config.cad_max_document_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                "The CAD file is larger than the "
                f"{runtime_config.cad_max_document_mb} MB limit"
            ),
        )

    converter_path = (
        str(runtime_config.dwg_converter_path)
        if runtime_config.dwg_converter_path is not None
        else None
    )
    try:
        pdf, page_count = await run_in_threadpool(
            convert_cad_to_pdf,
            data,
            file.filename or "",
            max_bytes=max_bytes,
            timeout_seconds=runtime_config.cad_convert_timeout_seconds,
            converter_path=converter_path,
        )
    except CadDocumentError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"X-Document-Page-Count": str(page_count)},
    )


@app.post("/documents/cad-to-dxf", dependencies=protected_request)
async def cad_document_to_dxf(file: UploadFile = File(...)) -> Response:
    """Return a DWG or DXF drawing as UTF-8 DXF for the browser's CAD viewer."""

    max_bytes = runtime_config.cad_max_document_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                "The CAD file is larger than the "
                f"{runtime_config.cad_max_document_mb} MB limit"
            ),
        )

    converter_path = (
        str(runtime_config.dwg_converter_path)
        if runtime_config.dwg_converter_path is not None
        else None
    )
    try:
        drawing = await run_in_threadpool(
            convert_cad_to_dxf,
            data,
            file.filename or "",
            max_bytes=max_bytes,
            timeout_seconds=runtime_config.cad_convert_timeout_seconds,
            converter_path=converter_path,
        )
    except CadDocumentError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    headers = {}
    if drawing.content_bounds:
        headers["X-Cad-Content-Bounds"] = ",".join(repr(v) for v in drawing.content_bounds)
    if drawing.text_height:
        headers["X-Cad-Text-Height"] = repr(drawing.text_height)
    return Response(content=drawing.dxf, media_type="image/vnd.dxf", headers=headers)


def classify_dimension(text: str) -> DimensionType:
    t = text.strip()
    if re.search(r"[Øø]", t):
        return DimensionType.diameter
    if re.search(r"\bR\d", t) or re.match(r"^R[\d.]", t):
        return DimensionType.radius
    if re.search(r"°|['\"]", t) and re.search(r"\d", t):
        return DimensionType.angle
    if "±" in t:
        return DimensionType.tolerance
    if re.match(r"^\d+(\.\d+)?", t):
        return DimensionType.linear
    if t:
        return DimensionType.note
    return DimensionType.unknown


def _warm_callout_detector() -> None:
    try:
        if callout_detector.available():
            callout_detector.warm()
        else:
            logger.warning(
                "Callout model or runtime missing; using classic OCR",
                extra={"event": "callout_detector_unavailable"},
            )
    except Exception as error:
        logger.warning(
            "Callout model could not load; using classic OCR",
            extra={"event": "callout_detector_load_failed", **safe_exception_details(error)},
        )


@app.on_event("startup")
def startup() -> None:
    configure_logging(runtime_config)
    logger.info(
        "QTracX backend starting",
        extra={
            "event": "backend_starting",
            "details": {
                **runtime_config.public_summary(),
                "log_file": str(log_path),
                "run_reports_dir": str(run_reports_dir),
            },
        },
    )
    if runtime_config.demo_lock_enabled:
        demo_status = demo_access_window.snapshot()
        logger.warning(
            f"QTracX demo access is {demo_status['state']}",
            extra={"event": "demo_lock_status", "details": demo_status},
        )
    if transport_security.requested and not transport_security.active:
        logger.warning(
            "HTTPS was requested but is unavailable; using HTTP",
            extra={
                "event": "https_fallback_to_http",
                "details": transport_security.public_summary(),
            },
        )
    else:
        logger.info(
            f"QTracX backend transport is {transport_security.scheme.upper()}",
            extra={
                "event": "transport_selected",
                "details": transport_security.public_summary(),
            },
        )
    initialize_checksheet_storage()
    if model_scan_enabled:
        # Unsealing the model and building its session costs the first scan
        # about half a second; pay it before anyone is waiting.
        Thread(target=_warm_callout_detector, name="callout-detector-warm", daemon=True).start()
    pipeline = get_pipeline()
    manager = _get_scan_job_manager()
    capacity = build_ocr_capacity_status(
        pipeline.status,
        manager.capacity_status(),
        pipeline.inference_gate.status(),
    )
    logger.info(
        "OCR capacity detected",
        extra={"event": "ocr_capacity_detected", "details": capacity},
    )
    st = dump_status()
    if st["enabled"]:
        logger.warning(
            "OCR debug dump is enabled",
            extra={"event": "debug_dump_enabled", "details": {"root": st["root"]}},
        )
    else:
        logger.info("OCR debug dump is disabled", extra={"event": "debug_dump_disabled"})
    logger.info("QTracX backend ready", extra={"event": "backend_ready"})


@app.on_event("shutdown")
def shutdown() -> None:
    logger.info("QTracX backend stopping", extra={"event": "backend_stopping"})
    if scan_job_manager is not None:
        scan_job_manager.shutdown(wait=False)
    if auth_database_manager is not None:
        auth_database_manager.dispose()
    logger.info("QTracX backend stopped", extra={"event": "backend_stopped"})
    shutdown_logging()


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = get_pipeline()
    manager = _get_scan_job_manager()
    capacity = build_ocr_capacity_status(
        pipeline.status,
        manager.capacity_status(),
        pipeline.inference_gate.status(),
    )
    return {
        "status": "ok",
        **pipeline.status,
        "transport": transport_security.public_summary(),
        "cors": {
            "policy": "allow_all_origins",
            "credentials": True,
        },
        "ocr_capacity": capacity,
        "model_scan": {
            "enabled": model_scan_enabled,
            "ready": model_scan_enabled and callout_detector.ready(),
        },
        "authentication": {
            "configured": auth_database_manager is not None,
        },
        "demo": demo_access_window.snapshot(),
        "debug_dump": dump_status(),
        "run_reports": run_report.report_status(),
    }


@app.post("/checksheet/templates", dependencies=protected_request)
def create_checksheet_template(
    request: ChecksheetTemplateRequest,
) -> dict[str, Any]:
    """Convert an inspection export and create/replace its template JSON.

    The destination is deliberately read only from CHECKSHEET_TEMPLATE_DIR on
    the backend.  A browser request cannot choose an arbitrary filesystem path.
    """
    try:
        saved = save_checksheet_template(
            source_json=request.source_json,
            source_file_name=request.source_file_name,
            overwrite=True,
        )

        # index.json is located beside the generated template files.
        index_path = saved.path.parent / "index.json"

        try:
            # Always call the idempotent registration function. It returns
            # False without rewriting index.json when the entry already exists.
            index_updated = register_template_if_missing(
                index_path=index_path,
                template_id=saved.template["template_id"],
                file_name=saved.path.name,
                template_name=saved.template["template_name"]["en"],
                users=("admin_m",),
            )
        except (ChecksheetIndexError, OSError) as exc:
            # The template has already been saved. Retrying the request is safe:
            # the helper will not create duplicate index entries.
            raise HTTPException(
                status_code=500,
                detail=(
                    "The template file was saved, but index.json could not "
                    f"be updated: {exc}"
                ),
            ) from exc

    except ChecksheetConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        # Preserve the OS message because permission and invalid-path errors are
        # important diagnostics for an on-premises Windows deployment.
        raise HTTPException(
            status_code=500,
            detail=f"Could not save checksheet template: {exc}",
        ) from exc

    return {
            "template_id": saved.template["template_id"],
            "template_name": saved.template["template_name"]["en"],
            "file_name": saved.path.name,
            "row_count": max(len(saved.template["items"]) - 1, 0),
            "replaced": saved.replaced,
            "index_updated": index_updated,
        }


def _frame_for_drawn_box(
    frames: list[dict[str, Any]], box: tuple[float, float, float, float]
) -> dict[str, Any] | None:
    """The surely read frame the drawn ``box`` (x, y, w, h) was drawn around.

    A frame counts when its centre is inside the box or the box's centre is
    inside it (a box drawn tighter than the frame); with neighbours in the
    surroundings too (stacked frames), the one sharing most area wins.
    """
    bx, by, bw, bh = box
    best, best_area = None, 0.0
    for frame in frames:
        if frame.get("needs_review"):
            continue
        f = frame["bbox"]
        fx, fy, fw, fh = f["x"], f["y"], f["width"], f["height"]
        centre_in_box = bx <= fx + fw / 2 <= bx + bw and by <= fy + fh / 2 <= by + bh
        box_in_frame = fx <= bx + bw / 2 <= fx + fw and fy <= by + bh / 2 <= fy + fh
        if not (centre_in_box or box_in_frame):
            continue
        area = max(0.0, min(bx + bw, fx + fw) - max(bx, fx)) * max(
            0.0, min(by + bh, fy + fh) - max(by, fy)
        )
        if area > best_area:
            best, best_area = frame, area
    return best


@app.post("/ocr/recognize", dependencies=protected_request)
async def recognize_region(
    file: UploadFile = File(...),
    context: UploadFile | None = File(
        None,
        description=(
            "The same crop with the page in its padding instead of white. "
            "Given one, a feature control frame around drawn_box is read from "
            "it and replaces the text read: OCR has no ◎ and reads it as 0."
        ),
    ),
    drawn_box: str | None = Form(None, description="x,y,w,h of the drawn box in crop pixels"),
    debug_dump: bool = Query(
        False,
        description="Write pipeline steps to backend/debug_output/",
    ),
    debug_dump_force: bool = Query(
        False,
        description="Re-dump even if this crop was saved before (.done)",
    ),
    x_debug_dump: str | None = Header(None, alias="X-Debug-Dump"),
    x_debug_dump_force: str | None = Header(None, alias="X-Debug-Dump-Force"),
    gdt: bool = Query(
        False,
        description=(
            "Also run GD&T symbol recognition over this region and return it "
            "under a 'gdt' key. Off by default so the existing response and "
            "the existing cost are unchanged."
        ),
    ),
) -> dict[str, Any]:
    """PaddleOCR primary; TrOCR when confidence < 95%."""
    raw = await file.read()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    pipeline = get_pipeline()
    truthy = {"1", "true", "yes", "on"}
    req_dump = debug_dump or (x_debug_dump or "").strip().lower() in truthy
    req_force = debug_dump_force or (x_debug_dump_force or "").strip().lower() in truthy
    result = await run_in_threadpool(
        partial(
            pipeline.recognize,
            image,
            image_bytes=raw,
            debug_dump=req_dump,
            debug_dump_force=req_force,
            read_lines=True,
        )
    )
    dim_type = result.get("type") or classify_dimension(result["text"]).value

    response: dict[str, Any] = {
        **result,
        "type": dim_type if isinstance(dim_type, str) else dim_type.value,
    }

    if context is not None and drawn_box:
        frame = None
        try:
            x, y, width, height = (float(value) for value in drawn_box.split(","))
            box = (x, y, width, height)
            if all(math.isfinite(value) for value in box) and width > 0 and height > 0:
                surroundings = Image.open(io.BytesIO(await context.read())).convert("RGB")
                frames = await run_in_threadpool(pipeline._frame_regions, surroundings)
                frame = _frame_for_drawn_box(frames, box)
        except (ValueError, OSError, Image.DecompressionBombError):
            pass
        if frame is not None:
            response.update(
                {
                    key: frame[key]
                    for key in ("text", "type", "category", "subtype", "label", "confidence", "orientation", "rotation")
                    if key in frame
                }
            )
            response.update(
                engine="gdt_frame",
                needs_review=False,
                text_bbox=frame["bbox"],
                symbols_detected={},
            )

    # Additive: present only when asked for. A failure here degrades this one
    # key to an error record and leaves the OCR result intact, because an
    # operator mid-inspection needs the value they drew a box around even when
    # symbol recognition cannot run.
    if gdt:
        try:
            import gdt_pipeline
            from gdt_routes import _ocr_hook

            page_result = await run_in_threadpool(
                gdt_pipeline.analyze_page,
                image,
                ocr_fn=_ocr_hook(),
                source="ocr/recognize",
            )
            response["gdt"] = page_result.to_dict()
        except Exception as exc:  # noqa: BLE001
            response["gdt"] = {
                "error": f"{type(exc).__name__}: {exc}",
                "frames": [],
                "symbols": [],
            }

    return response


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(default_factory=list, max_length=500)


@app.post("/ocr/classify", dependencies=protected_request)
async def classify_values(request: ClassifyRequest) -> dict[str, Any]:
    """
    The rule engine's category, subtype and balloon label for typed text.

    A value the user types or corrects never went through recognition, so
    nothing had applied the labelling rules to it: manual balloons and
    accepted review items were saved with no label at all. This is the same
    ``classify_feature`` every scan route uses, so a value is labelled the
    same way however it was entered. One result per text, in order.
    """
    from feature_classifier import classify_feature

    results = []
    for text in request.texts:
        feature = classify_feature(text or "")
        results.append(
            {
                "text": text,
                "category": feature.category,
                "subtype": feature.subtype,
                "label": feature.label,
            }
        )
    return {"results": results}


@app.post("/ocr/segment", dependencies=protected_request)
async def segment_region(
    file: UploadFile = File(...),
    debug_dump: bool = Query(
        False,
        description="Write pipeline steps to backend/debug_output/",
    ),
    debug_dump_force: bool = Query(
        False,
        description="Re-dump even if a sub-crop was saved before (.done)",
    ),
    x_debug_dump: str | None = Header(None, alias="X-Debug-Dump"),
    x_debug_dump_force: str | None = Header(None, alias="X-Debug-Dump-Force"),
    keywords: str = Form(
        "",
        description=(
            "Comma-separated title-block labels to look for "
            "(the client's 'Keywords to look for' setting), e.g. 'DWG,REV'"
        ),
    ),
) -> dict[str, Any]:
    """Auto-segment a multi-value selection into per-dimension OCR results."""
    raw = await file.read()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    pipeline = get_pipeline()
    truthy = {"1", "true", "yes", "on"}
    req_dump = debug_dump or (x_debug_dump or "").strip().lower() in truthy
    req_force = debug_dump_force or (x_debug_dump_force or "").strip().lower() in truthy

    title_keywords = [k.strip() for k in keywords.split(",") if k.strip()]

    seg = await run_in_threadpool(
        partial(
            pipeline.segment,
            image,
            debug_dump=req_dump,
            debug_dump_force=req_force,
            title_keywords=title_keywords,
        )
    )

    return _serialize_segment_result(seg)


def _check_rule_labels(
    regions: list[dict[str, Any]],
    review_candidates: list[dict[str, Any]],
    candidate_outcomes: list[dict[str, Any]],
    *,
    stage: str,
) -> dict[str, int]:
    """
    Every value leaving the API carries the labelling rules' label.

    The rules label every value with text, so a region that arrives here
    without one came through a path that skipped them — the whole-page route
    did, for every value it read. It is labelled here from the same rules
    rather than published blank, and counted and logged, so a path that
    skips the rules shows up instead of passing silently. Logs counts and
    the route only, never document text.
    """
    from feature_classifier import apply_rule_labels

    counts = {"values": 0, "labelled": 0, "filled_by_check": 0}
    for items in (regions, review_candidates, candidate_outcomes):
        for item in items:
            if not str(item.get("text") or "").strip():
                continue
            counts["values"] += 1
            if apply_rule_labels(item):
                counts["filled_by_check"] += 1
            if str(item.get("label") or "").strip():
                counts["labelled"] += 1
    if counts["filled_by_check"]:
        logger.warning(
            "label completeness: %d of %d values reached the API without a rule label (route=%s)",
            counts["filled_by_check"],
            counts["values"],
            stage,
        )
    return counts


def _serialize_segment_result(seg: dict[str, Any]) -> dict[str, Any]:
    """Apply the API's dimension classification to one complete scan result."""

    def serialize_regions(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for r in items:
            text = str(r.get("text") or "")
            dim_type = r.get("type") or classify_dimension(text).value
            serialized.append(
                {
                    **r,
                    "text": text,
                    "type": (
                        dim_type if isinstance(dim_type, str) else dim_type.value
                    ),
                }
            )
        return serialized

    regions = serialize_regions(list(seg.get("regions", [])))
    review_candidates = serialize_regions(
        list(seg.get("review_candidates", []))
    )
    candidate_outcomes = [dict(o) for o in seg.get("candidate_outcomes", [])]
    label_completeness = _check_rule_labels(
        regions, review_candidates, candidate_outcomes,
        stage=str(seg.get("coordinate_space", "scope")),
    )

    detected_count = max(0, int(seg.get("detected_count", len(regions))))
    recognized_count = max(
        0,
        min(
            detected_count,
            int(
                seg.get(
                    "recognized_count",
                    sum(
                        1
                        for region in regions
                        if region.get(
                            "recognized", bool(region["text"].strip())
                        )
                    ),
                )
            ),
        ),
    )
    # Older results could reduce detected_count during final deduplication while
    # retaining a pre-deduplication recognized_count. Derive this invariant
    # instead of trusting a separately accumulated, possibly negative value.
    unread_count = detected_count - recognized_count
    eligible_count = max(0, int(seg.get("eligible_count", len(regions))))
    excluded_count = max(
        0,
        int(
            seg.get(
                "excluded_count", max(0, recognized_count - eligible_count)
            )
        ),
    )
    review_count = max(
        0, int(seg.get("review_count", len(review_candidates)))
    )
    filter_rule_counts = {
        str(name): int(count)
        for name, count in dict(seg.get("filter_rule_counts", {})).items()
    }
    return {
        "count": len(regions),
        "detected_count": detected_count,
        "recognized_count": recognized_count,
        "eligible_count": eligible_count,
        "excluded_count": excluded_count,
        "review_count": review_count,
        "unread_count": unread_count,
        "skipped_existing_count": int(seg.get("skipped_existing_count", 0)),
        "filter_rule_counts": filter_rule_counts,
        "coordinate_space": str(seg.get("coordinate_space", "scope")),
        "regions": regions,
        "review_candidates": review_candidates,
        "candidate_outcomes": candidate_outcomes,
        "label_completeness": label_completeness,
    }


def _parse_existing_value_boxes(payload: str) -> list[dict[str, float]]:
    """Validate saved balloon geometry supplied for pre-OCR exclusion."""

    try:
        decoded = json.loads(payload or "[]")
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="existing_value_boxes must be valid JSON",
        ) from exc
    if not isinstance(decoded, list):
        raise HTTPException(
            status_code=422,
            detail="existing_value_boxes must be a JSON array",
        )
    if len(decoded) > MAX_EXISTING_VALUE_BOXES:
        raise HTTPException(
            status_code=422,
            detail=f"At most {MAX_EXISTING_VALUE_BOXES} existing boxes are allowed",
        )

    boxes: list[dict[str, float]] = []
    for item in decoded:
        if not isinstance(item, dict):
            raise HTTPException(
                status_code=422,
                detail="Each existing value box must be an object",
            )
        try:
            box = {
                key: float(item[key])
                for key in ("x", "y", "width", "height")
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail="Each existing value box needs numeric x, y, width, and height",
            ) from exc
        if not all(math.isfinite(value) for value in box.values()):
            raise HTTPException(
                status_code=422,
                detail="Existing value box coordinates must be finite",
            )
        if box["width"] <= 0 or box["height"] <= 0:
            raise HTTPException(
                status_code=422,
                detail="Existing value box dimensions must be positive",
            )
        boxes.append(box)
    return boxes


@app.post(
    "/ocr/scan-jobs",
    status_code=202,
)
async def create_scan_job(
    file: UploadFile = File(...),
    source_pdf: UploadFile | None = File(
        None,
        description=(
            "Optional original PDF. Its native text is the primary pass before "
            "the uploaded page image is sent through OCR."
        ),
    ),
    pdf_render_scale: float = Form(
        1.5,
        description="Pixel scale used by the uploaded PDF page image",
    ),
    scope_kind: str = Form("section"),
    page: int = Form(1),
    scope_x: float = Form(0),
    scope_y: float = Form(0),
    scope_width: float = Form(...),
    scope_height: float = Form(...),
    existing_value_boxes: str = Form("[]"),
    hidden_value_boxes: str = Form("[]"),
    gdt: bool = Form(
        True,
        description="Read feature control frames during this scan",
    ),
    slanted: bool = Form(
        True,
        description="Read dimensions drawn along angled leaders",
    ),
    european_decimals: bool = Form(
        False,
        description='Read a comma between digits as the decimal point ("23,50")',
    ),
    debug_dump: bool = Query(
        False,
        description="Write pipeline steps to backend/debug_output/",
    ),
    debug_dump_force: bool = Query(
        False,
        description="Re-dump even if a sub-crop was saved before (.done)",
    ),
    x_debug_dump: str | None = Header(None, alias="X-Debug-Dump"),
    x_debug_dump_force: str | None = Header(None, alias="X-Debug-Dump-Force"),
    authenticated: AuthenticatedSession = Depends(require_protected_request),
) -> dict[str, Any]:
    """Queue an atomic section or whole-page scan and return its job id."""
    if scope_kind not in {"section", "page"}:
        raise HTTPException(status_code=422, detail="Invalid scan scope")
    if page < 1 or scope_width <= 0 or scope_height <= 0:
        raise HTTPException(status_code=422, detail="Invalid scan page or bounds")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=422, detail="The scan image is empty")
    source_pdf_data = await source_pdf.read() if source_pdf is not None else None
    if source_pdf_data is not None and not source_pdf_data:
        source_pdf_data = None
    if source_pdf_data is not None and not 0.1 <= pdf_render_scale <= 20:
        raise HTTPException(status_code=422, detail="pdf_render_scale is out of range")
    saved_value_boxes = _parse_existing_value_boxes(existing_value_boxes)
    hidden_boxes = _parse_existing_value_boxes(hidden_value_boxes)

    truthy = {"1", "true", "yes", "on"}
    req_dump = debug_dump or (x_debug_dump or "").strip().lower() in truthy
    req_force = (
        debug_dump_force
        or (x_debug_dump_force or "").strip().lower() in truthy
    )
    fingerprint = hashlib.sha256(raw).hexdigest()
    scope_bbox = {
        "x": scope_x,
        "y": scope_y,
        "width": scope_width,
        "height": scope_height,
    }

    def run_scan(report_progress: ProgressReporter) -> dict[str, Any]:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if (
            scope_x >= image.width
            or scope_y >= image.height
            or scope_x + scope_width <= 0
            or scope_y + scope_height <= 0
        ):
            raise ValueError("The scan scope does not intersect the uploaded page")

        # A vector PDF's native text is exact and remains the primary pass.
        # It lives inside this authenticated job rather than in a separate
        # synchronous request because Chitra's enhanced pass may use Paddle
        # for drawn GD&T glyphs and text embedded in page images. Any such
        # work now inherits background priority, model-pool capacity, queue
        # position, cancellation, and per-user ownership from this job.
        if source_pdf_data is not None:
            run_report.scan_route("PDF text layer")
            report_progress(
                stage="text-layer",
                message="Reading the drawing PDF's native text",
                percent=2,
                completed=0,
                total=1,
                operation_label="PDF text-layer primary pass",
            )
            try:
                from pdf_text_layer import text_layer_regions

                text_result = text_layer_regions(
                    source_pdf_data,
                    page - 1,
                    dpi=72.0 * pdf_render_scale,
                    read_frames=gdt,
                )
            except _ScanJobCancelled:
                raise
            except Exception as error:  # damaged PDF falls back to page OCR
                logger.warning(
                    "PDF text-layer primary pass failed; falling back to OCR",
                    extra={
                        "event": "pdf_text_layer_fallback",
                        **safe_exception_details(error),
                    },
                )
            else:
                if text_result.get("usable"):
                    seg = scan_result_from_text_layer(
                        text_result,
                        scope_kind=scope_kind,
                        scope=scope_bbox,
                    )
                    report_progress(
                        stage="finalizing",
                        message=(
                            f"Prepared {seg['eligible_count']} native PDF values; "
                            f"kept {seg['review_count']} for review and "
                            f"{seg['excluded_count']} as Other"
                        ),
                        percent=99,
                        completed=int(seg["detected_count"]),
                        total=int(seg["detected_count"]),
                        candidate_count=int(seg["eligible_count"]),
                        operation_label="PDF text-layer scan complete",
                    )
                    return _serialize_segment_result(seg)
                report_progress(
                    stage="text-layer",
                    message="No usable native PDF text; continuing with OCR",
                    percent=4,
                    completed=1,
                    total=1,
                    operation_label="PDF text-layer fallback",
                )

        # Native PDF text has priority. Classic OCR handles debug dumps and
        # uses the slanted setting for its angled-callout recovery pass.
        used_yolo = False
        if (
            model_scan_enabled
            and not (req_dump or req_force)
            and not dump_status()["force"]
            and callout_detector.available()
        ):
            used_yolo = True
            run_report.scan_route("YOLO + PaddleOCR")
            detail_image = None
            if (
                source_pdf_data is not None
                and pdf_render_scale < callout_detector.TRAINING_DPI / 72.0
            ):
                try:
                    with run_report.trace_span("YOLO detail render"):
                        detail_image = callout_detector.render_pdf_page(
                            source_pdf_data, page - 1
                        )
                except Exception as error:  # damaged PDF: detect on the upload
                    logger.warning(
                        "Detail render for the callout detector failed",
                        extra={
                            "event": "callout_detail_render_failed",
                            **safe_exception_details(error),
                        },
                    )

            # A section is detected on its own render, from the PDF where
            # there is one so the zoomed strokes are sharp.
            def render_region(
                box: tuple[float, float, float, float], zoom: float
            ) -> Image.Image:
                x, y, w, h = box
                if source_pdf_data is not None:
                    try:
                        return callout_detector.render_pdf_region(
                            source_pdf_data,
                            page - 1,
                            tuple(v / pdf_render_scale for v in box),
                            pdf_render_scale * zoom,
                        )
                    except Exception as error:  # damaged PDF: zoom the upload
                        logger.warning(
                            "Section render for the callout detector failed",
                            extra={
                                "event": "callout_section_render_failed",
                                **safe_exception_details(error),
                            },
                        )
                crop = image.crop((round(x), round(y), round(x + w), round(y + h)))
                return crop.resize(
                    (max(round(crop.width * zoom), 1), max(round(crop.height * zoom), 1)),
                    Image.LANCZOS,
                )

            # Layout analysis runs concurrently with model detection.
            def build_layout() -> Any:
                return page_layout_cache.get_or_create(
                    fingerprint,
                    lambda: analyze_page_layout(image),
                )[0]

            try:
                seg = scan_with_detector(
                    get_pipeline(),
                    image,
                    layout=build_layout,
                    scope_bbox=scope_bbox if scope_kind == "section" else None,
                    existing_value_boxes=saved_value_boxes,
                    hidden_value_boxes=hidden_boxes,
                    read_frames=gdt,
                    european_decimals=european_decimals,
                    progress_callback=report_progress,
                    check_cancelled=lambda: report_progress(check_only=True),
                    detail_image=detail_image,
                    render_region=render_region,
                )
            except _ScanJobCancelled:
                raise
            except Exception as error:
                logger.warning(
                    "Model scan failed; falling back to classic OCR",
                    extra={"event": "callout_detector_scan_failed", **safe_exception_details(error)},
                )
            else:
                logger.info("Model scan complete", extra={"event": "callout_detector_scan_complete"})
                return _serialize_segment_result(seg)
        run_report.scan_route(
            "Classic PaddleOCR (YOLO fallback)" if used_yolo else "Classic PaddleOCR"
        )
        report_progress(
            stage="layout",
            message="Analysing page tables and processing panels",
            percent=2,
            completed=0,
            total=1,
            operation_label="Page layout analysis",
        )
        layout, cache_hit = page_layout_cache.get_or_create(
            fingerprint,
            lambda: analyze_page_layout(image),
        )
        initial_overlay = layout.overlay(scope_kind=scope_kind)
        report_progress(
            stage="layout",
            message=(
                f"{'Reused' if cache_hit else 'Prepared'} page layout: "
                f"{len(layout.table_masks)} table masks and "
                f"{len(layout.panels)} adaptive panels"
            ),
            percent=8,
            completed=1,
            total=1,
            tile_total=len(layout.panels) if scope_kind == "page" else 0,
            operation_label=(
                "Cached page layout" if cache_hit else "Page layout ready"
            ),
            overlay=initial_overlay,
        )

        pipeline = get_pipeline()
        seg = pipeline.segment_page(
            image,
            layout=layout,
            debug_dump=req_dump,
            debug_dump_force=req_force,
            progress_callback=report_progress,
            existing_value_boxes=saved_value_boxes,
            read_frames=gdt,
            read_slanted=slanted,
            scope_bbox=scope_bbox if scope_kind == "section" else None,
        )
        seg["coordinate_space"] = "page"
        return _serialize_segment_result(seg)

    def run_background_scan(
        report_progress: ProgressReporter,
    ) -> dict[str, Any]:
        with inference_priority("background"):
            return run_scan(report_progress)

    return _get_scan_job_manager().submit(
        run_background_scan,
        owner_id=authenticated.user.id,
        metadata={
            "scope_kind": scope_kind,
            "gdt": gdt,
            "slanted": slanted,
            "european_decimals": european_decimals,
            "page": page,
            "scope_bbox": scope_bbox,
            # Liveness thresholds scale with the actual selected drawing area.
            # This is telemetry only; it does not impose a scan timeout.
            "scope_pixel_area": scope_width * scope_height,
            # This is not a resume checkpoint yet. It gives the future
            # stop/resume design a stable identity for the complete page.
            "page_fingerprint": fingerprint,
            "existing_value_box_count": len(saved_value_boxes),
            "pdf_text_layer_requested": source_pdf_data is not None,
        },
    )


@app.get("/ocr/scan-jobs/{job_id}")
def get_scan_job(
    job_id: str,
    authenticated: AuthenticatedSession = Depends(require_protected_request),
) -> dict[str, Any]:
    """Poll genuine scan progress; candidates appear only after success."""
    job = _get_scan_job_manager().get(
        job_id,
        owner_id=authenticated.user.id,
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found")
    return job


@app.post("/ocr/scan-timing", status_code=204)
def publish_scan_timing(
    summary: ScanSummary,
    authenticated: AuthenticatedSession = Depends(require_protected_request),
) -> Response:
    manager = _get_scan_job_manager()
    jobs = []
    for job_id in dict.fromkeys(summary.job_ids):
        result = manager.timing_report(str(job_id), authenticated.user.id)
        if result is None:
            raise HTTPException(status_code=404, detail="Scan job not found")
        report, details = result
        metrics = report.timing_snapshot() if report else {"route": "Queued", "wall_ms": None}
        jobs.append({**details, **metrics})
    write_summary(summary, jobs)
    return Response(status_code=204)


@app.post(
    "/ocr/scan-jobs/{job_id}/cancel",
)
def cancel_scan_job(
    job_id: str,
    authenticated: AuthenticatedSession = Depends(require_protected_request),
) -> dict[str, Any]:
    """Stop a scan cooperatively without publishing partial results."""

    job = _get_scan_job_manager().cancel(
        job_id,
        owner_id=authenticated.user.id,
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Scan job not found")
    return job


@app.post("/ocr/reference-points", dependencies=protected_request)
async def read_reference_points(
    file: UploadFile = File(..., description="The whole rendered sheet"),
    display_scale: float = Form(
        1.0,
        description=(
            "Submitted pixels per annotation pixel, so geometry comes back "
            "in the coordinates the drawing's annotations already use"
        ),
    ),
) -> dict[str, Any]:
    """
    Read the sheet's coordinate reference table and locate its point names.

    Separate from /ocr/scan-jobs because nothing here is a dimension: the
    result is one table of named points plus every place those names are
    printed in the views, and the page scanner masks ruled tables out before
    it starts.

    Submit the sheet at the highest resolution available. The point names are
    printed at note size, and recall on the benchmark drawing went from 10 of
    17 markers at 576dpi to 16 of 17 at 720dpi with no false positives at
    either.
    """

    scale = display_scale if display_scale > 0 else 1.0
    raw = await file.read()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    # Off the event loop. This is tens of seconds of blocking CPU on a sheet
    # rendered for point names, and run inline it stops the server answering
    # anything — including the progress polls of the scan that just finished
    # and asked for this, which then looks like the app has hung.
    result = await run_in_threadpool(get_pipeline().reference_points, image)

    def box(layout: Any) -> dict[str, float]:
        return {
            "x": round(layout.x / scale, 1),
            "y": round(layout.y / scale, 1),
            "width": round(layout.width / scale, 1),
            "height": round(layout.height / scale, 1),
        }

    table = result["table"]
    if table is None:
        return {
            "found": False,
            "tableCount": result["table_count"],
            "table": None,
            "unmatchedSymbols": [],
        }

    markers_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for marker in result["markers"]:
        markers_by_symbol.setdefault(marker.symbol, []).append(
            {
                "bbox": box(marker.bbox),
                "score": marker.score,
                "margin": marker.margin,
            }
        )

    points = [
        {
            "symbol": point.symbol,
            "coordinates": [
                {"axis": axis, "value": value}
                for axis, value in point.coordinates
            ],
            "nameBox": box(point.name_box),
            "rowBox": box(point.row_box),
            "markers": markers_by_symbol.get(point.symbol, []),
        }
        for point in table.points
    ]
    return {
        "found": True,
        "tableCount": result["table_count"],
        "table": {
            "bbox": box(table.bbox),
            "headerBox": box(table.header_box),
            "axes": list(table.axes),
            "nameHeader": table.name_header,
            "points": points,
        },
        # Named in the table but never found in the views. Surfaced rather
        # than hidden: the row is still worth showing, and a blank marker
        # count is the only honest way to say the callout was not located.
        "unmatchedSymbols": [
            point["symbol"] for point in points if not point["markers"]
        ],
    }


@app.post("/ocr/text-layer", dependencies=protected_request)
async def read_pdf_text_layer(
    file: UploadFile = File(..., description="The drawing PDF itself"),
    page: int = Form(1, description="1-based page number"),
    render_scale: float = Form(
        1.5,
        description=(
            "The client's PDF raster scale, so boxes come back in the same "
            "pixels its annotations already use"
        ),
    ),
    gdt: bool = Form(True, description="Read feature control frames"),
) -> dict[str, Any]:
    """
    Read one page's callouts from the PDF's own text layer.

    A vector drawing already carries every value as text with exact glyph
    boxes, so this returns them with no OCR at all — perfectly accurate and
    about three orders of magnitude faster. ``usable`` is False for a raster
    scan, which is the signal to run the ordinary scan instead.
    """
    from pdf_text_layer import text_layer_regions

    if page < 1:
        raise HTTPException(status_code=400, detail="page must be 1 or greater")
    if not 0.1 <= render_scale <= 20:
        raise HTTPException(status_code=400, detail="render_scale is out of range")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")

    try:
        result = await run_in_threadpool(
            partial(
                text_layer_regions,
                data,
                page - 1,
                dpi=72.0 * render_scale,
                read_frames=gdt,
            )
        )
    except IndexError:
        raise HTTPException(status_code=400, detail="That page is not in the PDF")
    except Exception as error:  # a damaged or non-PDF upload
        raise HTTPException(
            status_code=400, detail=f"Could not read the PDF text layer: {error}"
        )

    width, height = result["page_size"]
    serialized = _serialize_segment_result(
        scan_result_from_text_layer(
            result,
            scope_kind="page",
            scope={"x": 0, "y": 0, "width": width, "height": height},
        )
    )
    return {
        **serialized,
        "usable": result["usable"],
        "page_width": width,
        "page_height": height,
        "fonts": result["fonts"],
        # Prose the page carries that is not a note (view labels, table and
        # title-block text), with the reason, so nothing read is unaccounted.
        "text_blocks": result.get("text_blocks", []),
    }


@app.post("/ocr/title-fields", dependencies=protected_request)
async def read_title_fields(
    file: UploadFile = File(...),
    keywords: str = Form(
        "",
        description="Comma-separated title-block labels, e.g. 'DWG,REV'",
    ),
    source_pdf: UploadFile | None = File(None),
    page: int = Form(1, ge=1),
    pdf_render_scale: float = Form(1.5),
    timing_job_id: str = Form(""),
    authenticated: AuthenticatedSession = Depends(require_protected_request),
) -> dict[str, Any]:
    """
    Read the title block of a WHOLE sheet for the configured keywords.

    Separate from /ocr/segment because the title block's position does not
    depend on whatever rectangle the user drew for Auto-Segment. With the
    source PDF, a page with a text layer is read from it (milliseconds,
    exact); only a scanned page is OCR'd.
    """
    wanted = [k.strip() for k in keywords.split(",") if k.strip()]
    if not wanted:
        return {"fields": []}

    timing = (
        _get_scan_job_manager().timing_report(timing_job_id, authenticated.user.id)
        if timing_job_id else None
    )

    with run_report.title_timing(timing[0] if timing else None):
        fields = None
        pdf_data = await source_pdf.read() if source_pdf is not None else b""
        if pdf_data and 0.1 <= pdf_render_scale <= 20:
            from pdf_text_layer import native_title_fields

            run_report.scan_route("PDF title fields")
            try:
                fields = await run_in_threadpool(
                    native_title_fields,
                    pdf_data,
                    page - 1,
                    wanted,
                    dpi=72.0 * pdf_render_scale,
                )
            except Exception as error:  # damaged PDF: OCR the rendered page
                logger.warning(
                    "Text-layer title fields failed; falling back to OCR",
                    extra={
                        "event": "title_fields_text_layer_failed",
                        **safe_exception_details(error),
                    },
                )
        if fields is None:
            run_report.scan_route("PaddleOCR title fields")
            raw = await file.read()
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            fields = await run_in_threadpool(
                get_pipeline().title_fields,
                image,
                wanted,
            )

        return {
            "fields": [
                {
                    "keyword": f["keyword"],
                    "label": f["label"],
                    "value": f["value"],
                    "confidence": f["confidence"],
                    "bbox": (
                        {
                            "x": round(f["bbox"]["x"], 1),
                            "y": round(f["bbox"]["y"], 1),
                            "width": round(f["bbox"]["w"], 1),
                            "height": round(f["bbox"]["h"], 1),
                        }
                        if f["bbox"]
                        else None
                    ),
                }
                for f in fields
            ]
        }


@app.post("/training/export-labels", dependencies=protected_request)
async def export_training_labels(
    annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "count": len(annotations),
        "format": "engineering_dimension_v1",
        "labels": [
            {
                "text": a.get("value", ""),
                "label": a.get("label", ""),
                "type": a.get("type", "Unknown"),
                "bbox": a.get("bbox"),
            }
            for a in annotations
        ],
    }


if __name__ == "__main__":
    # Launch the server using host/port/reload from the config file.
    # Run from this directory so uvicorn's reloader can import "main:app".
    import uvicorn

    tls_arguments = (
        {
            "ssl_certfile": str(transport_security.cert_file),
            "ssl_keyfile": str(transport_security.key_file),
        }
        if transport_security.active
        else {}
    )
    uvicorn.run(
        "main:app",
        host=runtime_config.backend_host,
        port=runtime_config.backend_port,
        reload=runtime_config.backend_reload,
        **tls_arguments,
    )
