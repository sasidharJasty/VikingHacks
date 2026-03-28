import asyncio
import hashlib
import json
import os
import secrets
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import socketio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ml.tracker import TrackerModel

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception as ex:
    raise RuntimeError("cryptography package is required for AES-256 encryption") from ex


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EVIDENCE_DIR = DATA_DIR / "evidence_encrypted"
REPORT_DIR = DATA_DIR / "reports"
VIDEO_DIR = DATA_DIR / "videos"
META_FILE = DATA_DIR / "evidence_metadata.json"
LEDGER_FILE = DATA_DIR / "chain_of_custody.jsonl"
ACTIVE_VIDEO_FILE = DATA_DIR / "active_video.json"

for directory in [DATA_DIR, EVIDENCE_DIR, REPORT_DIR, VIDEO_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path, default: Any):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _append_ledger(action: str, actor: str, evidence_id: str, details: dict[str, Any]) -> dict[str, Any]:
    prev_hash = "GENESIS"
    if LEDGER_FILE.exists():
        with LEDGER_FILE.open("r", encoding="utf-8") as fh:
            lines = [line.strip() for line in fh if line.strip()]
        if lines:
            prev_hash = json.loads(lines[-1])["entry_hash"]

    entry = {
        "entry_id": str(uuid.uuid4()),
        "timestampUtc": _utc_now(),
        "action": action,
        "actor": actor,
        "evidence_id": evidence_id,
        "details": details,
        "prev_hash": prev_hash,
    }
    entry_hash = hashlib.sha256(json.dumps(entry, sort_keys=True).encode("utf-8")).hexdigest()
    entry["entry_hash"] = entry_hash

    with LEDGER_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def _get_metadata() -> list[dict[str, Any]]:
    return _load_json(META_FILE, [])


def _save_metadata(items: list[dict[str, Any]]) -> None:
    _save_json(META_FILE, items)


def _safe_video_name(name: str) -> str:
    safe = "".join(ch for ch in name if ch.isalnum() or ch in {"_", "-", "."}).strip(".")
    return safe or f"video-{uuid.uuid4()}.mp4"


def _list_videos() -> list[dict[str, Any]]:
    videos = []
    for path in sorted(VIDEO_DIR.glob("*")):
        if path.is_file():
            videos.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "size": path.stat().st_size,
                    "updatedUtc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    return videos


def _is_video_readable(path: Path) -> bool:
    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False

    ok, _ = cap.read()
    cap.release()
    return bool(ok)


def _find_first_valid_video() -> Path | None:
    default = BASE_DIR / "p.mp4"
    if _is_video_readable(default):
        return default

    for video in _list_videos():
        path = Path(video["path"])
        if _is_video_readable(path):
            return path
    return None


def _get_active_video_path() -> Path | None:
    cfg = _load_json(ACTIVE_VIDEO_FILE, {})
    configured = cfg.get("activeVideoPath")
    if configured:
        p = Path(configured)
        if _is_video_readable(p):
            return p

    return _find_first_valid_video()


def _set_active_video(path: Path) -> None:
    _save_json(ACTIVE_VIDEO_FILE, {"activeVideoPath": str(path), "updatedUtc": _utc_now()})


class TimelineEventIn(BaseModel):
    source: str = Field(min_length=1)
    eventType: str = Field(min_length=1)
    severity: str = "info"
    timestampUtc: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ChatQuery(BaseModel):
    query: str = Field(min_length=1)


class ReIdQuery(BaseModel):
    queryPersonId: int | None = None
    embedding: list[float] | None = None
    topK: int = 5


class VideoSelectQuery(BaseModel):
    filename: str = Field(min_length=1)


app = FastAPI(title="Secure Evidence Manager API", version="1.1.0")
tracker_model = TrackerModel()
manual_timeline_events: deque[dict[str, Any]] = deque(maxlen=2000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
socket_app = socketio.ASGIApp(sio, app)
_kpi_task_started = False


async def background_kpi_push() -> None:
    while True:
        snapshot = tracker_model.get_dashboard_snapshot()
        metadata = _get_metadata()
        case_count = len({item.get("caseId") for item in metadata if item.get("caseId")})
        payload = {
            "activeCases": case_count,
            "totalIdentified": snapshot["totalIdentified"],
            "sourcesProcessed": snapshot["timelineEvents"],
            "gpuLoad": snapshot["processingLoad"],
            "inCount": snapshot["inCount"],
            "outCount": snapshot["outCount"],
        }
        await sio.emit("kpi_update", payload)
        await asyncio.sleep(2)


@sio.on("connect")
async def connect(sid, environ):
    global _kpi_task_started
    if not _kpi_task_started:
        _kpi_task_started = True
        sio.start_background_task(background_kpi_push)
    snap = tracker_model.get_dashboard_snapshot()
    metadata = _get_metadata()
    case_count = len({item.get("caseId") for item in metadata if item.get("caseId")})
    await sio.emit(
        "kpi_update",
        {
            "activeCases": case_count,
            "totalIdentified": snap["totalIdentified"],
            "sourcesProcessed": snap["timelineEvents"],
            "gpuLoad": snap["processingLoad"],
            "inCount": snap["inCount"],
            "outCount": snap["outCount"],
        },
        to=sid,
    )


@sio.on("disconnect")
def disconnect(sid):
    print(f"Client disconnected: {sid}")


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "timeUtc": _utc_now()}


@app.get("/api/video/status")
async def video_status(min_confidence: float = 0.25):
    min_conf = max(0.01, min(1.0, min_confidence))
    active = _get_active_video_path()
    videos = _list_videos()
    if active is None:
        return {
            "status": "warning",
            "activeVideo": None,
            "activeVideoName": None,
            "videos": videos,
            "message": "No readable video available. Upload a valid video file.",
        }

    tracker_model.use_preprocessed_state(str(active), min_confidence=min_conf)
    return {
        "status": "success",
        "activeVideo": str(active),
        "activeVideoName": active.name,
        "videos": videos,
        "meta": tracker_model.get_video_metadata(str(active), min_confidence=min_conf),
    }


@app.get("/api/video/meta")
async def video_meta(filename: str | None = None, min_confidence: float = 0.25):
    min_conf = max(0.01, min(1.0, min_confidence))
    if filename:
        candidate = VIDEO_DIR / _safe_video_name(filename)
        if not candidate.exists() or not candidate.is_file() or not _is_video_readable(candidate):
            raise HTTPException(status_code=404, detail="Video file not found or not readable")
        target = candidate
    else:
        target = _get_active_video_path()
        if target is None:
            raise HTTPException(status_code=404, detail="No readable video available")

    tracker_model.use_preprocessed_state(str(target), min_confidence=min_conf)
    return {
        "status": "success",
        "meta": tracker_model.get_video_metadata(str(target), min_confidence=min_conf),
    }


@app.get("/api/video/file")
async def video_file(video: str | None = None):
    if video:
        candidate = VIDEO_DIR / _safe_video_name(video)
        if not candidate.exists() or not candidate.is_file() or not _is_video_readable(candidate):
            raise HTTPException(status_code=404, detail="Video file not found or not readable")
        target = candidate
    else:
        target = _get_active_video_path()
        if target is None:
            raise HTTPException(status_code=404, detail="No readable video available")

    return FileResponse(path=target, media_type="video/mp4", filename=target.name)


@app.get("/api/video/preprocessed/file")
async def video_preprocessed_file(video: str | None = None, min_confidence: float = 0.25):
    min_conf = max(0.01, min(1.0, min_confidence))
    if video:
        candidate = VIDEO_DIR / _safe_video_name(video)
        if not candidate.exists() or not candidate.is_file() or not _is_video_readable(candidate):
            raise HTTPException(status_code=404, detail="Video file not found or not readable")
        target = candidate
    else:
        target = _get_active_video_path()
        if target is None:
            raise HTTPException(status_code=404, detail="No readable video available")

    preprocessed = tracker_model.get_preprocessed_video_path(str(target), min_confidence=min_conf)
    if not preprocessed:
        raise HTTPException(status_code=404, detail="No preprocessed overlay video available. Run /api/video/preprocess first.")
    tracker_model.use_preprocessed_state(str(target), min_confidence=min_conf)
    pre_path = Path(preprocessed)
    return FileResponse(path=pre_path, media_type="video/mp4", filename=pre_path.name)


@app.post("/api/video/preprocess")
async def preprocess_video(min_confidence: float = 0.25, actor: str = "analyst"):
    min_conf = max(0.01, min(1.0, min_confidence))
    active_video = _get_active_video_path()
    if active_video is None:
        raise HTTPException(status_code=404, detail="No readable video available")

    result = await tracker_model.preprocess_video(str(active_video), min_confidence=min_conf)
    tracker_model.use_preprocessed_state(str(active_video), min_confidence=min_conf)
    _append_ledger("VIDEO_PREPROCESS", actor, active_video.name, {"min_confidence": min_conf})
    return {"status": "success", "result": result}


@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...), actor: str = Form("analyst")):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    target_name = _safe_video_name(file.filename)
    target_path = VIDEO_DIR / target_name

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video is empty")

    target_path.write_bytes(raw)
    if not _is_video_readable(target_path):
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a readable video. Use a real encoded video file (e.g., H.264 MP4).",
        )

    _set_active_video(target_path)
    _append_ledger("VIDEO_UPLOAD", actor, target_name, {"size": len(raw), "path": str(target_path)})

    return {
        "status": "success",
        "activeVideo": str(target_path),
        "activeVideoName": target_path.name,
        "size": len(raw),
    }


@app.post("/api/video/select")
async def select_video(query: VideoSelectQuery, actor: str = "analyst"):
    candidate = VIDEO_DIR / _safe_video_name(query.filename)
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")
    if not _is_video_readable(candidate):
        raise HTTPException(status_code=400, detail="Selected video file is not readable")

    _set_active_video(candidate)
    tracker_model.use_preprocessed_state(str(candidate))
    _append_ledger("VIDEO_SELECT", actor, candidate.name, {"path": str(candidate)})
    return {"status": "success", "activeVideo": str(candidate), "activeVideoName": candidate.name}


@app.get("/api/video_feed")
async def video_feed(
    min_confidence: float = 0.25,
    seek_sec: float = 0.0,
    playback_fps: float = 0.0,
    process_full: bool = False,
    loop: bool = True,
    analysis_stride: int = 3,
):
    min_conf = max(0.01, min(1.0, min_confidence))
    active_video = _get_active_video_path()
    if active_video is None:
        raise HTTPException(status_code=404, detail="No readable video available. Upload a valid video file first.")

    seek = max(0.0, seek_sec)
    playback = max(0.0, min(120.0, playback_fps))
    stride = max(1, min(8, int(analysis_stride)))

    return StreamingResponse(
        tracker_model.generate_frames(
            str(active_video),
            sio,
            min_confidence=min_conf,
            seek_sec=seek,
            playback_fps=playback,
            process_full=process_full,
            loop_video=loop,
            analysis_stride=stride,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/dashboard")
async def dashboard():
    snapshot = tracker_model.get_dashboard_snapshot()
    metadata = _get_metadata()
    case_count = len({item.get("caseId") for item in metadata if item.get("caseId")})
    return {
        "activeCases": case_count,
        "totalIdentified": snapshot["totalIdentified"],
        "sourcesProcessed": snapshot["timelineEvents"],
        "gpuLoad": snapshot["processingLoad"],
        "inCount": snapshot["inCount"],
        "outCount": snapshot["outCount"],
        "fps": snapshot["fps"],
        "inferenceMs": snapshot["inferenceMs"],
        "chainLedgerEntries": sum(1 for _ in LEDGER_FILE.open("r", encoding="utf-8")) if LEDGER_FILE.exists() else 0,
    }


@app.post("/api/evidence/ingest")
async def ingest_evidence(file: UploadFile = File(...), case_id: str = "CASE-UNASSIGNED", actor: str = "analyst"):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    sha256 = hashlib.sha256(raw).hexdigest()
    sha3_256 = hashlib.sha3_256(raw).hexdigest()

    key_hex = os.getenv("EVIDENCE_AES256_KEY")
    key = bytes.fromhex(key_hex) if key_hex else hashlib.sha256(b"local-dev-key-change-me").digest()
    if len(key) != 32:
        raise HTTPException(status_code=500, detail="AES key must be 32 bytes for AES-256")

    aesgcm = AESGCM(key)
    nonce = secrets.token_bytes(12)
    cipher = aesgcm.encrypt(nonce, raw, None)

    evidence_id = str(uuid.uuid4())
    encrypted_path = EVIDENCE_DIR / f"{evidence_id}.bin"
    encrypted_path.write_bytes(nonce + cipher)

    metadata = _get_metadata()
    entry = {
        "id": evidence_id,
        "caseId": case_id,
        "filename": file.filename,
        "contentType": file.content_type,
        "size": len(raw),
        "sha256": sha256,
        "sha3_256": sha3_256,
        "encryptedPath": str(encrypted_path),
        "createdUtc": _utc_now(),
        "lastVerifiedUtc": None,
    }
    metadata.append(entry)
    _save_metadata(metadata)

    ledger_entry = _append_ledger("INGEST", actor, evidence_id, {"filename": file.filename, "sha256": sha256})
    return {"status": "success", "evidence": entry, "ledger": ledger_entry}


@app.get("/api/evidence")
async def list_evidence():
    return {"status": "success", "items": _get_metadata()}


@app.get("/api/evidence/{evidence_id}/verify")
async def verify_evidence(evidence_id: str, actor: str = "analyst"):
    metadata = _get_metadata()
    item = next((x for x in metadata if x["id"] == evidence_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Evidence not found")

    encrypted_blob = Path(item["encryptedPath"]).read_bytes()
    nonce = encrypted_blob[:12]
    cipher = encrypted_blob[12:]

    key_hex = os.getenv("EVIDENCE_AES256_KEY")
    key = bytes.fromhex(key_hex) if key_hex else hashlib.sha256(b"local-dev-key-change-me").digest()
    plain = AESGCM(key).decrypt(nonce, cipher, None)

    current_hash = hashlib.sha256(plain).hexdigest()
    valid = current_hash == item["sha256"]
    item["lastVerifiedUtc"] = _utc_now()
    _save_metadata(metadata)

    ledger_entry = _append_ledger("VERIFY", actor, evidence_id, {"valid": valid, "computedSha256": current_hash})
    return {"status": "success", "valid": valid, "sha256": current_hash, "ledger": ledger_entry}


@app.get("/api/evidence/{evidence_id}/download")
async def download_evidence(evidence_id: str, actor: str = "analyst"):
    metadata = _get_metadata()
    item = next((x for x in metadata if x["id"] == evidence_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Evidence not found")

    encrypted_blob = Path(item["encryptedPath"]).read_bytes()
    nonce = encrypted_blob[:12]
    cipher = encrypted_blob[12:]
    key_hex = os.getenv("EVIDENCE_AES256_KEY")
    key = bytes.fromhex(key_hex) if key_hex else hashlib.sha256(b"local-dev-key-change-me").digest()
    plain = AESGCM(key).decrypt(nonce, cipher, None)

    tmp_file = DATA_DIR / f"tmp-{evidence_id}-{item['filename']}"
    tmp_file.write_bytes(plain)

    _append_ledger("DOWNLOAD", actor, evidence_id, {"filename": item["filename"]})
    return FileResponse(path=tmp_file, media_type=item.get("contentType") or "application/octet-stream", filename=item["filename"])


@app.get("/api/ledger")
async def ledger_entries(limit: int = 200):
    if not LEDGER_FILE.exists():
        return {"status": "success", "items": []}
    with LEDGER_FILE.open("r", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    return {"status": "success", "items": lines[-max(1, limit):]}


@app.post("/api/timeline/events")
async def add_timeline_event(event: TimelineEventIn):
    payload = {
        "id": f"manual-{uuid.uuid4()}",
        "source": event.source,
        "type": event.eventType,
        "severity": event.severity,
        "timestampUtc": event.timestampUtc or _utc_now(),
        "payload": event.payload,
    }
    manual_timeline_events.append(payload)
    return {"status": "success", "event": payload}


@app.get("/api/timeline/events")
async def timeline_events():
    tracked = tracker_model.get_timeline_events()
    merged = sorted([*tracked, *manual_timeline_events], key=lambda e: e.get("timestampUtc", ""), reverse=True)
    return {"status": "success", "items": merged}


@app.get("/api/person-gallery")
async def person_gallery(limit: int = 24, include_thumbnails: bool = True):
    items = tracker_model.get_person_gallery()
    sanitized = [
        {
            "id": int(i.get("id", -1)),
            "confidence": i.get("confidence", 0),
            "thumbnailBase64": i.get("thumbnailBase64") if include_thumbnails else None,
            "lastSeenUtc": i.get("lastSeenUtc"),
        }
        for i in items
        if i.get("id") is not None
    ]
    ranked = sorted(sanitized, key=lambda i: i.get("confidence", 0), reverse=True)
    return {"status": "success", "items": ranked[: max(1, min(200, limit))]}


@app.post("/api/reid/search")
async def reid_search(query: ReIdQuery):
    feature_map = tracker_model.get_reid_feature_map()
    if not feature_map:
        return {"status": "success", "matches": []}

    if query.embedding:
        q_vec = np.array(query.embedding, dtype=float)
    elif query.queryPersonId is not None:
        vec = feature_map.get(int(query.queryPersonId))
        if vec is None:
            return {"status": "success", "matches": []}
        q_vec = np.array(vec, dtype=float)
    else:
        first_id = next(iter(feature_map.keys()))
        q_vec = np.array(feature_map[first_id], dtype=float)

    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return {"status": "success", "matches": []}
    q_vec = q_vec / q_norm

    gallery_items = {int(i["id"]): i for i in tracker_model.get_person_gallery() if i.get("id") is not None}
    matches = []
    for person_id, vec in feature_map.items():
        cand = np.array(vec, dtype=float)
        c_norm = np.linalg.norm(cand)
        if c_norm == 0:
            continue
        score = float(np.dot(q_vec, cand / c_norm))
        person = gallery_items.get(person_id, {})
        matches.append(
            {
                "id": person_id,
                "matchConfidence": round((score + 1) / 2, 4),
                "thumbnailBase64": person.get("thumbnailBase64"),
                "lastSeenUtc": person.get("lastSeenUtc"),
            }
        )

    matches.sort(key=lambda x: x["matchConfidence"], reverse=True)
    return {"status": "success", "matches": matches[: max(1, query.topK)]}


@app.get("/api/heatmap")
async def heatmap():
    return {"status": "success", "points": tracker_model.get_heatmap_points()}


@app.post("/api/chat")
async def chat_endpoint(query_obj: ChatQuery):
    query = query_obj.query.lower().strip()
    snapshot = tracker_model.get_dashboard_snapshot()
    events = tracker_model.get_timeline_events()
    evidence_count = len(_get_metadata())
    active_video = _get_active_video_path()
    video_name = active_video.name if active_video else "none"

    if "red jacket" in query or "blue shirt" in query or "color" in query:
        answer = (
            "Color-specific query cannot be answered from current pipeline because the model is configured for person detection and tracking only. "
            "Use timeline, person gallery, and ReID similarity on observed detections."
        )
    elif "inbound" in query or "outbound" in query or "cross" in query or "in count" in query or "out count" in query:
        answer = f"Current crossing counts are IN={snapshot['inCount']} and OUT={snapshot['outCount']}."
    elif "evidence" in query or "hash" in query or "custody" in query:
        answer = f"Evidence vault has {evidence_count} encrypted files. Use verify to recompute SHA-256 and inspect ledger entries for custody history."
    else:
        answer = (
            "Available live facts: "
            f"video={video_name}, identified={snapshot['totalIdentified']}, events={snapshot['timelineEvents']}, fps={snapshot['fps']}."
        )

    return {
        "status": "success",
        "answer": answer,
        "context": {
            "recentEvents": events[-10:],
            "galleryCount": snapshot["totalIdentified"],
            "evidenceCount": evidence_count,
            "activeVideo": video_name,
        },
    }


@app.post("/api/report/export")
async def export_report(case_id: str = "CASE-UNASSIGNED", actor: str = "analyst"):
    snapshot = tracker_model.get_dashboard_snapshot()
    evidence = _get_metadata()
    ledger_count = sum(1 for _ in LEDGER_FILE.open("r", encoding="utf-8")) if LEDGER_FILE.exists() else 0
    report_id = str(uuid.uuid4())
    verify_url = f"/api/ledger?report={report_id}"

    html = f"""
<!doctype html>
<html>
  <head>
    <meta charset=\"utf-8\" />
    <title>Forensic Report {report_id}</title>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 40px; }}
      h1 {{ margin-bottom: 0; }}
      .muted {{ color: #555; }}
      .box {{ border: 1px solid #222; border-radius: 8px; padding: 12px; margin-top: 12px; }}
      code {{ background: #efefef; padding: 2px 6px; border-radius: 4px; }}
    </style>
  </head>
  <body>
    <h1>Court-Ready Investigation Summary</h1>
    <p class=\"muted\">Case: {case_id} | Generated: {_utc_now()} | Report ID: {report_id}</p>
    <div class=\"box\"><b>Traffic Summary</b><br/>IN: {snapshot['inCount']} | OUT: {snapshot['outCount']} | Identified: {snapshot['totalIdentified']} | FPS: {snapshot['fps']}</div>
    <div class=\"box\"><b>Evidence Vault</b><br/>Total encrypted evidence files: {len(evidence)}<br/>Ledger entries: {ledger_count}</div>
    <div class=\"box\"><b>Digital Verification</b><br/>Verification Link: <code>{verify_url}</code></div>
  </body>
</html>
"""

    report_path = REPORT_DIR / f"report-{report_id}.html"
    report_path.write_text(html, encoding="utf-8")

    _append_ledger("REPORT_EXPORT", actor, report_id, {"caseId": case_id, "reportPath": str(report_path)})
    return {"status": "success", "reportId": report_id, "path": str(report_path), "verifyUrl": verify_url}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:socket_app", host="0.0.0.0", port=8000, reload=True)
