import asyncio
import base64
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import cvzone
import numpy as np
from ultralytics import YOLO


class TrackerModel:
    def __init__(self):
        model_dir = Path(__file__).resolve().parent
        model_12 = model_dir / "yolo12n.pt"
        model_8 = model_dir / "yolov8n.pt"

        self._model_12_path = str(model_12)
        self._model_8_path = str(model_8)
        self._tracker_cfg = "bytetrack.yaml"
        self.model: YOLO | None = None

        self.frame_width = 1020
        self.frame_height = 600
        self.is_running = False

        self.track_history: dict[int, tuple[int, int, int, int]] = {}
        self.trajectories: dict[int, deque[tuple[int, int]]] = {}
        self.unique_ids_seen: set[int] = set()
        self.person_gallery: dict[int, dict[str, Any]] = {}
        self.timeline_events: deque[dict[str, Any]] = deque(maxlen=2000)
        self.heatmap = np.zeros((self.frame_height // 10, self.frame_width // 10), dtype=np.float32)

        self.in_count = 0
        self.out_count = 0
        self.last_frame_ts = datetime.now(timezone.utc).isoformat()
        self.inference_ms = 0.0
        self.processing_load = 0.0
        self.fps = 0.0
        self._last_perf_ts = perf_counter()
        self._tracker_mode = "track"
        self._fallback_prev_centroids: dict[int, tuple[int, int]] = {}
        self._next_fallback_id = 1
        self._active_tracks: dict[int, dict[str, Any]] = {}
        self._processed_cache: dict[str, dict[str, Any]] = {}
        self.current_frame_index = 0
        self._last_socket_emit_ts = 0.0
        self._tracker_to_global: dict[int, int] = {}
        self._identity_prototypes: dict[int, np.ndarray] = {}
        self._global_id_next = 1
        self._custom_tracks: dict[int, dict[str, Any]] = {}
        self._custom_next_id = 1
        self._custom_max_missed = 20
        self._max_preprocessed_frames = 12_000
        self._max_processed_cache_entries = 2
        self._max_gallery_items = 600
        self.current_video_meta: dict[str, Any] = {
            "videoPath": "",
            "durationSec": 0.0,
            "sourceFps": 0.0,
            "frameCount": 0,
            "currentFrame": 0,
            "progress": 0.0,
            "processed": False,
            "processedAtUtc": None,
        }

    def _ensure_model(self) -> YOLO:
        if self.model is not None:
            return self.model

        try:
            self.model = YOLO(self._model_12_path)
        except Exception:
            self.model = YOLO(self._model_8_path)
        return self.model

    def _build_feature_vector(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = box
        thumbnail = frame[max(0, y1):min(self.frame_height, y2), max(0, x1):min(self.frame_width, x2)]
        if thumbnail.size == 0:
            cx = float((x1 + x2) / 2)
            cy = float((y1 + y2) / 2)
            area = float(max(1, (x2 - x1) * (y2 - y1)))
            aspect = float((x2 - x1) / max(1, (y2 - y1)))
            return np.array(
                [
                    area / float(self.frame_width * self.frame_height),
                    aspect,
                    cx / float(self.frame_width),
                    cy / float(self.frame_height),
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )

        mean_bgr = cv2.mean(thumbnail)[:3]
        cx = float((x1 + x2) / 2)
        cy = float((y1 + y2) / 2)
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        aspect = float((x2 - x1) / max(1, (y2 - y1)))
        return np.array(
            [
                area / float(self.frame_width * self.frame_height),
                aspect,
                cx / float(self.frame_width),
                cy / float(self.frame_height),
                float(mean_bgr[0]) / 255.0,
                float(mean_bgr[1]) / 255.0,
                float(mean_bgr[2]) / 255.0,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_norm = float(np.linalg.norm(a))
        b_norm = float(np.linalg.norm(b))
        if a_norm == 0.0 or b_norm == 0.0:
            return -1.0
        return float(np.dot(a / a_norm, b / b_norm))

    def _remap_to_global_ids(
        self,
        frame: np.ndarray,
        raw_ids: list[int],
        boxes: list[tuple[int, int, int, int]],
    ) -> list[int]:
        # Keep tracker-native IDs for stability, as in standard YOLO + ByteTrack usage.
        # Deduplicate only if the tracker unexpectedly emits repeated IDs in the same frame.
        seen: set[int] = set()
        out: list[int] = []
        next_local = 1_000_000
        for rid in raw_ids:
            rid_int = int(rid)
            if rid_int in seen:
                out.append(next_local)
                next_local += 1
                continue
            seen.add(rid_int)
            out.append(rid_int)
        return out

    def _push_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        video_sec: float | None = None,
        frame_index: int | None = None,
    ) -> None:
        self.timeline_events.append(
            {
                "id": f"evt-{datetime.now(timezone.utc).timestamp()}",
                "type": event_type,
                "timestampUtc": datetime.now(timezone.utc).isoformat(),
                "videoSec": round(float(video_sec), 3) if video_sec is not None else None,
                "frameIndex": int(frame_index) if frame_index is not None else None,
                **payload,
            }
        )

    def _image_to_base64(self, frame: np.ndarray) -> str | None:
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        return {
            "inCount": self.in_count,
            "outCount": self.out_count,
            "totalIdentified": len(self.unique_ids_seen),
            "timelineEvents": len(self.timeline_events),
            "lastFrameUtc": self.last_frame_ts,
            "streamRunning": self.is_running,
            "inferenceMs": round(self.inference_ms, 2),
            "processingLoad": round(self.processing_load, 2),
            "fps": round(self.fps, 2),
        }

    def get_timeline_events(self) -> list[dict[str, Any]]:
        return list(self.timeline_events)

    def get_person_gallery(self) -> list[dict[str, Any]]:
        return list(self.person_gallery.values())

    def get_reid_feature_map(self) -> dict[int, list[float]]:
        features: dict[int, list[float]] = {}
        for person in self.person_gallery.values():
            vector = person.get("featureVector")
            if isinstance(vector, list) and vector:
                features[int(person["id"])] = [float(v) for v in vector]
        return features

    def get_heatmap_points(self) -> list[list[float]]:
        max_value = float(self.heatmap.max())
        if max_value <= 0:
            return []

        points: list[list[float]] = []
        rows, cols = self.heatmap.shape
        for y in range(rows):
            for x in range(cols):
                val = float(self.heatmap[y, x])
                if val <= 0:
                    continue
                points.append([x * 10.0, y * 10.0, round(val / max_value, 4)])
        return points

    def get_video_metadata(self, video_path: str, min_confidence: float = 0.25) -> dict[str, Any]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return {
                "videoPath": video_path,
                "durationSec": 0.0,
                "sourceFps": 0.0,
                "frameCount": 0,
                "currentFrame": 0,
                "progress": 0.0,
                "processed": False,
                "processedAtUtc": None,
            }

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        duration_sec = float(frame_count / src_fps) if src_fps > 0 and frame_count > 0 else 0.0
        cache_key = self._cache_key(video_path, min_confidence)
        cached = self._processed_cache.get(cache_key)

        return {
            "videoPath": video_path,
            "durationSec": round(duration_sec, 3),
            "sourceFps": round(src_fps, 3),
            "frameCount": frame_count,
            "currentFrame": self.current_frame_index,
            "progress": round((self.current_frame_index / frame_count), 4) if frame_count > 0 else 0.0,
            "processed": bool(cached),
            "processedAtUtc": cached.get("processedAtUtc") if cached else None,
            "preprocessedVideoPath": cached.get("preprocessedVideoPath") if cached else None,
        }

    def _cache_key(self, video_path: str, min_confidence: float) -> str:
        path = Path(video_path)
        stat = path.stat() if path.exists() else None
        stamp = f"{int(stat.st_mtime_ns)}-{int(stat.st_size)}" if stat else "missing"
        return f"{path.resolve()}|{round(min_confidence, 3)}|{stamp}"

    def _prune_processed_cache(self) -> None:
        while len(self._processed_cache) > self._max_processed_cache_entries:
            oldest_key = next(iter(self._processed_cache))
            self._processed_cache.pop(oldest_key, None)

    def _snapshot_processed_state(self) -> dict[str, Any]:
        return {
            "inCount": int(self.in_count),
            "outCount": int(self.out_count),
            "timelineEvents": list(self.timeline_events),
            "personGallery": [dict(v) for v in self.person_gallery.values()],
            "heatmap": self.heatmap.tolist(),
            "uniqueIds": [int(v) for v in self.unique_ids_seen],
        }

    def _apply_processed_state(self, processed: dict[str, Any]) -> None:
        state = processed.get("state", {})
        self.in_count = int(state.get("inCount", 0))
        self.out_count = int(state.get("outCount", 0))

        timeline = state.get("timelineEvents", [])
        self.timeline_events = deque([dict(evt) for evt in timeline], maxlen=2000)

        gallery_items = state.get("personGallery", [])
        self.person_gallery = {}
        for item in gallery_items:
            pid = item.get("id")
            if pid is None:
                continue
            self.person_gallery[int(pid)] = dict(item)

        unique_ids = state.get("uniqueIds", [])
        self.unique_ids_seen = {int(v) for v in unique_ids}

        heatmap_data = state.get("heatmap")
        if isinstance(heatmap_data, list) and heatmap_data:
            try:
                arr = np.array(heatmap_data, dtype=np.float32)
                if arr.ndim == 2:
                    self.heatmap = arr
            except Exception:
                self.heatmap = np.zeros((self.frame_height // 10, self.frame_width // 10), dtype=np.float32)

    def use_preprocessed_state(self, video_path: str, min_confidence: float = 0.25) -> bool:
        cache_key = self._cache_key(video_path, min_confidence)
        processed = self._processed_cache.get(cache_key)
        if processed is None:
            return False
        self._apply_processed_state(processed)
        return True

    def get_preprocessed_video_path(self, video_path: str, min_confidence: float = 0.25) -> str | None:
        cache_key = self._cache_key(video_path, min_confidence)
        processed = self._processed_cache.get(cache_key)
        if not processed:
            return None
        pre_path = processed.get("preprocessedVideoPath")
        if isinstance(pre_path, str) and pre_path and Path(pre_path).exists():
            return pre_path
        return None

    def _reset_stream_state(self) -> None:
        self.track_history = {}
        self.trajectories = {}
        self.unique_ids_seen = set()
        self.person_gallery = {}
        self.timeline_events = deque(maxlen=2000)
        self.heatmap = np.zeros((self.frame_height // 10, self.frame_width // 10), dtype=np.float32)
        self.in_count = 0
        self.out_count = 0
        self.inference_ms = 0.0
        self.processing_load = 0.0
        self.fps = 0.0
        self._last_perf_ts = perf_counter()
        self._tracker_mode = "track"
        self._fallback_prev_centroids = {}
        self._next_fallback_id = 1
        self._active_tracks = {}
        self.current_frame_index = 0
        self._last_socket_emit_ts = 0.0
        # Raw tracker IDs are stream-local; clear mapping per stream.
        self._tracker_to_global = {}
        self._custom_tracks = {}
        self._custom_next_id = 1

    def _reset_identity_state_for_loop(self) -> None:
        # Prevent unbounded growth when looping the same video for long sessions.
        self.track_history = {}
        self.trajectories = {}
        self.unique_ids_seen = set()
        self.person_gallery = {}
        self.timeline_events = deque(maxlen=2000)
        self._active_tracks = {}
        self._fallback_prev_centroids = {}
        self._next_fallback_id = 1
        self._custom_tracks = {}
        self._custom_next_id = 1

    def _assign_fallback_ids(self, centers: list[tuple[int, int]]) -> list[int]:
        if not centers:
            self._fallback_prev_centroids = {}
            return []

        remaining_prev = dict(self._fallback_prev_centroids)
        assigned: list[int] = []

        for cx, cy in centers:
            best_id = None
            best_dist_sq = 10_000  # ~100 px threshold squared

            for track_id, (px, py) in remaining_prev.items():
                dist_sq = (cx - px) * (cx - px) + (cy - py) * (cy - py)
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_id = track_id

            if best_id is None:
                best_id = self._next_fallback_id
                self._next_fallback_id += 1
            else:
                remaining_prev.pop(best_id, None)

            assigned.append(best_id)

        self._fallback_prev_centroids = {track_id: center for track_id, center in zip(assigned, centers)}
        return assigned

    @staticmethod
    def _center(box: tuple[int, int, int, int]) -> tuple[float, float]:
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    def _dedupe_detections(
        self,
        boxes: list[tuple[int, int, int, int]],
        confs: list[float],
    ) -> tuple[list[tuple[int, int, int, int]], list[float]]:
        if not boxes:
            return [], []

        order = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
        keep: list[int] = []

        for idx in order:
            candidate = boxes[idx]
            c_cx, c_cy = self._center(candidate)
            suppressed = False
            for kept_idx in keep:
                kept = boxes[kept_idx]
                iou = self._bbox_iou(candidate, kept)
                k_cx, k_cy = self._center(kept)
                center_dist = ((c_cx - k_cx) ** 2 + (c_cy - k_cy) ** 2) ** 0.5
                # Remove near-duplicate boxes for the same person.
                if iou > 0.72 or (iou > 0.35 and center_dist < 26):
                    suppressed = True
                    break
            if not suppressed:
                keep.append(idx)

        out_boxes = [boxes[i] for i in keep]
        out_confs = [confs[i] for i in keep]
        return out_boxes, out_confs

    def _is_near_boundary(self, box: tuple[int, int, int, int], margin: int = 28) -> bool:
        x1, y1, x2, y2 = box
        return x1 <= margin or y1 <= margin or x2 >= (self.frame_width - margin) or y2 >= (self.frame_height - margin)

    def _update_in_out_from_frame_boundary(
        self,
        ids: list[int],
        boxes: list[tuple[int, int, int, int]],
        confs: list[float],
        frame_index: int,
        source_fps: float,
    ) -> None:
        current_ids = set(ids)
        video_sec = (frame_index / source_fps) if source_fps > 0 else 0.0

        for track_id, box, conf in zip(ids, boxes, confs):
            near_boundary = self._is_near_boundary(box)
            if track_id not in self._active_tracks:
                if near_boundary:
                    self.in_count += 1
                    self._push_event(
                        "frame_boundary",
                        {
                            "trackId": track_id,
                            "direction": "in",
                            "confidence": round(float(conf), 3),
                        },
                        video_sec=video_sec,
                        frame_index=frame_index,
                    )
                self._active_tracks[track_id] = {
                    "nearBoundary": near_boundary,
                    "lastBox": box,
                    "lastSeenUtc": datetime.now(timezone.utc).isoformat(),
                }
            else:
                self._active_tracks[track_id]["nearBoundary"] = near_boundary
                self._active_tracks[track_id]["lastBox"] = box
                self._active_tracks[track_id]["lastSeenUtc"] = datetime.now(timezone.utc).isoformat()

        disappeared = [track_id for track_id in self._active_tracks if track_id not in current_ids]
        for track_id in disappeared:
            prev = self._active_tracks.pop(track_id, None)
            if not prev:
                continue
            if bool(prev.get("nearBoundary", False)):
                self.out_count += 1
                self._push_event(
                    "frame_boundary",
                    {
                        "trackId": track_id,
                        "direction": "out",
                    },
                    video_sec=video_sec,
                    frame_index=frame_index,
                )

    def _infer_frame(
        self,
        frame: np.ndarray,
        min_confidence: float,
    ) -> tuple[list[tuple[int, int, int, int]], list[int], list[float]]:
        model = self._ensure_model()
        infer_start = perf_counter()
        results = model.predict(frame, classes=[0], verbose=False)
        infer_end = perf_counter()
        self.inference_ms = (infer_end - infer_start) * 1000.0

        if not results or results[0].boxes is None:
            self._age_custom_tracks(set())
            return [], [], []

        raw_boxes = results[0].boxes.xyxy.int().cpu().tolist()
        raw_confs = results[0].boxes.conf.float().cpu().tolist()

        boxes: list[tuple[int, int, int, int]] = []
        confs: list[float] = []
        for box, conf in zip(raw_boxes, raw_confs):
            if conf < min_confidence:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            boxes.append((x1, y1, x2, y2))
            confs.append(float(conf))

        boxes, confs = self._dedupe_detections(boxes, confs)

        ids = self._assign_custom_track_ids(frame, boxes)
        return boxes, ids, confs

    @staticmethod
    def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = float(iw * ih)
        if inter <= 0:
            return 0.0
        a_area = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
        b_area = float(max(1, (bx2 - bx1) * (by2 - by1)))
        return inter / max(1e-6, (a_area + b_area - inter))

    def _age_custom_tracks(self, seen_ids: set[int]) -> None:
        to_drop: list[int] = []
        for tid, track in self._custom_tracks.items():
            if tid in seen_ids:
                continue
            track["missed"] = int(track.get("missed", 0)) + 1
            if track["missed"] > self._custom_max_missed:
                to_drop.append(tid)
        for tid in to_drop:
            self._custom_tracks.pop(tid, None)

    def _assign_custom_track_ids(self, frame: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[int]:
        if not boxes:
            self._age_custom_tracks(set())
            return []

        det_centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes]
        det_features = [self._build_feature_vector(frame, b) for b in boxes]
        candidates: list[tuple[float, int, int]] = []
        track_ids = list(self._custom_tracks.keys())

        for t_idx, tid in enumerate(track_ids):
            track = self._custom_tracks[tid]
            tb = track["box"]
            tcx = track["cx"]
            tcy = track["cy"]
            tvx = float(track.get("vx", 0.0))
            tvy = float(track.get("vy", 0.0))
            tfeat = track.get("feature")
            for d_idx, box in enumerate(boxes):
                dcx, dcy = det_centers[d_idx]
                pred_cx, pred_cy = tcx + tvx, tcy + tvy
                iou = self._bbox_iou(tb, box)
                dist = ((pred_cx - dcx) ** 2 + (pred_cy - dcy) ** 2) ** 0.5
                if iou < 0.02 and dist > 160:
                    continue

                app_cost = 0.5
                if isinstance(tfeat, np.ndarray):
                    sim = self._cosine_similarity(det_features[d_idx], tfeat)
                    app_cost = 1.0 - max(-1.0, min(1.0, sim)) * 0.5 - 0.5

                iou_cost = 1.0 - iou
                dist_cost = min(1.0, dist / 220.0)
                cost = 0.45 * iou_cost + 0.35 * dist_cost + 0.20 * app_cost
                candidates.append((cost, t_idx, d_idx))

        candidates.sort(key=lambda x: x[0])
        det_to_track: dict[int, int] = {}
        used_track_indices: set[int] = set()
        used_dets: set[int] = set()

        for cost, t_idx, d_idx in candidates:
            if t_idx in used_track_indices or d_idx in used_dets:
                continue
            if cost > 0.88:
                continue
            tid = track_ids[t_idx]
            det_to_track[d_idx] = tid
            used_track_indices.add(t_idx)
            used_dets.add(d_idx)

        for d_idx in range(len(boxes)):
            if d_idx in det_to_track:
                continue
            tid = self._custom_next_id
            self._custom_next_id += 1
            det_to_track[d_idx] = tid

        seen_ids: set[int] = set()
        out_ids: list[int] = []
        for d_idx, box in enumerate(boxes):
            tid = det_to_track[d_idx]
            cx, cy = det_centers[d_idx]
            prev_track = self._custom_tracks.get(tid)
            prev_cx = float(prev_track.get("cx", cx)) if prev_track else cx
            prev_cy = float(prev_track.get("cy", cy)) if prev_track else cy
            prev_feat = prev_track.get("feature") if prev_track else None
            feat = det_features[d_idx]
            feat_ema = feat if not isinstance(prev_feat, np.ndarray) else (0.8 * prev_feat + 0.2 * feat)
            self._custom_tracks[tid] = {
                "box": box,
                "cx": cx,
                "cy": cy,
                "vx": cx - prev_cx,
                "vy": cy - prev_cy,
                "feature": feat_ema,
                "missed": 0,
                "hits": int((prev_track or {}).get("hits", 0)) + 1,
                "lastSeenUtc": datetime.now(timezone.utc).isoformat(),
            }
            seen_ids.add(tid)
            out_ids.append(tid)

        self._age_custom_tracks(seen_ids)
        return out_ids

    def _update_gallery_and_heatmap(
        self,
        frame: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        ids: list[int],
        confs: list[float],
    ) -> None:
        for track_id, (x1, y1, x2, y2), conf in zip(ids, boxes, confs):
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            self.unique_ids_seen.add(track_id)

            if track_id not in self.trajectories:
                self.trajectories[track_id] = deque(maxlen=128)
            self.trajectories[track_id].append((cx, cy))
            self.track_history[track_id] = (x1, y1, x2, y2)

            grid_x = min(self.heatmap.shape[1] - 1, max(0, cx // 10))
            grid_y = min(self.heatmap.shape[0] - 1, max(0, cy // 10))
            self.heatmap[grid_y, grid_x] += 1.0

            thumbnail = frame[max(0, y1):min(self.frame_height, y2), max(0, x1):min(self.frame_width, x2)]
            if thumbnail.size == 0:
                continue

            encoded_thumb = self._image_to_base64(thumbnail)
            if encoded_thumb is None:
                continue

            mean_bgr = cv2.mean(thumbnail)[:3]
            area = float(max(1, (x2 - x1) * (y2 - y1)))
            aspect = float((x2 - x1) / max(1, (y2 - y1)))
            feature_vector = [
                area / float(self.frame_width * self.frame_height),
                aspect,
                cx / float(self.frame_width),
                cy / float(self.frame_height),
                float(mean_bgr[0]) / 255.0,
                float(mean_bgr[1]) / 255.0,
                float(mean_bgr[2]) / 255.0,
            ]

            current = self.person_gallery.get(track_id)
            if current is None or conf >= float(current.get("confidence", 0.0)):
                self.person_gallery[track_id] = {
                    "id": track_id,
                    "confidence": round(float(conf), 3),
                    "thumbnailBase64": encoded_thumb,
                    "lastSeenUtc": datetime.now(timezone.utc).isoformat(),
                    "featureVector": feature_vector,
                }
            else:
                prev = current.get("featureVector", feature_vector)
                current["featureVector"] = [
                    round((float(prev[i]) + feature_vector[i]) / 2.0, 6)
                    for i in range(len(feature_vector))
                ]

        if len(self.person_gallery) > self._max_gallery_items:
            overflow = len(self.person_gallery) - self._max_gallery_items
            oldest_ids = sorted(
                self.person_gallery.keys(),
                key=lambda tid: self.person_gallery[tid].get("lastSeenUtc", ""),
            )[:overflow]
            for tid in oldest_ids:
                self.person_gallery.pop(tid, None)
                self.trajectories.pop(tid, None)
                self.track_history.pop(tid, None)
                self.unique_ids_seen.discard(tid)

    async def _process_full_video(
        self,
        video_path: str,
        min_confidence: float,
    ) -> dict[str, Any]:
        cache_key = self._cache_key(video_path, min_confidence)
        cached = self._processed_cache.get(cache_key)
        if cached is not None:
            self._apply_processed_state(cached)
            return cached

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return {
                "frames": [],
                "frameCount": 0,
                "sourceFps": 0.0,
                "processedAtUtc": datetime.now(timezone.utc).isoformat(),
            }

        self._reset_stream_state()
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        should_store_frames = frame_count <= self._max_preprocessed_frames if frame_count > 0 else True
        output_fps = source_fps if source_fps > 0 else 30.0
        source = Path(video_path)
        preprocessed_path = str(source.with_name(f"{source.stem}__annotated.mp4"))

        writer: cv2.VideoWriter | None = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        candidate_writer = cv2.VideoWriter(preprocessed_path, fourcc, output_fps, (self.frame_width, self.frame_height))
        if candidate_writer.isOpened():
            writer = candidate_writer
        else:
            candidate_writer.release()
            preprocessed_path = ""

        per_frame: list[dict[str, Any]] = []
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.resize(frame, (self.frame_width, self.frame_height))
            boxes, ids, confs = self._infer_frame(frame, min_confidence)
            self._update_in_out_from_frame_boundary(ids, boxes, confs, frame_idx, source_fps)
            self._update_gallery_and_heatmap(frame, boxes, ids, confs)

            if writer is not None:
                annotated = frame.copy()
                for track_id, (x1, y1, x2, y2), conf in zip(ids, boxes, confs):
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(annotated, (cx, cy), 4, (255, 0, 0), -1)
                    cvzone.putTextRect(annotated, f"ID:{track_id} {conf:.2f}", (x1, y1), scale=1, thickness=1)
                    trail = list(self.trajectories.get(track_id, []))
                    for i in range(1, len(trail)):
                        cv2.line(annotated, trail[i - 1], trail[i], (255, 120, 0), 2)

                cvzone.putTextRect(annotated, f"IN: {self.in_count}", (50, 50), scale=2, thickness=2, colorR=(0, 255, 0))
                cvzone.putTextRect(annotated, f"OUT: {self.out_count}", (50, 100), scale=2, thickness=2, colorR=(0, 0, 255))
                cvzone.putTextRect(annotated, "Preprocessed Overlay", (50, 150), scale=1.2, thickness=1, colorR=(40, 40, 40))
                writer.write(annotated)

            if should_store_frames:
                per_frame.append(
                    {
                        "boxes": [list(b) for b in boxes],
                        "ids": ids,
                        "confs": [round(float(c), 4) for c in confs],
                        "inCount": self.in_count,
                        "outCount": self.out_count,
                    }
                )

            frame_idx += 1
            self.current_frame_index = frame_idx
            if should_store_frames and len(per_frame) >= self._max_preprocessed_frames:
                should_store_frames = False
                per_frame.clear()
            if frame_idx % 10 == 0:
                await asyncio.sleep(0)

        cap.release()
        if writer is not None:
            writer.release()

        processed = {
            "frames": per_frame,
            "frameCount": frame_count if frame_count > 0 else len(per_frame),
            "sourceFps": source_fps,
            "processedAtUtc": datetime.now(timezone.utc).isoformat(),
            "framesCached": should_store_frames,
            "maxCachedFrames": self._max_preprocessed_frames,
            "preprocessedVideoPath": preprocessed_path or None,
            "state": self._snapshot_processed_state(),
        }
        self._processed_cache[cache_key] = processed
        self._prune_processed_cache()
        self.current_video_meta = {
            "videoPath": video_path,
            "durationSec": round((processed["frameCount"] / source_fps), 3) if source_fps > 0 and processed["frameCount"] > 0 else 0.0,
            "sourceFps": round(source_fps, 3),
            "frameCount": processed["frameCount"],
            "currentFrame": self.current_frame_index,
            "progress": round((self.current_frame_index / processed["frameCount"]), 4) if processed["frameCount"] > 0 else 0.0,
            "processed": True,
            "processedAtUtc": processed["processedAtUtc"],
        }
        return processed

    async def preprocess_video(self, video_path: str, min_confidence: float = 0.25) -> dict[str, Any]:
        processed = await self._process_full_video(video_path, min_confidence)
        frame_count = int(processed.get("frameCount", 0) or 0)
        source_fps = float(processed.get("sourceFps", 0.0) or 0.0)
        duration = (frame_count / source_fps) if source_fps > 0 and frame_count > 0 else 0.0
        return {
            "videoPath": video_path,
            "frameCount": frame_count,
            "sourceFps": round(source_fps, 3),
            "durationSec": round(duration, 3),
            "processedAtUtc": processed.get("processedAtUtc"),
            "framesCached": bool(processed.get("framesCached", False)),
            "maxCachedFrames": int(processed.get("maxCachedFrames", self._max_preprocessed_frames)),
            "preprocessedVideoPath": processed.get("preprocessedVideoPath"),
            "timelineEvents": len(self.timeline_events),
            "galleryCount": len(self.person_gallery),
        }

    async def generate_frames(
        self,
        video_path: str,
        sio_server=None,
        min_confidence: float = 0.25,
        seek_sec: float = 0.0,
        playback_fps: float = 0.0,
        process_full: bool = False,
        loop_video: bool = True,
        analysis_stride: int = 3,
    ):
        cap = cv2.VideoCapture(video_path)
        self.is_running = True
        self._reset_stream_state()

        if not cap.isOpened():
            warning = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
            cvzone.putTextRect(warning, "Video not found: place p.mp4 in backend/", (40, 80), scale=2, thickness=2)
            while self.is_running:
                ok, buffer = cv2.imencode(".jpg", warning)
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                await asyncio.sleep(0.25)
            cap.release()
            return

        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        start_frame = int(max(0.0, seek_sec) * source_fps) if source_fps > 0 else 0
        if frame_count > 0:
            start_frame = min(start_frame, frame_count - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        self.current_frame_index = start_frame

        processed: dict[str, Any] | None = None
        if process_full:
            processed = await self._process_full_video(video_path, min_confidence)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            self.current_frame_index = start_frame

        target_fps = playback_fps if playback_fps > 0 else (source_fps if source_fps > 0 else 30.0)
        target_fps = min(120.0, max(1.0, target_fps))
        frame_delay_s = 1.0 / target_fps
        budget_ms = 1000.0 / target_fps
        stride = max(1, min(8, int(analysis_stride)))
        cached_boxes: list[tuple[int, int, int, int]] = []
        cached_ids: list[int] = []
        cached_confs: list[float] = []

        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                if loop_video:
                    self._reset_identity_state_for_loop()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    self.current_frame_index = start_frame
                    await asyncio.sleep(frame_delay_s)
                    continue
                break

            frame = cv2.resize(frame, (self.frame_width, self.frame_height))

            if processed and self.current_frame_index < len(processed.get("frames", [])):
                current = processed["frames"][self.current_frame_index]
                boxes = [tuple(b) for b in current.get("boxes", [])]
                ids = [int(v) for v in current.get("ids", [])]
                confs = [float(v) for v in current.get("confs", [])]
                self.in_count = int(current.get("inCount", self.in_count))
                self.out_count = int(current.get("outCount", self.out_count))
                self.inference_ms = 0.0
            else:
                should_infer = (self.current_frame_index % stride == 0) or not cached_ids
                if should_infer:
                    boxes, ids, confs = self._infer_frame(frame, min_confidence)
                    self._update_in_out_from_frame_boundary(ids, boxes, confs, self.current_frame_index, source_fps)
                    self._update_gallery_and_heatmap(frame, boxes, ids, confs)
                    cached_boxes, cached_ids, cached_confs = boxes, ids, confs
                else:
                    boxes, ids, confs = cached_boxes, cached_ids, cached_confs

            for track_id, (x1, y1, x2, y2), conf in zip(ids, boxes, confs):
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
                cvzone.putTextRect(frame, f"ID:{track_id} {conf:.2f}", (x1, y1), scale=1, thickness=1)

                trail = list(self.trajectories.get(track_id, []))
                for i in range(1, len(trail)):
                    cv2.line(frame, trail[i - 1], trail[i], (255, 120, 0), 2)

            cvzone.putTextRect(frame, f"IN: {self.in_count}", (50, 50), scale=2, thickness=2, colorR=(0, 255, 0))
            cvzone.putTextRect(frame, f"OUT: {self.out_count}", (50, 100), scale=2, thickness=2, colorR=(0, 0, 255))
            cvzone.putTextRect(frame, "Mode: Frame boundary in/out", (50, 150), scale=1.2, thickness=1, colorR=(40, 40, 40))
            cvzone.putTextRect(frame, f"Playback: {target_fps:.1f} FPS", (50, 190), scale=1.2, thickness=1, colorR=(40, 40, 40))

            self.last_frame_ts = datetime.now(timezone.utc).isoformat()
            now_perf = perf_counter()
            delta = max(1e-6, now_perf - self._last_perf_ts)
            inst_fps = 1.0 / delta
            self.fps = inst_fps if self.fps == 0 else (self.fps * 0.85 + inst_fps * 0.15)
            self._last_perf_ts = now_perf
            self.processing_load = min(100.0, (self.inference_ms / budget_ms) * 100.0)
            self.current_frame_index += 1

            self.current_video_meta = {
                "videoPath": video_path,
                "durationSec": round((frame_count / source_fps), 3) if source_fps > 0 and frame_count > 0 else 0.0,
                "sourceFps": round(source_fps, 3),
                "frameCount": frame_count,
                "currentFrame": self.current_frame_index,
                "progress": round((self.current_frame_index / frame_count), 4) if frame_count > 0 else 0.0,
                "processed": bool(processed),
                "processedAtUtc": processed.get("processedAtUtc") if processed else None,
            }

            if sio_server and (now_perf - self._last_socket_emit_ts) >= 0.2:
                self._last_socket_emit_ts = now_perf
                await sio_server.emit(
                    "tracking_update",
                    {
                        "in_count": self.in_count,
                        "out_count": self.out_count,
                        "total_identified": len(self.unique_ids_seen),
                        "events": len(self.timeline_events),
                        "processing_load": round(self.processing_load, 2),
                        "inference_ms": round(self.inference_ms, 2),
                        "fps": round(self.fps, 2),
                    },
                )

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                await asyncio.sleep(0.01)
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            await asyncio.sleep(frame_delay_s)

        self.is_running = False
        cap.release()