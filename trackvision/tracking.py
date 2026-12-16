from __future__ import annotations
import csv
import time
from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
from .processing import preprocess


def _draw_result(frame, result, trails):
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return canvas, []
    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(ids))
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None
    rows = []
    for i, (box, track_id, confidence) in enumerate(zip(xyxy, ids, confs)):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (0, 190, 255) if track_id is None else ((int(track_id) * 67) % 255, (int(track_id) * 131) % 255, (int(track_id) * 197) % 255)
        if masks is not None and i < len(masks):
            m = cv2.resize(masks[i].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5
            overlay = canvas.copy()
            overlay[m] = color
            canvas = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"Person {track_id if track_id is not None else '?'} | {confidence:.2f}"
        cv2.putText(canvas, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if track_id is not None:
            trails[track_id].append((cx, cy))
            pts = np.array(trails[track_id], dtype=np.int32).reshape((-1, 1, 2))
            if len(pts) > 1:
                cv2.polylines(canvas, [pts], False, color, 2)
        rows.append({"track_id": track_id, "confidence": float(confidence), "x1": x1, "y1": y1, "x2": x2, "y2": y2, "center_x": cx, "center_y": cy})
    return canvas, rows


def process_video(input_path: str, output_path: str, csv_path: str, tracker: str = "bytetrack.yaml",
                  model_name: str = "yolo11n-seg.pt", conf: float = 0.25, max_frames: int = 600,
                  max_width: int = 960, preprocessing_steps: list[str] | None = None,
                  progress_callback=None) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is missing. Install requirements.txt first.") from exc
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the uploaded video.")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    count_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_width / max(width, 1))
    out_w, out_h = max(2, int(width * scale)), max(2, int(height * scale))
    out_w -= out_w % 2; out_h -= out_h % 2
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output MP4. Check write permissions / codec support.")
    model = YOLO(model_name)
    trails = defaultdict(lambda: deque(maxlen=30))
    frame_idx = 0
    rows_out = []
    unique_ids = set()
    start = time.perf_counter()
    steps = preprocessing_steps or []
    try:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            processed = preprocess(frame, steps)
            result = model.track(processed, persist=True, tracker=tracker, classes=[0], conf=conf, verbose=False)[0]
            annotated, detections = _draw_result(processed, result, trails)
            cv2.putText(annotated, f"TRACKVISION | frame {frame_idx + 1}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(annotated)
            for item in detections:
                item["frame"] = frame_idx
                rows_out.append(item)
                if item["track_id"] is not None:
                    unique_ids.add(int(item["track_id"]))
            frame_idx += 1
            if progress_callback and (frame_idx % 2 == 0 or frame_idx == max_frames):
                progress_callback(min(1.0, frame_idx / max(1, min(count_in, max_frames))))
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - start
    if rows_out:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(rows_out)
    track_frames = defaultdict(set)
    for row in rows_out:
        if row["track_id"] is not None:
            track_frames[int(row["track_id"])].add(int(row["frame"]))
    track_lengths = [len(frames) for frames in track_frames.values()]
    return {
        "frames_processed": frame_idx,
        "input_frames": count_in,
        "fps_processing": frame_idx / elapsed if elapsed > 0 else 0.0,
        "video_fps": float(fps_in),
        "processing_seconds": elapsed,
        "tracked_ids_seen": len(unique_ids),
        "detections": len(rows_out),
        "mean_track_length_frames": float(np.mean(track_lengths)) if track_lengths else 0.0,
        "max_track_length_frames": int(max(track_lengths)) if track_lengths else 0,
        "tracker": tracker,
        "model": model_name,
        "output_video": output_path,
        "output_csv": csv_path,
    }
