"""
Object Detection & Tracking
============================
- YOLOv8 (ultralytics) for object detection
- SORT algorithm for object tracking
- OpenCV for video input/output
- Works with webcam OR video file
- 100% Free & Open Source
"""

import cv2
import numpy as np
import argparse
from ultralytics import YOLO
from sort import Sort  # pip install sort-tracker

# ─────────────────────────────────────────────
# CONFIGURATION — Edit these as needed
# ─────────────────────────────────────────────
CONFIG = {
    "model"        : "yolov8n.pt",   # yolov8n=fastest, yolov8s/m/l/x=more accurate
    "source"       : 0,              # 0 = webcam, or "path/to/video.mp4"
    "confidence"   : 0.4,            # Detection confidence threshold (0–1)
    "iou_threshold": 0.45,           # IOU threshold for NMS
    "max_age"      : 30,             # SORT: frames to keep lost track alive
    "min_hits"     : 3,              # SORT: min detections before track confirmed
    "iou_tracker"  : 0.3,            # SORT: IOU threshold for tracker matching
    "show_fps"     : True,           # Show FPS on screen
    "save_output"  : False,          # Save output video to file
    "output_path"  : "output.mp4",   # Output file path (if save_output=True)
}

# ─────────────────────────────────────────────
# COLORS — one unique color per track ID
# ─────────────────────────────────────────────
np.random.seed(42)
COLORS = np.random.randint(50, 255, size=(200, 3), dtype=np.uint8)

def get_color(track_id):
    return tuple(int(c) for c in COLORS[int(track_id) % 200])


# ─────────────────────────────────────────────
# DRAW BOUNDING BOX with Label + Track ID
# ─────────────────────────────────────────────
def draw_box(frame, x1, y1, x2, y2, track_id, label, confidence):
    color = get_color(track_id)

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    text = f"ID:{track_id} {label} {confidence:.0%}"
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, y1 - th - baseline - 6), (x1 + tw + 4, y1), color, -1)

    # Label text
    cv2.putText(frame, text, (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return frame


# ─────────────────────────────────────────────
# DRAW HUD (FPS + Object Count)
# ─────────────────────────────────────────────
def draw_hud(frame, fps, num_objects):
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)
    cv2.putText(frame, f"Objects Tracked: {num_objects}", (w - 230, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, "YOLOv8 + SORT  |  Press Q to quit", (w // 2 - 160, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return frame


# ─────────────────────────────────────────────
# MAIN DETECTION + TRACKING LOOP
# ─────────────────────────────────────────────
def run(source=None, confidence=None):
    source = source if source is not None else CONFIG["source"]
    confidence = confidence if confidence is not None else CONFIG["confidence"]

    # Load YOLOv8 model (auto-downloads on first run)
    print(f"\n[INFO] Loading YOLOv8 model: {CONFIG['model']} ...")
    model = YOLO(CONFIG["model"])
    class_names = model.names  # {0: 'person', 1: 'bicycle', ...}
    print(f"[INFO] Model loaded. {len(class_names)} classes available.")

    # Initialize SORT tracker
    tracker = Sort(
        max_age=CONFIG["max_age"],
        min_hits=CONFIG["min_hits"],
        iou_threshold=CONFIG["iou_tracker"]
    )

    # Open video source
    print(f"[INFO] Opening source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("[ERROR] Cannot open video source. Check webcam or file path.")
        return

    # Optional: video writer
    writer = None
    if CONFIG["save_output"]:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(CONFIG["output_path"], fourcc, fps_in, (w, h))
        print(f"[INFO] Saving output to: {CONFIG['output_path']}")

    print("[INFO] Starting detection. Press 'Q' to quit.\n")

    # FPS timer
    prev_time = cv2.getTickCount()
    fps = 0.0

    # Detection class confidence store
    det_confidence_map = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream or cannot read frame.")
            break

        # ── YOLO Detection ──────────────────────────────
        results = model(frame,
                        conf=confidence,
                        iou=CONFIG["iou_threshold"],
                        verbose=False)[0]

        # Parse detections → [x1, y1, x2, y2, score, class_id]
        detections = []
        detection_classes = {}

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0])
            cls_id = int(box.cls[0])
            detections.append([x1, y1, x2, y2, score])
            detection_classes[len(detections) - 1] = (cls_id, score)

        # ── SORT Tracking ────────────────────────────────
        dets_np = np.array(detections) if detections else np.empty((0, 5))
        tracked_objects = tracker.update(dets_np)

        # Map tracked boxes back to class names
        # (SORT doesn't preserve class — match by IOU)
        def best_class_for_track(tx1, ty1, tx2, ty2):
            best_iou, best_cls, best_conf = 0, "object", 0.0
            for i, det in enumerate(detections):
                dx1, dy1, dx2, dy2, dscore = det
                inter_x1 = max(tx1, dx1); inter_y1 = max(ty1, dy1)
                inter_x2 = min(tx2, dx2); inter_y2 = min(ty2, dy2)
                inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                union = ((tx2-tx1)*(ty2-ty1) + (dx2-dx1)*(dy2-dy1) - inter)
                iou = inter / union if union > 0 else 0
                if iou > best_iou:
                    best_iou = iou
                    cls_id, conf = detection_classes[i]
                    best_cls = class_names.get(cls_id, f"class{cls_id}")
                    best_conf = conf
            return best_cls, best_conf

        # ── Draw Results ─────────────────────────────────
        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = map(int, obj)
            label, conf = best_class_for_track(x1, y1, x2, y2)
            frame = draw_box(frame, x1, y1, x2, y2, track_id, label, conf)

        # ── FPS Calculation ──────────────────────────────
        curr_time = cv2.getTickCount()
        fps = cv2.getTickFrequency() / (curr_time - prev_time)
        prev_time = curr_time

        # ── HUD Overlay ──────────────────────────────────
        if CONFIG["show_fps"]:
            frame = draw_hud(frame, fps, len(tracked_objects))

        # ── Display ──────────────────────────────────────
        cv2.imshow("Object Detection & Tracking  [YOLOv8 + SORT]", frame)

        if writer:
            writer.write(frame)

        # Press Q or ESC to quit
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            print("[INFO] Quit signal received.")
            break

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 + SORT Object Tracker")
    parser.add_argument("--source", default=None,
                        help="0 for webcam, or path to video file")
    parser.add_argument("--conf", type=float, default=None,
                        help="Detection confidence threshold (e.g. 0.4)")
    args = parser.parse_args()

    src = int(args.source) if args.source and args.source.isdigit() else args.source
    run(source=src, confidence=args.conf)
