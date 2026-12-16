from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trackvision.processing import preprocess


def main():
    parser = argparse.ArgumentParser(description="Local webcam pedestrian segmentation and tracking.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--tracker", choices=["bytetrack.yaml", "botsort.yaml"], default="bytetrack.yaml")
    parser.add_argument("--model", default="yolo11n-seg.pt")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--median", action="store_true")
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--sharpen", action="store_true")
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc
    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened(): raise SystemExit(f"Cannot open webcam index {args.camera}.")
    steps = []
    if args.median: steps.append("Median denoising")
    if args.clahe: steps.append("CLAHE")
    if args.sharpen: steps.append("Unsharp masking")
    print("Press Q to quit webcam tracking.")
    while True:
        ok, frame = cap.read()
        if not ok: break
        h, w = frame.shape[:2]
        if w > args.width:
            frame = cv2.resize(frame, (args.width, int(h * args.width / w)), interpolation=cv2.INTER_AREA)
        processed = preprocess(frame, steps)
        result = model.track(processed, persist=True, tracker=args.tracker, classes=[0], conf=0.25, verbose=False)[0]
        annotated = result.plot()
        cv2.imshow("TRACKVISION - webcam", annotated)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
