from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trackvision.tracking import process_video


def main():
    parser = argparse.ArgumentParser(description="Compare ByteTrack and BoT-SORT on the same video and detector.")
    parser.add_argument("--video", required=True, help="Path to the same video for both trackers")
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    outdir = ROOT / "outputs" / "tracker_comparison"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tracker in ("bytetrack.yaml", "botsort.yaml"):
        name = tracker.replace(".yaml", "")
        summary = process_video(args.video, str(outdir / f"{name}.mp4"), str(outdir / f"{name}.csv"),
                                tracker=tracker, conf=args.confidence, max_frames=args.max_frames,
                                max_width=args.width,
                                preprocessing_steps=["Median denoising", "CLAHE", "Unsharp masking"])
        rows.append({k: v for k, v in summary.items() if not k.startswith("output_")})
        print(f"{name}: {summary['fps_processing']:.2f} FPS, {summary['tracked_ids_seen']} IDs, {summary['detections']} detections")
    with (outdir / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved side-by-side diagnostic runs to: {outdir}")
    print("Reminder: FPS and ID counts are not IDF1/MOTA/HOTA. Use labelled tracking ground truth for those metrics.")

if __name__ == "__main__": main()
