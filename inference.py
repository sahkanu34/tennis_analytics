"""
Padel Match Analyzer — Main Inference Pipeline
Processes input video and produces annotated output video + JSON/CSV results
"""

import cv2
import os
import sys
import argparse
import logging
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.detector import PadelDetector
from src.shot_classifier import ShotClassifier
from src.output_writer import OutputWriter
from src.dashboard import DashboardOverlay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger("padel_analyzer")


def analyze_video(
    input_path: str,
    output_video_path: str,
    output_dir: str = "output",
    model_path: str = "yolov8n.pt",
    conf: float = 0.4,
    skip_frames: int = 1,
    max_frames: int = None
) -> dict:
    """
    Full analysis pipeline.

    Args:
        input_path:        Path to input video
        output_video_path: Path for annotated output video
        output_dir:        Directory for JSON/CSV outputs
        model_path:        YOLOv8 model weights path
        conf:              Detection confidence threshold (0–1)
        skip_frames:       Process every Nth frame (1 = all frames)
        max_frames:        Stop after this many frames (None = full video)

    Returns:
        dict with paths and analytics
    """
    # ── Open video ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps

    logger.info(f"Video: {input_path}")
    logger.info(f"  Resolution : {width}×{height}")
    logger.info(f"  FPS        : {fps:.2f}")
    logger.info(f"  Frames     : {total_frames}  ({duration_sec:.1f}s)")

    # ── Output video writer ──────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # ── Components ───────────────────────────────────────────────────────────
    detector   = PadelDetector(model_path=model_path, conf_threshold=conf)
    classifier = ShotClassifier(buffer_size=15)
    dashboard  = DashboardOverlay()
    out_writer = OutputWriter(output_dir=output_dir)

    video_info = {
        "source": os.path.basename(input_path),
        "width": width, "height": height,
        "fps": fps, "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2)
    }

    process_until = min(total_frames, max_frames) if max_frames else total_frames
    last_shot_info = {"shot_type": "unknown"}

    # ── Frame loop ──────────────────────────────────────────────────────────
    logger.info("Starting frame processing …")
    with tqdm(total=process_until, unit="frame", desc="Analyzing") as pbar:
        frame_idx = 0
        while frame_idx < process_until:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % skip_frames == 0:
                # 1. Detect objects
                detections = detector.detect_frame(frame)

                # 2. Classify shot
                shot_info = classifier.update(frame_idx, detections)
                if shot_info["shot_type"] != "unknown":
                    last_shot_info = shot_info

                # 3. Draw detections + shot label
                annotated = detector.draw_detections(frame, detections, last_shot_info)

                # 4. Draw analytics dashboard
                analytics = classifier.get_analytics()
                annotated = dashboard.draw(annotated, analytics, frame_idx, fps)

                writer.write(annotated)
            else:
                writer.write(frame)  # write original frame for skipped

            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()

    # ── Save outputs ─────────────────────────────────────────────────────────
    analytics = classifier.get_analytics()
    shot_log  = classifier.shot_log

    json_path = out_writer.save_json(shot_log, analytics, video_info)
    csv_path  = out_writer.save_csv(shot_log)
    out_writer.print_summary(analytics, json_path, csv_path)

    logger.info(f"Annotated video saved: {output_video_path}")

    return {
        "output_video": output_video_path,
        "json_output":  json_path,
        "csv_output":   csv_path,
        "analytics":    analytics
    }


# ────────────────────────────────────────────────────────────────────────────
#  CLI entry point
# ────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Padel Match Analyzer — detect and classify shots in a match video"
    )
    parser.add_argument("--input",  "-i", required=True,  help="Path to input video file")
    parser.add_argument("--output", "-o", default="output/inference_output.mp4",
                        help="Path for annotated output video (default: output/inference_output.mp4)")
    parser.add_argument("--output-dir", default="output",
                        help="Directory for JSON/CSV files (default: output/)")
    parser.add_argument("--model",  default="yolov8n.pt",
                        help="YOLOv8 weights: yolov8n.pt | yolov8s.pt | yolov8m.pt (default: yolov8n.pt)")
    parser.add_argument("--conf",   type=float, default=0.4,
                        help="Detection confidence threshold 0–1 (default: 0.4)")
    parser.add_argument("--skip",   type=int,   default=1,
                        help="Process every Nth frame — use 2 to halve compute (default: 1)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop after N frames (for quick tests)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = analyze_video(
        input_path=args.input,
        output_video_path=args.output,
        output_dir=args.output_dir,
        model_path=args.model,
        conf=args.conf,
        skip_frames=args.skip,
        max_frames=args.max_frames
    )
    print(f"\n✅ Done! Output video → {results['output_video']}")
