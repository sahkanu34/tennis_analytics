"""
Padel YOLOv8 Training Script
Fine-tunes YOLOv8 on a custom padel dataset.

If you don't have a labeled dataset yet, this script also shows how to:
  1. Use the pre-trained COCO model directly (no training needed)
  2. Create a minimal dataset from your input video using auto-labeling

Usage examples:
  # Quick start — no training needed (uses pretrained COCO weights):
  python train.py --pretrained-only

  # Fine-tune on your own labeled dataset:
  python train.py --data data/padel_dataset/dataset.yaml --epochs 50

  # Auto-extract frames from input video for labeling:
  python train.py --extract-frames --video data/samples/input_sample_video.mp4
"""

import os
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("padel_trainer")


# ── Frame extractor (for building a custom dataset) ─────────────────────────
def extract_frames(video_path: str, output_dir: str, every_n: int = 10):
    """
    Extract frames from a video for manual labeling.

    Args:
        video_path: Source video
        output_dir: Where to save frames
        every_n:    Save every Nth frame
    """
    import cv2

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    logger.info(f"Extracting frames from {video_path} (every {every_n} frames)")

    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if i % every_n == 0:
            fname = os.path.join(output_dir, f"frame_{i:06d}.jpg")
            cv2.imwrite(fname, frame)
            saved += 1

    cap.release()
    logger.info(f"Saved {saved} frames to: {output_dir}")
    print(f"\n✅ Frames saved to: {output_dir}")
    print("   Next steps:")
    print("   1. Open these frames in a labeling tool (e.g. LabelImg or Roboflow)")
    print("   2. Label: ball (class 0), player (class 1), racket (class 2)")
    print("   3. Export in YOLO format → place in data/padel_dataset/")
    print("   4. Re-run: python train.py --data data/padel_dataset/dataset.yaml\n")


# ── Dataset YAML generator ────────────────────────────────────────────────
def create_dataset_yaml(dataset_dir: str):
    """Create a dataset.yaml if it doesn't exist."""
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    if os.path.exists(yaml_path):
        return yaml_path

    content = f"""# Padel Dataset Configuration
path: {os.path.abspath(dataset_dir)}
train: images/train
val:   images/val
test:  images/test   # optional

nc: 3   # number of classes
names:
  0: ball
  1: player
  2: racket
"""
    os.makedirs(dataset_dir, exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(content)

    logger.info(f"Created dataset.yaml: {yaml_path}")
    return yaml_path


# ── Training ─────────────────────────────────────────────────────────────────
def train(
    data_yaml: str,
    model_size: str = "n",        # n / s / m / l / x
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "models",
    name: str = "padel_yolov8",
    resume: bool = False
):
    """
    Fine-tune YOLOv8 on the padel dataset.

    Args:
        data_yaml:  Path to dataset.yaml
        model_size: YOLOv8 variant — n(ano) is fastest; m(edium) is more accurate
        epochs:     Number of training epochs
        imgsz:      Input image size (pixels)
        batch:      Batch size (-1 = auto)
        project:    Directory to store run results
        name:       Run name (subfolder under project/)
        resume:     Resume from last checkpoint
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    base_weights = f"yolov8{model_size}.pt"
    logger.info(f"Starting training with: {base_weights}")
    logger.info(f"Dataset: {data_yaml}")
    logger.info(f"Epochs: {epochs}  |  Batch: {batch}  |  ImgSz: {imgsz}")

    model = YOLO(base_weights)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        resume=resume,
        patience=15,            # early stopping
        save=True,
        save_period=10,         # save checkpoint every 10 epochs
        plots=True,             # generate training plots
        val=True,
        verbose=True
    )

    best_weights = Path(project) / name / "weights" / "best.pt"
    logger.info(f"\n✅ Training complete!")
    logger.info(f"   Best weights: {best_weights}")
    logger.info(f"\n   To run inference with your custom model:")
    logger.info(f"   python inference.py --input <video> --model {best_weights}")

    return str(best_weights)


# ── Pretrained-only mode ─────────────────────────────────────────────────────
def pretrained_only():
    """Skip training — verify COCO pretrained model works for padel."""
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    logger.info("Loading pretrained YOLOv8n (COCO) …")
    model = YOLO("yolov8n.pt")  # downloads if not cached
    logger.info("✅ Pretrained model ready.")
    print("\n" + "="*55)
    print("  PRETRAINED MODEL READY")
    print("="*55)
    print("  The COCO-pretrained YOLOv8 can detect:")
    print("    • People  (class 0)  → maps to 'player'")
    print("    • Sports ball (32)   → maps to 'ball'")
    print("    • Tennis racket (38) → maps to 'racket'")
    print()
    print("  Run inference now:")
    print("    python inference.py --input data/samples/input_sample_video.mp4")
    print("="*55 + "\n")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Padel YOLOv8 Training Script")

    # Modes
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pretrained-only", action="store_true",
                       help="Skip training; use COCO pretrained weights as-is")
    group.add_argument("--extract-frames",  action="store_true",
                       help="Extract frames from --video for labeling")
    group.add_argument("--data", metavar="YAML",
                       help="Path to dataset.yaml — triggers fine-tuning")

    # Shared args
    p.add_argument("--video",  default="data/samples/input_sample_video.mp4",
                   help="Source video for --extract-frames")
    p.add_argument("--frames-dir", default="data/frames_to_label",
                   help="Output dir for extracted frames")
    p.add_argument("--every-n", type=int, default=10,
                   help="Extract every Nth frame (default: 10)")

    # Training hyper-params
    p.add_argument("--model-size", default="n", choices=["n","s","m","l","x"],
                   help="YOLOv8 model size (default: n)")
    p.add_argument("--epochs",  type=int, default=50)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--project", default="models")
    p.add_argument("--name",    default="padel_yolov8")
    p.add_argument("--resume",  action="store_true",
                   help="Resume from last checkpoint")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.pretrained_only:
        pretrained_only()

    elif args.extract_frames:
        extract_frames(args.video, args.frames_dir, args.every_n)

    elif args.data:
        train(
            data_yaml=args.data,
            model_size=args.model_size,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            project=args.project,
            name=args.name,
            resume=args.resume
        )
