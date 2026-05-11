#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  Padel Match Analyzer — Quick-Start Script
#  Usage: bash run.sh <input_video_path>
# ─────────────────────────────────────────────────────────────────────────────

set -e

INPUT="${1:-data/samples/input_sample_video.mp4}"

echo ""
echo "========================================================"
echo "   🎾 Padel Match Analyzer"
echo "========================================================"
echo ""

# 1. Create venv if not exists
if [ ! -d "venv" ]; then
  echo "→ Creating virtual environment ..."
  python3 -m venv venv
fi

# 2. Activate
source venv/bin/activate || source venv/Scripts/activate

# 3. Install deps
echo "→ Installing dependencies ..."
pip install -q -r requirements.txt

# 4. Verify pretrained model
echo "→ Verifying pretrained YOLOv8 model ..."
python train.py --pretrained-only

# 5. Run inference
echo "→ Running inference on: $INPUT"
python inference.py \
  --input  "$INPUT" \
  --output output/inference_output.mp4 \
  --conf   0.4

echo ""
echo "========================================================"
echo "  ✅ Analysis complete!"
echo "  📹 Video  → output/inference_output.mp4"
echo "  📄 JSON   → output/shot_predictions_*.json"
echo "  📊 CSV    → output/shot_predictions_*.csv"
echo "========================================================"
echo ""
