# 🎾 Tennis Analytics

AI-powered padel match video analysis — detects the **ball**, **rackets**, and **players**, then classifies shots into **Forehand**, **Backhand**, and **Serve/Smash** using YOLOv8 + rule-based trajectory analysis.

---

## 📁 Project Structure

```
padel_analysis/
├── inference.py              ← Main entry point: run on any video
├── train.py                  ← Training / frame extraction script
├── requirements.txt
├── README.md
├── src/
│   ├── detector.py           ← YOLOv8 detection & tracking
│   ├── shot_classifier.py    ← Rule-based shot classification
│   ├── output_writer.py      ← JSON + CSV output
│   └── dashboard.py          ← Live analytics overlay on video
├── data/
│   └── samples/              ← Put your input videos here
├── models/                   ← Trained weights saved here
└── output/                   ← Annotated video + JSON/CSV results
```

---

## ⚙️ Setup

### 1. Clone / Download the repo

```bash
git clone https://github.com/sahkanu34/tennis_analytics.git
cd tennis_analytics
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU (optional but faster):** If you have an NVIDIA GPU with CUDA, uncomment the `torch+cu118` lines in `requirements.txt` and reinstall.

---

## 🚀 Quick Start — No Training Needed

The pretrained YOLOv8 (COCO) already detects people, sports balls, and tennis rackets — perfect for padel.

### Step 1 — Verify pretrained model

```bash
python train.py --pretrained-only
```

### Step 2 — Run inference on your video

```bash
python inference.py \
  --input  data/samples/input_sample_video.mp4 \
  --output output/inference_output.mp4
```

That's it! You'll get:

| File                                  | Description                                          |
| ------------------------------------- | ---------------------------------------------------- |
| `output/inference_output.mp4`       | Annotated video with bounding boxes + live analytics |
| `output/shot_predictions_<ts>.json` | Structured JSON with all detected shots              |
| `output/shot_predictions_<ts>.csv`  | CSV version for easy analysis                        |

---

## 🎓 Training on Custom Data (Optional)

Training improves accuracy if you have labeled padel footage.

### Option A — Extract frames for labeling

```bash
python train.py --extract-frames \
  --video data/samples/input_sample_video.mp4 \
  --frames-dir data/frames_to_label \
  --every-n 10
```

Then label the frames with [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com/) using these classes:

| Class ID | Label  |
| -------- | ------ |
| 0        | ball   |
| 1        | player |
| 2        | racket |

Export in **YOLO format** and place in `data/padel_dataset/`.

### Option B — Fine-tune YOLOv8

```bash
python train.py \
  --data   data/padel_dataset/dataset.yaml \
  --epochs 50 \
  --model-size n          # n=fastest, s/m=more accurate
```

Best weights are saved to `models/padel_yolov8/weights/best.pt`.

### Option C — Use your fine-tuned model for inference

```bash
python inference.py \
  --input  data/samples/input_sample_video.mp4 \
  --output output/inference_output.mp4 \
  --model  models/padel_yolov8/weights/best.pt
```

---

## 🖥️ CLI Reference

### `inference.py`

| Flag                  | Default                         | Description                    |
| --------------------- | ------------------------------- | ------------------------------ |
| `--input` / `-i`  | *(required)*                  | Input video path               |
| `--output` / `-o` | `output/inference_output.mp4` | Output video path              |
| `--output-dir`      | `output/`                     | Directory for JSON/CSV         |
| `--model`           | `yolov8n.pt`                  | YOLO weights                   |
| `--conf`            | `0.4`                         | Detection confidence (0–1)    |
| `--skip`            | `1`                           | Process every Nth frame        |
| `--max-frames`      | *(all)*                       | Limit frames (for quick tests) |

### `train.py`

| Mode flag             | Description                             |
| --------------------- | --------------------------------------- |
| `--pretrained-only` | Download & verify COCO pretrained model |
| `--extract-frames`  | Extract frames from video for labeling  |
| `--data YAML`       | Fine-tune on labeled dataset            |

---

## 📊 Output Format

### JSON

```json
{
  "metadata": { "video_info": {...}, "model": "YOLOv8 + Rule-based Classifier" },
  "analytics": {
    "total_shots": 42,
    "shot_counts": { "forehand": 18, "backhand": 15, "serve_smash": 9 },
    "shot_percentages": { "forehand": 42.9, "backhand": 35.7, "serve_smash": 21.4 }
  },
  "shots": [
    {
      "frame": 120,
      "timestamp_sec": 4.0,
      "shot_type": "forehand",
      "confidence": 0.72,
      "player": 1,
      "ball_position": { "x": 340, "y": 280 },
      "ball_speed_px_per_frame": 18.4,
      "ball_direction": { "vx": 14.2, "vy": -3.1 }
    }
  ]
}
```

### CSV columns

`frame_idx, timestamp_sec, shot_type, confidence, player_id, ball_x, ball_y, ball_speed, direction_vx, direction_vy`

---

## 🧠 Methodology

### Detection

- **YOLOv8** (Ultralytics) runs on every frame
- Classes detected: `person` → player, `sports ball` → ball, `tennis racket` → racket
- Players are assigned IDs based on their horizontal court position (left = P1, right = P2)

### Shot Classification (Rule-Based)

1. **Ball trajectory buffer** — stores last 15 ball positions
2. **Direction change detection** — sign-flip in horizontal velocity = contact event
3. **Shot type rules:**
   - **Serve/Smash** — high ball (top 35% of frame) + fast + downward motion
   - **Forehand / Backhand** — determined by ball position relative to player's body side
4. **Player attribution** — closest player to ball at contact frame

### Bonus Features ✅

- **Live analytics overlay** on output video (shot counts + bar chart)
- **Rule-based direction & bounce logic** (ball direction vectors stored in JSON)
- **Structured JSON + CSV output** with timestamps

---

## 🔧 Improvements To Make

1. **Deep learning shot classifier** — replace rule-based logic with a trained CNN/RNN on pose keypoints
2. **ByteTrack / DeepSORT** — persistent player IDs across occlusions
3. **Court homography** — map pixel positions to real-world court coordinates
4. **Bounce detection** — detect ball→court contacts using trajectory curvature
5. **Custom padel ball model** — fine-tune on padel-specific ball annotations (smaller, faster)
6. **Web dashboard** — FastAPI + React frontend to upload videos and browse results

---

## 📦 Submission

| Item                        | Status                                                         |
| --------------------------- | -------------------------------------------------------------- |
| GitHub Repo (clean code)    | ✅                                                             |
| README + setup instructions | ✅                                                             |
| `requirements.txt`        | ✅                                                             |
| Annotated output video      | ✅`output/inference_output.mp4`                              |
| JSON output                 | ✅`output/shot_predictions_*.json`                           |
| CSV output                  | ✅`output/shot_predictions_*.csv`                            |
| Model weights               | Upload `models/padel_yolov8/weights/best.pt` to Google Drive |

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **YOLOv8** (Ultralytics) — object detection
- **OpenCV** — video I/O and annotation
- **NumPy / Pandas** — trajectory math and data handling
- **tqdm** — progress bars

---

## 📄 License

MIT License — free to use, modify, and distribute.
