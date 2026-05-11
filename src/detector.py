"""
Padel Match Analyzer - Detection & Tracking Module

KEY FIXES v2:
- Ball conf threshold lowered to 0.10 (padel balls are tiny)
- Optical-flow tracking keeps ball alive when YOLO misses it
- Ball trail drawn on frame for visibility
- Player-movement-based shot fallback in classifier
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import logging

logger = logging.getLogger(__name__)


class PadelDetector:

    PERSON_CLASS        = 0
    SPORTS_BALL_CLASS   = 32
    TENNIS_RACKET_CLASS = 38

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        self.conf_threshold      = conf_threshold
        self.ball_conf_threshold = 0.10   # very low — ball is tiny & fast
        self.model = YOLO(model_path)
        logger.info(f"Loaded YOLO model: {model_path}")

        # Optical-flow state
        self._prev_gray  = None
        self._ball_pt_of = None
        self.ball_history = deque(maxlen=25)

        self.last_ball       = None
        self.ball_lost_frames = 0
        self.MAX_LOST        = 10

    def detect_frame(self, frame: np.ndarray) -> dict:
        detections = {"ball": None, "players": [], "rackets": []}

        results = self.model(frame, conf=self.ball_conf_threshold, verbose=False)[0]

        best_ball      = None
        best_ball_conf = 0.0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            det = {"bbox": (x1, y1, x2, y2), "conf": conf, "center": (cx, cy)}

            if cls_id == self.SPORTS_BALL_CLASS:
                if conf > best_ball_conf:
                    best_ball      = det
                    best_ball_conf = conf
            elif cls_id == self.PERSON_CLASS and conf >= self.conf_threshold:
                detections["players"].append(det)
            elif cls_id == self.TENNIS_RACKET_CLASS and conf >= self.conf_threshold:
                detections["rackets"].append(det)

        # Optical-flow fallback
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if best_ball is not None:
            self.ball_lost_frames = 0
            cx, cy = best_ball["center"]
            self._ball_pt_of = np.array([[cx, cy]], dtype=np.float32)
            self.ball_history.append((cx, cy))
            self.last_ball     = best_ball
            detections["ball"] = best_ball

        elif self._prev_gray is not None and self._ball_pt_of is not None:
            new_pt, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray,
                self._ball_pt_of.reshape(-1, 1, 2), None,
                winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
            )
            if status is not None and status[0][0] == 1:
                nx, ny = int(new_pt[0][0][0]), int(new_pt[0][0][1])
                h, w = frame.shape[:2]
                if 0 < nx < w and 0 < ny < h:
                    self._ball_pt_of = np.array([[nx, ny]], dtype=np.float32)
                    self.ball_history.append((nx, ny))
                    self.ball_lost_frames += 1
                    if self.ball_lost_frames <= self.MAX_LOST:
                        r = 12
                        synth = {
                            "bbox": (nx-r, ny-r, nx+r, ny+r),
                            "conf": 0.25,
                            "center": (nx, ny),
                            "tracked": True
                        }
                        self.last_ball     = synth
                        detections["ball"] = synth
            else:
                self.ball_lost_frames += 1
        else:
            self.ball_lost_frames += 1

        self._prev_gray = gray

        # Assign player IDs
        fw = frame.shape[1]
        for player in detections["players"]:
            cx = player["center"][0]
            player["id"]   = 1 if cx < fw // 2 else 2
            player["side"] = "left" if cx < fw // 2 else "right"

        return detections

    def draw_detections(self, frame: np.ndarray,
                        detections: dict,
                        shot_info: dict = None) -> np.ndarray:
        frame = frame.copy()

        # Ball + trail
        if detections["ball"]:
            x1, y1, x2, y2 = detections["ball"]["bbox"]
            conf    = detections["ball"]["conf"]
            tracked = detections["ball"].get("tracked", False)
            color   = (0, 200, 255) if tracked else (0, 255, 255)
            label   = f"Ball~{conf:.2f}" if tracked else f"Ball {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
            cx, cy = detections["ball"]["center"]
            cv2.circle(frame, (cx, cy), 6, color, -1)
            pts = list(self.ball_history)
            for i in range(1, len(pts)):
                alpha = i / max(len(pts), 1)
                tc = (int(color[0]*alpha), int(color[1]*alpha), int(color[2]*alpha))
                cv2.line(frame, pts[i-1], pts[i], tc, 2)

        # Players
        colors = {1: (0, 220, 0), 2: (220, 0, 220)}
        for player in detections["players"]:
            x1, y1, x2, y2 = player["bbox"]
            pid   = player["id"]
            color = colors.get(pid, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"P{pid} {player['conf']:.2f}", (x1, max(y1-8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

        # Rackets
        for racket in detections["rackets"]:
            x1, y1, x2, y2 = racket["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
            cv2.putText(frame, f"Racket {racket['conf']:.2f}", (x1, max(y1-8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 165, 0), 2)

        # Shot overlay
        if shot_info and shot_info.get("shot_type") not in ("unknown", None):
            stype  = shot_info["shot_type"].upper().replace("_", "/")
            player = shot_info.get("player_id", "?")
            cv2.rectangle(frame, (8, 8), (300, 82), (0, 0, 0), -1)
            cv2.rectangle(frame, (8, 8), (300, 82), (0, 200, 255), 2)
            cv2.putText(frame, f"Shot: {stype}", (16, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)
            cv2.putText(frame, f"Player: {player}", (16, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 200), 1)

        return frame
