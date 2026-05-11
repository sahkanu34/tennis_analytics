"""
Padel Shot Classifier v2

KEY FIXES:
- No longer relies ONLY on ball detection (which is unreliable)
- PRIMARY signal: sudden player arm/body movement (racket swing gesture)
- SECONDARY signal: ball direction change
- Much lower speed threshold (was 15, now 3)
- Shorter cooldown between shots (30 frames → 18 frames)
- Forehand/Backhand determined by player side + ball direction
"""

import numpy as np
from collections import deque
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class ShotClassifier:

    SHOT_TYPES = ["forehand", "backhand", "serve_smash", "unknown"]

    def __init__(self, buffer_size: int = 20):
        self.buffer_size = buffer_size

        # Ball history: (x, y, frame_idx) or None
        self.ball_history = deque(maxlen=buffer_size)

        # Player history: {player_id: (cx, cy)}
        self.player_history = deque(maxlen=buffer_size)

        # Racket history per player: player_id -> deque of (cx,cy)
        self.racket_history: dict = {}

        self.last_shot_frame     = -60
        self.min_frames_between_shots = 18   # ~0.6s at 30fps

        self.shot_counts = {s: 0 for s in self.SHOT_TYPES}
        self.shot_log    = []

    # ── public API ────────────────────────────────────────────────────────────

    def update(self, frame_idx: int, detections: dict) -> dict:
        # Record ball
        if detections["ball"]:
            cx, cy = detections["ball"]["center"]
            self.ball_history.append((cx, cy, frame_idx))
        else:
            self.ball_history.append(None)

        # Record player positions
        ppos = {}
        for p in detections["players"]:
            ppos[p["id"]] = p["center"]
        self.player_history.append(ppos)

        # Record racket positions
        for racket in detections["rackets"]:
            # Associate racket with closest player
            pid = self._racket_owner(racket, detections["players"])
            if pid not in self.racket_history:
                self.racket_history[pid] = deque(maxlen=self.buffer_size)
            self.racket_history[pid].append((racket["center"], frame_idx))

        if frame_idx - self.last_shot_frame < self.min_frames_between_shots:
            return self._null_shot(frame_idx)

        # Try both detection strategies
        shot = self._detect_via_ball(frame_idx, detections)
        if shot["shot_type"] == "unknown":
            shot = self._detect_via_player_movement(frame_idx, detections)

        if shot["shot_type"] != "unknown":
            self.last_shot_frame = frame_idx
            self.shot_counts[shot["shot_type"]] += 1
            self.shot_log.append(shot)
            logger.info(f"Frame {frame_idx}: {shot['shot_type']} by Player {shot['player_id']}")

        return shot

    def get_analytics(self) -> dict:
        total = sum(v for k, v in self.shot_counts.items() if k != "unknown")
        return {
            "total_shots": total,
            "shot_counts": {k: v for k, v in self.shot_counts.items() if k != "unknown"},
            "shot_percentages": {
                k: round(v / total * 100, 1) if total > 0 else 0
                for k, v in self.shot_counts.items() if k != "unknown"
            }
        }

    # ── strategy 1: ball trajectory ──────────────────────────────────────────

    def _detect_via_ball(self, frame_idx: int, detections: dict) -> dict:
        ball_pts = [b for b in self.ball_history if b is not None]
        if len(ball_pts) < 4:
            return self._null_shot(frame_idx)

        # Velocity vectors
        vels = [(ball_pts[i][0]-ball_pts[i-1][0],
                 ball_pts[i][1]-ball_pts[i-1][1])
                for i in range(1, len(ball_pts))]

        avg_vx = float(np.mean([v[0] for v in vels]))
        avg_vy = float(np.mean([v[1] for v in vels]))
        speed  = np.sqrt(avg_vx**2 + avg_vy**2)

        if speed < 3.0:   # was 5.0 — much lower threshold now
            return self._null_shot(frame_idx)

        # Direction change (sign flip in x or y)
        if len(vels) >= 4:
            recent_vx = np.mean([v[0] for v in vels[-2:]])
            old_vx    = np.mean([v[0] for v in vels[:2]])
            dir_changed = (recent_vx * old_vx < 0)
        else:
            dir_changed = speed > 10  # fast enough = probably a hit

        if not dir_changed and speed < 8:
            return self._null_shot(frame_idx)

        pid   = self._find_closest_player(ball_pts[-1], detections)
        stype, conf = self._classify_shot_type(
            ball_pts, avg_vx, avg_vy, speed, pid, detections, frame_idx
        )
        ball_pos = (ball_pts[-1][0], ball_pts[-1][1])

        return {
            "shot_type":  stype,
            "confidence": round(conf, 2),
            "player_id":  pid,
            "frame_idx":  frame_idx,
            "ball_speed": round(float(speed), 2),
            "ball_pos":   ball_pos,
            "direction":  {"vx": round(avg_vx, 2), "vy": round(avg_vy, 2)},
            "method":     "ball_trajectory"
        }

    # ── strategy 2: player/racket movement ───────────────────────────────────

    def _detect_via_player_movement(self, frame_idx: int, detections: dict) -> dict:
        """
        Detect shot from sudden large player body movement (swing).
        Works even when ball detection fails.
        """
        if len(self.player_history) < 6:
            return self._null_shot(frame_idx)

        hist = list(self.player_history)
        recent = hist[-3:]
        older  = hist[-6:-3]

        # For each player, check if there's a big sudden movement
        for pid in [1, 2]:
            r_positions = [h.get(pid) for h in recent if h.get(pid)]
            o_positions = [h.get(pid) for h in older  if h.get(pid)]

            if len(r_positions) < 2 or len(o_positions) < 2:
                continue

            # Average movement speed in recent vs older frames
            def avg_speed(positions):
                if len(positions) < 2:
                    return 0.0
                speeds = [np.sqrt((positions[i][0]-positions[i-1][0])**2 +
                                  (positions[i][1]-positions[i-1][1])**2)
                          for i in range(1, len(positions))]
                return float(np.mean(speeds))

            recent_speed = avg_speed(r_positions)
            older_speed  = avg_speed(o_positions)

            # Sudden acceleration = swing
            if recent_speed > 8 and recent_speed > older_speed * 1.8:
                # Determine shot type from position
                frame_w = 1280  # default; will use actual if available
                p_cx = r_positions[-1][0]
                # Check ball height for smash
                ball_pts = [b for b in self.ball_history if b is not None]
                avg_vy = 0.0
                if len(ball_pts) >= 2:
                    avg_vy = float(np.mean([
                        ball_pts[i][1]-ball_pts[i-1][1]
                        for i in range(1, len(ball_pts))
                    ]))

                stype, conf = self._classify_shot_type(
                    ball_pts if ball_pts else [],
                    0.0, avg_vy, recent_speed,
                    pid, detections, frame_idx
                )

                ball_pos = (ball_pts[-1][0], ball_pts[-1][1]) if ball_pts else None

                return {
                    "shot_type":  stype,
                    "confidence": round(conf * 0.80, 2),  # slightly lower conf
                    "player_id":  pid,
                    "frame_idx":  frame_idx,
                    "ball_speed": round(float(recent_speed), 2),
                    "ball_pos":   ball_pos,
                    "direction":  {"vx": 0.0, "vy": round(avg_vy, 2)},
                    "method":     "player_movement"
                }

        return self._null_shot(frame_idx)

    # ── shot type rules ───────────────────────────────────────────────────────

    def _classify_shot_type(self, ball_pts, avg_vx, avg_vy, speed,
                             pid, detections, frame_idx) -> tuple:
        """
        Returns (shot_type, confidence).

        Rules:
          Serve/Smash → ball high + fast downward + high speed
          Forehand    → ball on dominant side of player
          Backhand    → ball on non-dominant side
        """
        # Estimate ball height
        ball_y = ball_pts[-1][1] if ball_pts else 400
        frame_h_est = 720

        # ── Serve / Smash ──
        is_high    = ball_y < frame_h_est * 0.38
        is_fast    = speed > 20
        is_down    = avg_vy > 2

        if is_high and is_fast and is_down:
            conf = min(0.80 + (speed - 20) * 0.004, 0.96)
            return "serve_smash", conf

        # ── Forehand / Backhand ──
        player_cx = None
        for p in detections.get("players", []):
            if p.get("id") == pid:
                player_cx = p["center"][0]
                break

        if player_cx is None:
            # Use horizontal ball velocity as proxy
            if abs(avg_vx) > 2:
                return ("forehand" if avg_vx > 0 else "backhand", 0.52)
            return ("forehand", 0.50)

        ball_cx = ball_pts[-1][0] if ball_pts else player_cx

        # Player on left half → dominant (forehand) side is their right
        if player_cx < 640:
            stype = "backhand" if ball_cx > player_cx else "forehand"
        else:
            stype = "backhand" if ball_cx < player_cx else "forehand"

        return stype, 0.72

    # ── helpers ───────────────────────────────────────────────────────────────

    def _find_closest_player(self, ball_pt, detections) -> Optional[int]:
        if not detections.get("players"):
            return 1
        bx, by = ball_pt[0], ball_pt[1]
        return min(
            detections["players"],
            key=lambda p: (p["center"][0]-bx)**2 + (p["center"][1]-by)**2
        )["id"]

    def _racket_owner(self, racket, players) -> int:
        if not players:
            return 0
        rx, ry = racket["center"]
        return min(
            players,
            key=lambda p: (p["center"][0]-rx)**2 + (p["center"][1]-ry)**2
        )["id"]

    def _null_shot(self, frame_idx: int) -> dict:
        return {
            "shot_type": "unknown", "confidence": 0.0,
            "player_id": None, "frame_idx": frame_idx,
            "ball_speed": 0.0, "ball_pos": None,
            "direction": {"vx": 0.0, "vy": 0.0}
        }
