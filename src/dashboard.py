"""
Analytics Dashboard Overlay
Draws a live analytics panel on video frames
"""

import cv2
import numpy as np
from typing import Dict


class DashboardOverlay:
    """Draws an analytics overlay panel on video frames."""

    SHOT_COLORS = {
        "forehand":    (80, 200, 80),
        "backhand":    (200, 80, 200),
        "serve_smash": (80, 180, 255),
        "unknown":     (150, 150, 150),
    }

    def __init__(self, panel_width: int = 260, panel_alpha: float = 0.75):
        self.panel_width = panel_width
        self.alpha = panel_alpha

    def draw(self, frame: np.ndarray, analytics: Dict,
             frame_idx: int, fps: float = 30.0) -> np.ndarray:
        """
        Draw analytics panel on the bottom-right corner of the frame.

        Args:
            frame: BGR frame
            analytics: analytics dict from ShotClassifier.get_analytics()
            frame_idx: current frame number
            fps: video fps

        Returns:
            Annotated frame
        """
        h, w = frame.shape[:2]
        panel_h = 180
        x0 = w - self.panel_width - 10
        y0 = h - panel_h - 10

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (w - 10, h - 10), (20, 20, 20), -1)
        cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0, frame)

        # Border
        cv2.rectangle(frame, (x0, y0), (w - 10, h - 10), (60, 60, 60), 1)

        # Title
        cv2.putText(frame, "SHOT ANALYTICS", (x0 + 8, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        # Timestamp
        ts = frame_idx / fps
        ts_str = f"T: {int(ts//60):02d}:{ts%60:05.2f}  F:{frame_idx}"
        cv2.putText(frame, ts_str, (x0 + 8, y0 + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

        # Divider
        cv2.line(frame, (x0 + 5, y0 + 44), (w - 15, y0 + 44), (60, 60, 60), 1)

        # Total shots
        total = analytics.get("total_shots", 0)
        cv2.putText(frame, f"Total Shots: {total}", (x0 + 8, y0 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        # Per-shot bars
        shot_types = ["forehand", "backhand", "serve_smash"]
        bar_max_w = self.panel_width - 110
        y_row = y0 + 80

        counts = analytics.get("shot_counts", {})
        pcts = analytics.get("shot_percentages", {})
        max_count = max((counts.get(s, 0) for s in shot_types), default=1) or 1

        for shot in shot_types:
            count = counts.get(shot, 0)
            pct = pcts.get(shot, 0)
            color = self.SHOT_COLORS.get(shot, (150, 150, 150))

            label = shot.replace("_", "/").title()[:10]
            cv2.putText(frame, f"{label}", (x0 + 8, y_row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

            bar_w = int((count / max_count) * bar_max_w) if max_count > 0 else 0
            bar_x = x0 + 90
            cv2.rectangle(frame, (bar_x, y_row - 10), (bar_x + bar_w, y_row - 2), color, -1)

            cv2.putText(frame, f"{count} ({pct:.0f}%)", (bar_x + bar_w + 4, y_row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

            y_row += 26

        # Legend dot
        cv2.circle(frame, (x0 + 8, h - 20), 4, (0, 200, 255), -1)
        cv2.putText(frame, "Padel Analyzer v1.0", (x0 + 18, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 100), 1)

        return frame
