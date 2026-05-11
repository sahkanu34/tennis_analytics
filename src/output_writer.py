"""
Output Writer
Saves shot predictions to JSON and CSV formats
"""

import json
import csv
import os
from datetime import datetime
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class OutputWriter:
    """Writes structured output files for shot analysis results."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_json(self, shot_log: List[Dict], analytics: Dict,
                  video_info: Dict, filename: str = None) -> str:
        """
        Save results to JSON.

        Args:
            shot_log: List of shot dicts from ShotClassifier
            analytics: Analytics summary dict
            video_info: Video metadata dict
            filename: Output filename (auto-generated if None)

        Returns:
            Path to saved file
        """
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"shot_predictions_{ts}.json"

        output = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "video_info": video_info,
                "model": "YOLOv8 + Rule-based Classifier"
            },
            "analytics": analytics,
            "shots": [self._format_shot(s) for s in shot_log]
        }

        path = os.path.join(self.output_dir, filename)
        with open(path, "w") as f:
            json.dump(output, f, indent=2)

        logger.info(f"JSON saved: {path}")
        return path

    def save_csv(self, shot_log: List[Dict], filename: str = None) -> str:
        """
        Save shot log to CSV.

        Returns:
            Path to saved file
        """
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"shot_predictions_{ts}.csv"

        path = os.path.join(self.output_dir, filename)

        fieldnames = [
            "frame_idx", "timestamp_sec", "shot_type",
            "confidence", "player_id", "ball_x", "ball_y",
            "ball_speed", "direction_vx", "direction_vy"
        ]

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for shot in shot_log:
                writer.writerow(self._format_shot_csv(shot))

        logger.info(f"CSV saved: {path}")
        return path

    def _format_shot(self, shot: Dict) -> Dict:
        """Format shot for JSON output."""
        ball_pos = shot.get("ball_pos")
        return {
            "frame": shot.get("frame_idx"),
            "timestamp_sec": round(shot.get("frame_idx", 0) / 30.0, 3),  # assuming 30fps
            "shot_type": shot.get("shot_type"),
            "confidence": shot.get("confidence"),
            "player": shot.get("player_id"),
            "ball_position": {
                "x": ball_pos[0] if ball_pos else None,
                "y": ball_pos[1] if ball_pos else None
            },
            "ball_speed_px_per_frame": shot.get("ball_speed"),
            "ball_direction": shot.get("direction", {})
        }

    def _format_shot_csv(self, shot: Dict) -> Dict:
        """Format shot for CSV row."""
        ball_pos = shot.get("ball_pos")
        direction = shot.get("direction", {})
        return {
            "frame_idx": shot.get("frame_idx"),
            "timestamp_sec": round(shot.get("frame_idx", 0) / 30.0, 3),
            "shot_type": shot.get("shot_type"),
            "confidence": shot.get("confidence"),
            "player_id": shot.get("player_id"),
            "ball_x": ball_pos[0] if ball_pos else "",
            "ball_y": ball_pos[1] if ball_pos else "",
            "ball_speed": shot.get("ball_speed"),
            "direction_vx": direction.get("vx", ""),
            "direction_vy": direction.get("vy", "")
        }

    def print_summary(self, analytics: Dict, json_path: str, csv_path: str):
        """Print a summary to the console."""
        print("\n" + "="*55)
        print("  PADEL MATCH ANALYSIS — RESULTS SUMMARY")
        print("="*55)
        print(f"  Total shots detected : {analytics['total_shots']}")
        print("-"*55)
        for shot_type, count in analytics["shot_counts"].items():
            pct = analytics["shot_percentages"].get(shot_type, 0)
            bar = "█" * int(pct / 5)
            print(f"  {shot_type:<15} : {count:>3}  ({pct:>5.1f}%)  {bar}")
        print("="*55)
        print(f"  JSON  →  {json_path}")
        print(f"  CSV   →  {csv_path}")
        print("="*55 + "\n")
