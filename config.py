"""Configuration module for the crime scene analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Set


@dataclass(slots=True)
class AppConfig:
    """Application-level configuration.

    Adjust values here or pass CLI overrides from main.py.
    """

    # Model settings
    yolo_model_path: str = "best.pt"
    confidence_threshold: float = 0.35
    nms_iou_threshold: float = 0.45

    # Tracker settings
    tracker_max_age: int = 35
    tracker_n_init: int = 2
    tracker_max_iou_distance: float = 0.7

    # Association settings
    person_weapon_iou_threshold: float = 0.01
    person_weapon_max_center_distance: float = 140.0

    # Re-ID settings
    enable_reid: bool = False
    reid_similarity_threshold: float = 0.70
    reid_input_size: tuple[int, int] = (128, 256)
    suspect_similarity_threshold: float = 0.60
    suspect_max_features: int = 20
    suspect_id: str = "suspect_1"
    suspect_temporal_window: int = 5
    suspect_temporal_min_hits: int = 3
    suspect_similarity_drop_reset: float = 0.12
    reid_crop_padding_ratio: float = 0.08
    reid_cache_iou_threshold: float = 0.85

    # Video settings
    display_window_name: str = "Crime Scene Analysis"
    output_path: str | None = None

    # Class definitions used for filtering YOLO outputs.
    person_class_names: Set[str] = field(default_factory=lambda: {"person"})
    weapon_class_names: Set[str] = field(
        default_factory=lambda: {
            "knife",
            "gun",
            "pistol",
            "handgun",
            "rifle",
            "shotgun",
            "firearm",
        }
    )

    # Drawing colors in BGR format for OpenCV.
    colors: Dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: {
            "person_safe": (0, 200, 0),
            "person_alert": (0, 0, 255),
            "weapon": (0, 165, 255),
            "text_bg": (40, 40, 40),
            "text_fg": (255, 255, 255),
            "alert_fg": (0, 0, 255),
        }
    )


DEFAULT_CONFIG = AppConfig()


def ensure_output_directory(path: str | None) -> None:
    """Create parent directory for output video if needed."""
    if not path:
        return
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
