"""Utility functions for geometry, association, drawing, and logging."""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List

import cv2
import numpy as np

from config import AppConfig
from detector import Detection


def setup_logging() -> None:
    """Configure application logging once."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) for two boxes in xyxy format."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter_area

    if denom <= 0:
        return 0.0
    return inter_area / denom


def bbox_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    """Return the center point of an xyxy bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def center_distance(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Euclidean distance between two bbox centers."""
    ax, ay = bbox_center(box_a)
    bx, by = bbox_center(box_b)
    return float(np.hypot(ax - bx, ay - by))


def associate_weapons_to_persons(
    persons: List[dict],
    weapons: List[Detection],
    iou_threshold: float,
    max_center_distance: float,
) -> Dict[int, List[Detection]]:
    """Assign each weapon to the best matching person.

    Priority:
    1. Highest IoU above threshold.
    2. Smallest center distance below max_center_distance.
    """
    associations: Dict[int, List[Detection]] = {int(p["id"]): [] for p in persons}

    if not persons or not weapons:
        return associations

    for weapon in weapons:
        best_person_id: int | None = None
        best_iou = 0.0
        best_dist = float("inf")

        for person in persons:
            person_id = int(person["id"])
            person_box = person["bbox_xyxy"]
            iou = compute_iou(person_box, weapon.bbox_xyxy)

            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_person_id = person_id

        if best_person_id is None:
            for person in persons:
                person_id = int(person["id"])
                dist = center_distance(person["bbox_xyxy"], weapon.bbox_xyxy)
                if dist < best_dist:
                    best_dist = dist
                    best_person_id = person_id

            if best_dist > max_center_distance:
                best_person_id = None

        if best_person_id is not None:
            associations[best_person_id].append(weapon)

    return associations


def draw_box_with_label(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a bounding box and text label with background."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    text_y = max(text_h + 2, y1 - 8)
    cv2.rectangle(
        frame,
        (x1, text_y - text_h - baseline - 4),
        (x1 + text_w + 8, text_y + baseline - 4),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, text_y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_alert_banner(frame: np.ndarray, text: str, config: AppConfig) -> None:
    """Draw a top-left alert banner in the frame."""
    cv2.rectangle(frame, (10, 10), (420, 52), config.colors["text_bg"], -1)
    cv2.putText(
        frame,
        text,
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        config.colors["alert_fg"],
        2,
        cv2.LINE_AA,
    )


def safe_frame_size(cap: cv2.VideoCapture) -> tuple[int, int, float]:
    """Fetch frame width, height, and fps with fallback defaults."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0:
        fps = 25.0
    return width, height, fps


def count_associated_weapons(associations: Dict[int, List[Detection]]) -> int:
    """Return total number of person-weapon links."""
    return sum(len(items) for items in associations.values())
