"""DeepSORT tracking module for person identity persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config import AppConfig
from detector import Detection


@dataclass(slots=True)
class TrackedPerson:
    """Representation of a tracked person."""

    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float


class PersonTracker:
    """Encapsulates DeepSORT update logic for person tracks."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.tracker = DeepSort(
            max_age=config.tracker_max_age,
            n_init=config.tracker_n_init,
            max_iou_distance=config.tracker_max_iou_distance,
            embedder="mobilenet",
            half=False,
            bgr=True,
            embedder_gpu=False,
        )

    def update(self, frame: np.ndarray, person_detections: List[Detection]) -> List[TrackedPerson]:
        """Update tracks from person detections and return confirmed tracks."""
        if frame is None or frame.size == 0:
            return []

        deep_sort_inputs: list[tuple[list[int], float, str]] = []
        for det in person_detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            deep_sort_inputs.append(([x1, y1, w, h], det.confidence, det.class_name))

        tracks = self.tracker.update_tracks(deep_sort_inputs, frame=frame)

        tracked_people: List[TrackedPerson] = []
        for trk in tracks:
            if not trk.is_confirmed() or trk.time_since_update > 0:
                continue

            left, top, right, bottom = trk.to_ltrb()
            tracked_people.append(
                TrackedPerson(
                    track_id=int(trk.track_id),
                    bbox_xyxy=(int(left), int(top), int(right), int(bottom)),
                    confidence=float(getattr(trk, "det_conf", 1.0) or 1.0),
                )
            )

        return tracked_people
