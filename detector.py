"""YOLO-based object detection module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
from ultralytics import YOLO

from config import AppConfig


@dataclass(slots=True)
class Detection:
    """A single model detection."""

    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str


class YOLODetector:
    """Wrapper around Ultralytics YOLO for frame-by-frame inference."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.model = YOLO(config.yolo_model_path)
        self.person_model: YOLO | None = None
        self.model_names = self.model.names
        print("Model classes:", self.model_names)

        self.person_class_ids: set[int] = set()
        self.weapon_class_ids: set[int] = set()
        names_iter = self.model_names.items() if isinstance(self.model_names, dict) else enumerate(self.model_names)
        for class_id, class_name in names_iter:
            cname = str(class_name).lower()
            if cname in self.config.person_class_names:
                self.person_class_ids.add(int(class_id))
            if cname in self.config.weapon_class_names:
                self.weapon_class_ids.add(int(class_id))

        if not self.person_class_ids:
            fallback_path = Path(config.yolo_model_path).with_name("yolo11n.pt")
            if fallback_path.exists():
                self.person_model = YOLO(str(fallback_path))
                self.person_class_ids = {0}
                print(f"Primary model has no person class. Using fallback person detector: {fallback_path}")
            else:
                print("Primary model has no person class and fallback yolo11n.pt was not found")

        print("Resolved PERSON_CLASS ids:", sorted(self.person_class_ids))
        print("Resolved WEAPON_CLASS ids:", sorted(self.weapon_class_ids))

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a frame.

        Returns all model detections for debug visibility and downstream filtering.
        """
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            iou=self.config.nms_iou_threshold,
            verbose=False,
            device="cpu",
        )

        detections: List[Detection] = []
        if not results:
            return detections

        names: Sequence[str] | dict[int, str] = results[0].names
        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
            conf = float(box.conf[0].item())
            class_id = int(box.cls[0].item())
            class_name = self._resolve_name(names, class_id)

            print(f"Detected: class_id={class_id}, class_name={class_name}, confidence={conf:.3f}")

            detections.append(
                Detection(
                    bbox_xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    confidence=conf,
                    class_id=class_id,
                    class_name=class_name,
                )
            )

        if self.person_model is not None:
            fallback_results = self.person_model.predict(
                source=frame,
                conf=self.config.confidence_threshold,
                iou=self.config.nms_iou_threshold,
                verbose=False,
                device="cpu",
            )
            if fallback_results and fallback_results[0].boxes is not None:
                for box in fallback_results[0].boxes:
                    class_id = int(box.cls[0].item())
                    if class_id != 0:
                        continue
                    xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                    conf = float(box.conf[0].item())
                    detections.append(
                        Detection(
                            bbox_xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                            confidence=conf,
                            class_id=0,
                            class_name="person",
                        )
                    )
                if fallback_results[0].boxes:
                    print("Fallback person detections added")

        return detections

    @staticmethod
    def _resolve_name(names: Sequence[str] | dict[int, str], class_id: int) -> str:
        """Safely resolve a class id to class name."""
        if isinstance(names, dict):
            return str(names.get(class_id, str(class_id))).lower()
        if 0 <= class_id < len(names):
            return str(names[class_id]).lower()
        return str(class_id)
