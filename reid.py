"""OSNet-based person Re-Identification utilities for suspect matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np
import torch
try:
    from torchreid import models as torchreid_models
except Exception:
    torchreid_models = None

from config import AppConfig


@dataclass(slots=True)
class ReIDMatch:
    """Re-ID matching output against suspect profile."""

    suspect_id: str
    similarity: float


@dataclass(slots=True)
class SuspectProfile:
    """Stores multiple embeddings and a robust running average."""

    features: List[np.ndarray] = field(default_factory=list)
    average_feature: np.ndarray | None = None


class ReIDModel:
    """OSNet wrapper that extracts L2-normalized embeddings on CPU."""

    def __init__(self, config: AppConfig) -> None:
        if torchreid_models is None:
            raise ImportError(
                "torchreid is required for OSNet Re-ID but is not installed in this environment"
            )

        self.config = config
        self.device = torch.device("cpu")
        self.input_size = config.reid_input_size

        model = torchreid_models.build_model(
            name="osnet_x1_0",
            num_classes=1000,
            pretrained=True,
            use_gpu=False,
        )
        model.eval()
        model.to(self.device)
        self.model = model

    def preprocess(self, image: np.ndarray) -> torch.Tensor | None:
        """Resize and convert person crop into model-ready tensor."""
        if image is None or image.size == 0:
            return None

        resized = cv2.resize(image, self.input_size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        float_img = rgb.astype(np.float32) / 255.0
        chw = np.transpose(float_img, (2, 0, 1))
        tensor = torch.from_numpy(chw).unsqueeze(0).to(self.device)
        return tensor

    def extract_features(self, image: np.ndarray) -> np.ndarray | None:
        """Extract a 1D L2-normalized OSNet embedding."""
        tensor = self.preprocess(image)
        if tensor is None:
            return None

        with torch.no_grad():
            output = self.model(tensor)

        feature = output.squeeze(0).detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            return None

        feature = feature / norm
        return feature


class SuspectDatabase:
    """Maintains suspect feature history and robust average embedding."""

    def __init__(self, max_features: int = 20) -> None:
        self.max_features = max(1, int(max_features))
        self.suspects: Dict[str, SuspectProfile] = {}

    def add_feature(self, suspect_id: str, feature: np.ndarray) -> None:
        """Add feature to suspect profile and refresh average feature."""
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            return
        normalized = feature.astype(np.float32) / norm

        profile = self.suspects.setdefault(suspect_id, SuspectProfile())
        profile.features.append(normalized)
        if len(profile.features) > self.max_features:
            profile.features = profile.features[-self.max_features :]

        mean_vector = np.mean(np.stack(profile.features, axis=0), axis=0)
        mean_norm = float(np.linalg.norm(mean_vector))
        if mean_norm > 1e-12:
            profile.average_feature = (mean_vector / mean_norm).astype(np.float32)

    def has_suspects(self) -> bool:
        return len(self.suspects) > 0

    def get_average_feature(self, suspect_id: str) -> np.ndarray | None:
        """Return averaged embedding for suspect id when available."""
        profile = self.suspects.get(suspect_id)
        if profile is None:
            return None
        return profile.average_feature

    def get_feature_count(self, suspect_id: str) -> int:
        """Return number of stored embeddings for suspect id."""
        profile = self.suspects.get(suspect_id)
        if profile is None:
            return 0
        return len(profile.features)


def safe_crop_person(
    frame: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    padding_ratio: float = 0.08,
) -> np.ndarray | None:
    """Safely crop a person box from frame while reducing background with inward padding."""
    if frame is None or frame.size == 0:
        return None

    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    h, w = frame.shape[:2]

    box_w = max(0, x2 - x1)
    box_h = max(0, y2 - y1)
    if box_w <= 1 or box_h <= 1:
        return None

    ratio = min(max(float(padding_ratio), 0.0), 0.45)
    pad_x = int(box_w * ratio)
    pad_y = int(box_h * ratio)

    x1 = x1 + pad_x
    y1 = y1 + pad_y
    x2 = x2 - pad_x
    y2 = y2 - pad_y

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def extract_person_feature(
    reid_model: ReIDModel,
    frame: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    padding_ratio: float = 0.08,
) -> np.ndarray | None:
    """Crop and embed a person region using OSNet."""
    crop = safe_crop_person(frame, bbox_xyxy, padding_ratio=padding_ratio)
    if crop is None:
        return None
    return reid_model.extract_features(crop)


def match_features(
    query: np.ndarray,
    database: SuspectDatabase,
    similarity_threshold: float,
) -> ReIDMatch | None:
    """Return best suspect match when cosine similarity exceeds threshold."""
    query_norm = float(np.linalg.norm(query))
    if query_norm <= 1e-12:
        return None
    query = query / query_norm

    best_suspect_id = ""
    best_similarity = -1.0

    for suspect_id, profile in database.suspects.items():
        if profile.average_feature is None:
            continue
        similarity = float(np.dot(query, profile.average_feature))
        if similarity > best_similarity:
            best_similarity = similarity
            best_suspect_id = suspect_id

    if not best_suspect_id:
        return None
    if best_similarity <= similarity_threshold:
        return None

    return ReIDMatch(suspect_id=best_suspect_id, similarity=best_similarity)
