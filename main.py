"""Real-time crime scene analysis pipeline.

Usage examples:
    python main.py --source 0
    python main.py --source input_video.mp4 --output outputs/annotated.mp4
    python main.py --sources cam1.mp4 cam2.mp4 --enable-reid
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import List

import cv2
import numpy as np

from config import DEFAULT_CONFIG, AppConfig, ensure_output_directory
from detector import Detection, YOLODetector
from reid import ReIDModel, SuspectDatabase, extract_person_feature, match_features
from tracker import PersonTracker
from utils import (
    compute_iou,
    count_associated_weapons,
    draw_alert_banner,
    draw_box_with_label,
    center_distance,
    safe_frame_size,
    setup_logging,
)

LOGGER = logging.getLogger("crime_detection")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}
SUSPECT_ID = 1


def validate_runtime_environment() -> bool:
    """Validate that the process is running in venv310 on Python 3.10."""
    print(f"Using Python: {sys.executable}")

    version_ok = (sys.version_info.major, sys.version_info.minor) == (3, 10)
    venv_ok = "venv310" in str(sys.executable).lower()
    if version_ok and venv_ok:
        return True

    print("Please activate venv310 before running the project")
    print("Expected Python version: 3.10")
    print(f"Detected Python version: {sys.version_info.major}.{sys.version_info.minor}")
    return False


def validate_torchreid() -> bool:
    """Check torchreid availability before starting Re-ID pipeline."""
    try:
        import torchreid  # noqa: F401

        print("torchreid loaded successfully")
        return True
    except ImportError:
        print("ERROR: torchreid not installed. Re-ID will not work.")
        return False


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Real-time crime scene analysis")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: webcam index (e.g., 0) or video file path",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Multiple video file paths for suspect identification mode",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="videos",
        help="Directory to auto-discover input videos when --source/--sources are not provided",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional output video path")
    parser.add_argument("--model", type=str, default=DEFAULT_CONFIG.yolo_model_path, help="YOLO model path")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIG.confidence_threshold, help="Detection confidence")
    parser.add_argument("--iou", type=float, default=DEFAULT_CONFIG.nms_iou_threshold, help="NMS IoU threshold")
    parser.add_argument(
        "--enable-reid",
        action="store_true",
        help="Enable optional embedding-based Re-ID module",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_CONFIG.suspect_similarity_threshold,
        help="Cosine similarity threshold for suspect matching",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_CONFIG.suspect_max_features,
        help="Maximum stored suspect embeddings",
    )
    parser.add_argument(
        "--skip-no-match",
        action="store_true",
        help="In pass 2, skip writing frames that contain no suspect match",
    )
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=DEFAULT_CONFIG.suspect_temporal_window,
        help="Rolling window size for temporal Re-ID confirmation",
    )
    parser.add_argument(
        "--temporal-min-hits",
        type=int,
        default=DEFAULT_CONFIG.suspect_temporal_min_hits,
        help="Minimum positive matches in window to confirm suspect",
    )
    parser.add_argument(
        "--crop-padding-ratio",
        type=float,
        default=DEFAULT_CONFIG.reid_crop_padding_ratio,
        help="Inward crop padding ratio to reduce background noise",
    )
    parser.add_argument(
        "--cache-iou-threshold",
        type=float,
        default=DEFAULT_CONFIG.reid_cache_iou_threshold,
        help="Reuse cached embedding when bbox IoU with previous bbox exceeds this value",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    """Build runtime config from defaults + CLI args."""
    cfg = AppConfig(
        yolo_model_path=args.model,
        confidence_threshold=args.conf,
        nms_iou_threshold=args.iou,
        output_path=args.output,
        enable_reid=bool(args.enable_reid),
        suspect_similarity_threshold=float(args.similarity_threshold),
        suspect_max_features=max(1, int(args.max_features)),
        suspect_temporal_window=max(1, int(args.temporal_window)),
        suspect_temporal_min_hits=max(1, int(args.temporal_min_hits)),
        reid_crop_padding_ratio=min(max(float(args.crop_padding_ratio), 0.0), 0.45),
        reid_cache_iou_threshold=min(max(float(args.cache_iou_threshold), 0.0), 1.0),
    )
    return cfg


def get_cached_or_extract_feature(
    reid_model: ReIDModel,
    frame: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    track_id: int,
    track_feature_cache: dict[int, tuple[np.ndarray, tuple[int, int, int, int]]],
    cache_iou_threshold: float,
    crop_padding_ratio: float,
) -> np.ndarray | None:
    """Use cached embedding for stable boxes, otherwise recompute."""
    cached = track_feature_cache.get(track_id)
    if cached is not None:
        cached_feature, cached_bbox = cached
        bbox_iou = compute_iou(cached_bbox, bbox_xyxy)
        if bbox_iou >= cache_iou_threshold:
            return cached_feature

    feature = extract_person_feature(
        reid_model,
        frame,
        bbox_xyxy,
        padding_ratio=crop_padding_ratio,
    )
    if feature is not None:
        track_feature_cache[track_id] = (feature, bbox_xyxy)
    return feature


def shrink_bbox_for_feature(
    bbox_xyxy: tuple[int, int, int, int],
    frame_shape: tuple[int, int, int],
    padding: int = 10,
) -> tuple[int, int, int, int] | None:
    """Slightly shrink a bbox to reduce background noise before embedding extraction."""
    x1, y1, x2, y2 = bbox_xyxy
    h, w = frame_shape[:2]

    x1 = max(0, x1 + padding)
    y1 = max(0, y1 + padding)
    x2 = min(w, x2 - padding)
    y2 = min(h, y2 - padding)

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def parse_source(source_arg: str) -> int | str:
    """Parse source argument into webcam index or path string."""
    if source_arg.isdigit():
        return int(source_arg)
    return source_arg


def resolve_sources(args: argparse.Namespace) -> List[str]:
    """Resolve source arguments into a list of source strings."""
    if args.sources:
        return [str(src) for src in args.sources]
    if str(args.source) == "0":
        discovered = discover_video_files(args.video_dir)
        if discovered:
            LOGGER.info("Auto-discovered %d video(s) in %s", len(discovered), args.video_dir)
            return discovered
    return [str(args.source)]


def discover_video_files(video_dir: str) -> List[str]:
    """Return sorted video files from a directory (non-recursive)."""
    directory = Path(video_dir)
    if not directory.is_absolute():
        directory = Path(__file__).resolve().parent / directory
    if not directory.exists() or not directory.is_dir():
        return []

    files = [
        str(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return files


def split_detections(detections: List[Detection], detector: YOLODetector, config: AppConfig) -> tuple[List[Detection], List[Detection]]:
    """Split detections into person and weapon lists using resolved class ids."""
    if detector.person_class_ids or detector.weapon_class_ids:
        persons = [d for d in detections if d.class_id in detector.person_class_ids]
        weapons = [d for d in detections if d.class_id in detector.weapon_class_ids]
    else:
        persons = [d for d in detections if d.class_name in config.person_class_names]
        weapons = [d for d in detections if d.class_name in config.weapon_class_names]

    print(f"Persons detected: {len(persons)}")
    print(f"Weapons detected: {len(weapons)}")
    return persons, weapons


def draw_all_detections_debug(frame: np.ndarray, detections: List[Detection]) -> None:
    """Draw all detections (unfiltered) for debugging visibility."""
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame,
            f"ID:{det.class_id} {det.confidence:.2f}",
            (x1, max(12, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )


def associate_weapon_to_person_hybrid(
    persons: list[dict],
    weapons: List[Detection],
    iou_threshold: float = 0.1,
    max_center_distance: float = 150.0,
) -> dict[int, List[Detection]]:
    """Associate weapons to persons by IoU first, then center-distance fallback."""
    associations: dict[int, List[Detection]] = {int(p["id"]): [] for p in persons}
    if not persons or not weapons:
        return associations

    for weapon in weapons:
        matched_person_id: int | None = None
        best_iou = 0.0

        for person in persons:
            person_id = int(person["id"])
            iou = compute_iou(person["bbox_xyxy"], weapon.bbox_xyxy)
            if iou > iou_threshold and iou > best_iou:
                best_iou = iou
                matched_person_id = person_id

        if matched_person_id is not None:
            print(f"Matched via IoU (person_id={matched_person_id}, iou={best_iou:.3f})")
            associations[matched_person_id].append(weapon)
            continue

        best_distance = float("inf")
        for person in persons:
            person_id = int(person["id"])
            dist = center_distance(person["bbox_xyxy"], weapon.bbox_xyxy)
            if dist < best_distance:
                best_distance = dist
                matched_person_id = person_id

        if matched_person_id is not None and best_distance < max_center_distance:
            print(f"Matched via distance (person_id={matched_person_id}, dist={best_distance:.2f})")
            associations[matched_person_id].append(weapon)

    return associations


def create_video_writer(config: AppConfig, cap: cv2.VideoCapture) -> cv2.VideoWriter | None:
    """Create video writer when output path is provided."""
    if not config.output_path:
        return None

    ensure_output_directory(config.output_path)
    width, height, fps = safe_frame_size(cap)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(config.output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        LOGGER.warning("Could not open output writer: %s", config.output_path)
        return None

    return writer


def create_video_writer_for_source(
    config: AppConfig,
    cap: cv2.VideoCapture,
    source_str: str,
    source_index: int,
    total_sources: int,
) -> cv2.VideoWriter | None:
    """Create an output writer per source, preserving single-file behavior."""
    if not config.output_path:
        return None

    out_path = Path(config.output_path)
    if total_sources <= 1:
        final_path = out_path
    elif out_path.suffix:
        final_path = out_path.with_name(f"{out_path.stem}_{source_index + 1}{out_path.suffix}")
    else:
        final_path = out_path / f"{Path(source_str).stem or f'source_{source_index + 1}'}_suspect.mp4"

    ensure_output_directory(str(final_path))
    width, height, fps = safe_frame_size(cap)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(final_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        LOGGER.warning("Could not open output writer: %s", str(final_path))
        return None
    return writer


def run_standard_pipeline(config: AppConfig, source_str: str) -> None:
    """Original single-pass behavior for non-Re-ID mode."""
    detector = YOLODetector(config)
    tracker = PersonTracker(config)

    source = parse_source(source_str)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = create_video_writer(config, cap)
    LOGGER.info("Standard pipeline started for source: %s", source_str)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                continue

            detections = detector.detect(frame)
            draw_all_detections_debug(frame, detections)
            person_detections, weapon_detections = split_detections(detections, detector, config)

            tracked_persons = tracker.update(frame, person_detections)
            persons_for_association: list[dict] = []
            for tracked in tracked_persons:
                persons_for_association.append(
                    {
                        "id": tracked.track_id,
                        "bbox_xyxy": tracked.bbox_xyxy,
                        "confidence": tracked.confidence,
                    }
                )

            weapon_links = associate_weapon_to_person_hybrid(
                persons=persons_for_association,
                weapons=weapon_detections,
                iou_threshold=0.1,
                max_center_distance=150.0,
            )

            if weapon_detections:
                matched_count = sum(len(v) for v in weapon_links.values())
                print(
                    f"PASS1 frame diagnostics -> persons: {len(persons_for_association)}, "
                    f"weapons: {len(weapon_detections)}, matched_links: {matched_count}"
                )
                if matched_count == 0:
                    print("Weapons detected but none matched to tracked persons in this frame")

            for person in persons_for_association:
                person_id = int(person["id"])
                person_box = person["bbox_xyxy"]
                has_weapon = len(weapon_links.get(person_id, [])) > 0
                color = config.colors["person_alert"] if has_weapon else config.colors["person_safe"]
                label = f"ID: {person_id}"
                draw_box_with_label(frame, person_box, label, color)

            for weapon in weapon_detections:
                w_label = f"{weapon.class_name.upper()} {weapon.confidence:.2f}"
                draw_box_with_label(frame, weapon.bbox_xyxy, w_label, config.colors["weapon"])

            if count_associated_weapons(weapon_links) > 0:
                draw_alert_banner(frame, "ALERT: Weapon Detected", config)

            cv2.imshow(config.display_window_name, frame)
            if writer is not None:
                writer.write(frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def build_suspect_database(
    config: AppConfig,
    detector: YOLODetector,
    reid_model: ReIDModel,
    source_list: List[str],
) -> SuspectDatabase:
    """Pass 1: collect suspect embeddings only when person is associated with a weapon."""
    suspect_db = SuspectDatabase(max_features=config.suspect_max_features)

    for source_index, source_str in enumerate(source_list):
        source = parse_source(source_str)
        if isinstance(source, int):
            raise ValueError("Multi-pass suspect mode requires video file sources, not webcam indexes")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            LOGGER.warning("Could not open source in pass 1: %s", source_str)
            continue

        tracker = PersonTracker(config)
        track_feature_cache: dict[int, tuple[np.ndarray, tuple[int, int, int, int]]] = {}

        LOGGER.info("Pass 1 scanning source %d/%d: %s", source_index + 1, len(source_list), source_str)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                continue

            detections = detector.detect(frame)
            draw_all_detections_debug(frame, detections)
            person_detections, weapon_detections = split_detections(detections, detector, config)
            tracked_persons = tracker.update(frame, person_detections)

            persons_for_association: list[dict] = []
            for tracked in tracked_persons:
                persons_for_association.append(
                    {
                        "id": tracked.track_id,
                        "bbox_xyxy": tracked.bbox_xyxy,
                        "confidence": tracked.confidence,
                    }
                )

            weapon_links = associate_weapon_to_person_hybrid(
                persons=persons_for_association,
                weapons=weapon_detections,
                iou_threshold=0.1,
                max_center_distance=150.0,
            )

            for person in persons_for_association:
                person_id = int(person["id"])
                if len(weapon_links.get(person_id, [])) == 0:
                    draw_box_with_label(
                        frame,
                        person["bbox_xyxy"],
                        f"ID: {person_id}",
                        config.colors["person_safe"],
                    )
                    continue

                print(f"Weapon matched with person ID: {person_id}")
                print("Weapon detected -> extracting suspect features")

                refined_bbox = shrink_bbox_for_feature(person["bbox_xyxy"], frame.shape, padding=10)
                if refined_bbox is None:
                    continue

                feature = get_cached_or_extract_feature(
                    reid_model=reid_model,
                    frame=frame,
                    bbox_xyxy=refined_bbox,
                    track_id=person_id,
                    track_feature_cache=track_feature_cache,
                    cache_iou_threshold=config.reid_cache_iou_threshold,
                    crop_padding_ratio=config.reid_crop_padding_ratio,
                )

                if feature is not None:
                    print("Extracting suspect features")
                    suspect_db.add_feature(config.suspect_id, feature)
                    print(f"Feature vector shape: {feature.shape}")
                    print(f"Total stored features: {suspect_db.get_feature_count(config.suspect_id)}")
                    draw_box_with_label(
                        frame,
                        person["bbox_xyxy"],
                        f"ID: {person_id}",
                        config.colors["person_alert"],
                    )

            for weapon in weapon_detections:
                draw_box_with_label(
                    frame,
                    weapon.bbox_xyxy,
                    f"{weapon.class_name.upper()} {weapon.confidence:.2f}",
                    config.colors["weapon"],
                )

            cv2.imshow(config.display_window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                cap.release()
                return

        cap.release()

    return suspect_db


def run_suspect_identification(
    config: AppConfig,
    detector: YOLODetector,
    reid_model: ReIDModel,
    suspect_db: SuspectDatabase,
    source_list: List[str],
    skip_no_match: bool,
) -> int:
    """Pass 2: identify and highlight only the learned suspect across all videos."""
    avg_feature = suspect_db.get_average_feature(config.suspect_id)
    if avg_feature is None:
        print("No suspect features available")
        LOGGER.warning("No averaged suspect feature available for %s", config.suspect_id)
        return 0

    total_match_count = 0

    for source_index, source_str in enumerate(source_list):
        source = parse_source(source_str)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            LOGGER.warning("Could not open source in pass 2: %s", source_str)
            continue

        tracker = PersonTracker(config)
        writer = create_video_writer_for_source(config, cap, source_str, source_index, len(source_list))
        track_feature_cache: dict[int, tuple[np.ndarray, tuple[int, int, int, int]]] = {}

        LOGGER.info("Pass 2 identifying source %d/%d: %s", source_index + 1, len(source_list), source_str)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                continue

            detections = detector.detect(frame)
            draw_all_detections_debug(frame, detections)
            person_detections, _ = split_detections(detections, detector, config)
            tracked_persons = tracker.update(frame, person_detections)

            has_match = False
            for tracked in tracked_persons:
                print(f"Matching person ID: {tracked.track_id}")

                feature = get_cached_or_extract_feature(
                    reid_model=reid_model,
                    frame=frame,
                    bbox_xyxy=tracked.bbox_xyxy,
                    track_id=tracked.track_id,
                    track_feature_cache=track_feature_cache,
                    cache_iou_threshold=config.reid_cache_iou_threshold,
                    crop_padding_ratio=config.reid_crop_padding_ratio,
                )

                if feature is None:
                    continue

                similarity = float(np.dot(feature, avg_feature))
                print(f"Similarity score: {similarity:.4f}")
                print(f"Person {tracked.track_id} similarity: {similarity:.2f}")

                x1, y1, x2, y2 = tracked.bbox_xyxy
                cv2.putText(
                    frame,
                    f"Sim:{similarity:.2f}",
                    (x1, max(12, y1 - 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                if similarity > config.suspect_similarity_threshold:
                    print("MATCH FOUND")
                    print(f"SUSPECT IDENTIFIED with similarity: {similarity:.2f}")
                    has_match = True
                    total_match_count += 1
                    label = f"SUSPECT ID: {SUSPECT_ID} ({similarity:.2f})"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(12, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.putText(
                        frame,
                        f"Unknown ({similarity:.2f})",
                        (x1, max(12, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            if has_match:
                draw_alert_banner(frame, "ALERT: Suspect Identified", config)

            cv2.imshow(config.display_window_name, frame)

            if writer is not None and (has_match or not skip_no_match):
                writer.write(frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                cap.release()
                if writer is not None:
                    writer.release()
                return total_match_count

        cap.release()
        if writer is not None:
            writer.release()

    return total_match_count


def run_pipeline() -> None:
    """Main processing entrypoint."""
    setup_logging()

    if not validate_runtime_environment():
        return

    args = parse_args()
    config = build_config(args)
    source_list = resolve_sources(args)
    multi_video_mode = len(source_list) > 1 and all(not str(src).isdigit() for src in source_list)

    if multi_video_mode and not config.enable_reid:
        LOGGER.warning("Multiple videos detected without --enable-reid. Enabling two-pass Re-ID mode.")
        config.enable_reid = True

    if config.enable_reid and not validate_torchreid():
        LOGGER.error("Please run setup_env.py inside venv310, then retry with --enable-reid.")
        return

    LOGGER.info("Loading detector model: %s", config.yolo_model_path)
    detector = YOLODetector(config)

    try:
        if not config.enable_reid:
            for source in source_list:
                run_standard_pipeline(config, source)
            return

        LOGGER.info("PASS 1 started: building global suspect database across all videos")
        LOGGER.info("Re-ID enabled. Initializing OSNet and running two-pass suspect pipeline.")
        reid_model = ReIDModel(config)

        suspect_db = build_suspect_database(config, detector, reid_model, source_list)
        suspect_features_count = suspect_db.get_feature_count(config.suspect_id)
        print(f"Suspect features stored: {suspect_features_count}")
        if suspect_features_count < 5:
            print("Warning: very few suspect features stored; matching may be unstable")
        print("PASS 1 completed")

        if not suspect_db.has_suspects():
            print("No suspect detected")
            LOGGER.warning("No suspect profile was collected in pass 1. Nothing to identify in pass 2.")
            return

        LOGGER.info("PASS 2 started: re-identifying suspect across all videos")
        print("PASS 2 started")

        match_count = run_suspect_identification(
            config=config,
            detector=detector,
            reid_model=reid_model,
            suspect_db=suspect_db,
            source_list=source_list,
            skip_no_match=bool(args.skip_no_match),
        )
        print("Re-ID Summary:")
        print(f"Total suspect matches found: {match_count}")

    except ImportError as exc:
        LOGGER.error(
            "Re-ID pipeline could not start: %s. Use a torchreid-compatible Python env (recommended 3.10/3.11) and run with --enable-reid.",
            exc,
        )
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        LOGGER.info("Resources released. Shutdown complete.")


if __name__ == "__main__":
    run_pipeline()
