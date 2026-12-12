"""Visual inspection CLI for YOLO court keypoint index discovery."""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from contract.court.CourtMapping import CourtMapping
from src.court_keypoints import (
    NBA_COURT_LENGTH,
    NBA_COURT_WIDTH,
    NBA_LEFT_3PT_ARC_APEX,
    NBA_LEFT_HOOP,
    NBA_RIGHT_HOOP,
    CourtKeypoint,
    get_active_keypoints,
)
from src.court_mapper import CourtMapper


COURT_LINE_SAMPLE_COUNT = 50


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    """Converts a four-channel BGRA frame to standard three-channel BGR.

    Args:
        frame (np.ndarray): Image or video frame to normalize.

    Returns:
        np.ndarray: A three-channel BGR frame when the input has four channels.
    """
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _load_image(path: Path) -> np.ndarray:
    """Loads a still image as BGR, including paths not handled by imread.

    Args:
        path (Path): Filesystem path to an image.

    Returns:
        np.ndarray: Decoded three-channel BGR image.

    Raises:
        OSError: If the image cannot be read from disk.
        ValueError: If the file contents cannot be decoded as an image.
    """
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
        except OSError as error:
            raise OSError(f"Could not read image file: {path}") from error
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not decode image file: {path}")
    return _ensure_bgr(frame)


def _court_lines() -> List[np.ndarray]:
    """Builds court geometry polylines in NBA meter coordinates."""
    lines = [
        _line_segment((0.0, 0.0), (NBA_COURT_LENGTH, 0.0)),
        _line_segment(
            (NBA_COURT_LENGTH, 0.0),
            (NBA_COURT_LENGTH, NBA_COURT_WIDTH),
        ),
        _line_segment(
            (NBA_COURT_LENGTH, NBA_COURT_WIDTH),
            (0.0, NBA_COURT_WIDTH),
        ),
        _line_segment((0.0, NBA_COURT_WIDTH), (0.0, 0.0)),
        _line_segment(
            (NBA_COURT_LENGTH / 2.0, 0.0),
            (NBA_COURT_LENGTH / 2.0, NBA_COURT_WIDTH),
        ),
    ]
    center_angles = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    center_circle = np.column_stack(
        (
            NBA_COURT_LENGTH / 2.0 + 1.8 * np.cos(center_angles),
            NBA_COURT_WIDTH / 2.0 + 1.8 * np.sin(center_angles),
        )
    ).astype(np.float32)
    center_circle = np.vstack((center_circle, center_circle[0]))
    lines.append(center_circle)

    for baseline_x, lane_end_x, hoop in (
        (0.0, 5.79, NBA_LEFT_HOOP),
        (NBA_COURT_LENGTH, 22.86, NBA_RIGHT_HOOP),
    ):
        lines.extend(
            [
                _line_segment((baseline_x, 5.18), (lane_end_x, 5.18)),
                _line_segment((lane_end_x, 5.18), (lane_end_x, 10.06)),
                _line_segment((lane_end_x, 10.06), (baseline_x, 10.06)),
                _line_segment((baseline_x, 10.06), (baseline_x, 5.18)),
            ]
        )
        angles = np.linspace(0.0, 2.0 * np.pi, 60)
        free_throw_circle = np.column_stack(
            (
                lane_end_x + 1.8 * np.cos(angles),
                7.62 + 1.8 * np.sin(angles),
            )
        ).astype(np.float32)
        lines.append(free_throw_circle)

        theta = np.arccos((4.27 - NBA_LEFT_HOOP[0]) / 7.24)
        if hoop == NBA_LEFT_HOOP:
            arc_angles = np.linspace(-theta, theta, 80)
            corner_x_start, corner_x_end = 0.0, 4.27
        else:
            arc_angles = np.linspace(np.pi - theta, np.pi + theta, 80)
            corner_x_start, corner_x_end = 24.38, NBA_COURT_LENGTH
        arc = np.column_stack(
            (
                hoop[0] + 7.24 * np.cos(arc_angles),
                hoop[1] + 7.24 * np.sin(arc_angles),
            )
        ).astype(np.float32)
        lines.append(arc)
        lines.extend(
            [
                _line_segment((corner_x_start, 0.914), (corner_x_end, 0.914)),
                _line_segment(
                    (corner_x_start, 14.326),
                    (corner_x_end, 14.326),
                ),
            ]
        )
    return lines


def _line_segment(
    start: Tuple[float, float], end: Tuple[float, float]
) -> np.ndarray:
    """Creates a straight court-space line segment.

    Args:
        start (Tuple[float, float]): Segment start in court meters.
        end (Tuple[float, float]): Segment end in court meters.

    Returns:
        np.ndarray: Two-point line segment in court coordinates.
    """
    return np.asarray((start, end), dtype=np.float32)


def _sample_court_line(line: np.ndarray) -> np.ndarray:
    """Samples straight court segments at a fixed resolution.

    Args:
        line (np.ndarray): Court-space segment or already-sampled curved line.

    Returns:
        np.ndarray: 50-point straight segment or unchanged curved polyline.
    """
    points = np.asarray(line, dtype=np.float64)
    if len(points) != 2:
        return points
    return np.linspace(
        points[0],
        points[1],
        num=COURT_LINE_SAMPLE_COUNT,
        axis=0,
    )


def _project_visible_line_runs(
    line: np.ndarray,
    inverse_homography: np.ndarray,
    width: int,
    height: int,
) -> List[np.ndarray]:
    """Projects a court polyline and splits it around invisible/off-screen points.

    Args:
        line (np.ndarray): Court-space line in meters.
        inverse_homography (np.ndarray): Court-to-image transform.
        width (int): Original frame width in pixels.
        height (int): Original frame height in pixels.

    Returns:
        List[np.ndarray]: Contiguous visible image-space line segments.
    """
    court_points = _sample_court_line(line)
    homogeneous_points = np.column_stack(
        (court_points, np.ones(len(court_points), dtype=np.float64))
    )
    projected = homogeneous_points @ inverse_homography.T
    scale = projected[:, 2]
    visible = (scale > 1e-6) & np.isfinite(projected).all(axis=1)
    image_points = np.full((len(projected), 2), np.nan, dtype=np.float64)
    image_points[visible] = projected[visible, :2] / scale[visible, np.newaxis]
    visible &= (
        (image_points[:, 0] >= -width)
        & (image_points[:, 0] <= 2 * width)
        & (image_points[:, 1] >= -height)
        & (image_points[:, 1] <= 2 * height)
    )

    runs = []
    current_run = []
    for point, is_visible in zip(image_points, visible):
        if is_visible:
            current_run.append(np.rint(point).astype(np.int32))
        else:
            if len(current_run) >= 2:
                runs.append(np.asarray(current_run, dtype=np.int32).reshape(-1, 1, 2))
            current_run = []
    if len(current_run) >= 2:
        runs.append(np.asarray(current_run, dtype=np.int32).reshape(-1, 1, 2))
    return runs


def _computed_left_apex_pixel(
    mapping: Optional[CourtMapping],
    keypoints: dict,
    conf_threshold: float,
) -> Optional[Tuple[float, float]]:
    """Returns the projected left arc apex unless a mapped detection exists."""
    if mapping is None or not mapping.court_detected:
        return None
    has_direct_apex = any(
        coordinates == NBA_LEFT_3PT_ARC_APEX
        and index in keypoints
        and keypoints[index][2] >= conf_threshold
        for index, coordinates in get_active_keypoints().items()
    )
    if has_direct_apex:
        return None
    return CourtMapper.court_to_pixel(
        NBA_LEFT_3PT_ARC_APEX,
        mapping.homography_matrix,
    )


def _draw_court_overlay(
    frame: np.ndarray, homography: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Projects court markings onto the frame and renders a top-down mini-map.

    Args:
        frame (np.ndarray): Frame to annotate.
        homography (np.ndarray): Image-to-court transform.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Annotated frame and top-down court map.
    """
    frame = _ensure_bgr(frame)
    inverse = np.linalg.inv(homography)
    court_center = np.asarray(
        [NBA_COURT_LENGTH / 2.0, NBA_COURT_WIDTH / 2.0, 1.0],
        dtype=np.float64,
    )
    if float((inverse @ court_center)[2]) < 0.0:
        inverse = -inverse
    overlay = frame.copy()
    height, width = overlay.shape[:2]
    for line in _court_lines():
        for image_line in _project_visible_line_runs(line, inverse, width, height):
            points = image_line.reshape(-1, 2)
            for start, end in zip(points[:-1], points[1:]):
                cv2.line(
                    overlay,
                    tuple(start),
                    tuple(end),
                    (0, 255, 255),
                    2,
                )

    mini_width, mini_height = 320, 180
    mini_map = np.zeros((mini_height, mini_width, 3), dtype=np.uint8)
    scale_x = (mini_width - 12) / NBA_COURT_LENGTH
    scale_y = (mini_height - 12) / NBA_COURT_WIDTH
    scale = min(scale_x, scale_y)
    offset_x = int((mini_width - NBA_COURT_LENGTH * scale) / 2)
    offset_y = int((mini_height - NBA_COURT_WIDTH * scale) / 2)
    for line in _court_lines():
        points = np.column_stack(
            (offset_x + line[:, 0] * scale, offset_y + line[:, 1] * scale)
        )
        cv2.polylines(
            mini_map,
            [np.rint(points).astype(np.int32)],
            False,
            (0, 190, 0),
            1,
        )
    overlay[8 : 8 + mini_height, 8 : 8 + mini_width] = mini_map
    return overlay, mini_map


def _annotate_frame(
    frame: np.ndarray,
    keypoints: dict,
    conf_threshold: float,
    mapping: Optional[CourtMapping] = None,
) -> np.ndarray:
    """Draws detected keypoints without projected court line overlays."""
    frame = _ensure_bgr(frame)
    annotated = frame.copy()
    active_keypoints = get_active_keypoints()
    landmark_names = {
        int(keypoint.value): keypoint.name
        for keypoint in CourtKeypoint
        if int(keypoint.value) >= 0
    }
    for index, (x, y, confidence) in sorted(keypoints.items()):
        if index in (13, 14) or confidence < conf_threshold:
            continue
        center = (int(round(x)), int(round(y)))
        cv2.circle(annotated, center, 5, (0, 0, 255), -1)
        name = landmark_names.get(index)
        label = (
            f"{index} {name} ({confidence:.2f})"
            if name is not None
            else f"{index} ({confidence:.2f})"
        )
        text_size, baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1
        )
        text_origin = (center[0] + 5, center[1] - 5)
        box_top_left = (
            text_origin[0] - 2,
            text_origin[1] - text_size[1] - baseline - 2,
        )
        box_bottom_right = (
            text_origin[0] + text_size[0] + 2,
            text_origin[1] + baseline + 2,
        )
        cv2.rectangle(
            annotated,
            box_top_left,
            box_bottom_right,
            (30, 30, 30),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    apex_pixel = _computed_left_apex_pixel(mapping, keypoints, conf_threshold)
    if apex_pixel is not None:
        apex_x, apex_y = apex_pixel
        height, width = annotated.shape[:2]
        if 0 <= apex_x < width and 0 <= apex_y < height:
            center = (
                min(max(int(round(apex_x)), 0), width - 1),
                min(max(int(round(apex_y)), 0), height - 1),
            )
            cv2.circle(annotated, center, 7, (0, 255, 0), -1)
            label = "LEFT_3PT_ARC_APEX (computed)"
            text_size, baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )
            label_x = min(
                max(center[0] + 8, 2),
                max(2, width - text_size[0] - 4),
            )
            label_y = center[1] - 8
            if label_y - text_size[1] - baseline - 2 < 0:
                label_y = min(
                    height - baseline - 2,
                    center[1] + text_size[1] + 8,
                )
            cv2.rectangle(
                annotated,
                (label_x - 2, label_y - text_size[1] - baseline - 2),
                (label_x + text_size[0] + 2, label_y + baseline + 2),
                (30, 30, 30),
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
    return annotated


def _annotate_and_report(
    mapper: CourtMapper,
    frame: np.ndarray,
    frame_number: int,
    conf_threshold: float,
    timestamp_ms: Optional[float] = None,
) -> np.ndarray:
    """Runs court mapping, logs its status, and annotates active keypoints.

    Args:
        mapper (CourtMapper): Loaded court keypoint mapper.
        frame (np.ndarray): Three-channel BGR input frame.
        frame_number (int): Frame number used in the terminal summary.
        conf_threshold (float): Minimum keypoint confidence.
        timestamp_ms (Optional[float]): Frame timestamp in milliseconds.

    Returns:
        np.ndarray: Annotated BGR frame.
    """
    frame = _ensure_bgr(frame)
    mapping = mapper.process_frame(
        frame,
        frame_number,
        float(frame_number) if timestamp_ms is None else timestamp_ms,
        conf_threshold=conf_threshold,
    )
    print(
        f"Frame {frame_number}: status={mapping.status}, "
        f"court_detected={mapping.court_detected}, "
        f"num_keypoints_used={mapping.num_keypoints_used}"
    )
    keypoints = mapper.detect_keypoints(frame, conf_threshold)
    landmark_names = {
        int(keypoint.value): keypoint.name
        for keypoint in CourtKeypoint
        if int(keypoint.value) >= 0
    }
    detected_summary = []
    for index, (x, y, confidence) in sorted(keypoints.items()):
        if confidence < conf_threshold:
            continue
        name = landmark_names.get(index)
        label = f"{index} {name}" if name is not None else str(index)
        detected_summary.append(
            f"{label} ({confidence:.2f}) at ({x:.1f}, {y:.1f})"
        )
    print(f"Frame {frame_number} detections: {detected_summary}")
    apex_pixel = _computed_left_apex_pixel(mapping, keypoints, conf_threshold)
    if apex_pixel is not None:
        print(
            "LEFT_3PT_ARC_APEX (computed): "
            f"court=({NBA_LEFT_3PT_ARC_APEX[0]:.3f}, "
            f"{NBA_LEFT_3PT_ARC_APEX[1]:.3f})m, "
            f"pixel=({apex_pixel[0]:.1f}, {apex_pixel[1]:.1f})"
        )
    return _annotate_frame(frame, keypoints, conf_threshold, mapping)


def main() -> None:
    """Runs the visualizer on an image or video and saves annotated output."""
    parser = argparse.ArgumentParser(
        description="Inspect raw YOLO court keypoint indices on an image or video."
    )
    parser.add_argument("input", type=Path, help="Input image or video path.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Local model weights path; defaults to COURT_MODEL_PATH or service weights.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Annotated output path. Defaults to <input-stem>_court_debug.<suffix>.",
    )
    parser.add_argument("--conf", type=float, default=0.0, help="Display confidence.")
    parser.add_argument("--max-frames", type=int, default=0, help="Video frame limit.")
    args = parser.parse_args()

    mapper = CourtMapper(model_path=str(args.model_path) if args.model_path else None)
    is_image = args.input.suffix.lower() in {
        ".bmp",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }
    if is_image:
        frame = _load_image(args.input)
        annotated = _annotate_and_report(
            mapper, frame, 0, args.conf
        )
        output_path = args.output or args.input.with_name(
            f"{args.input.stem}_court_debug.png"
        )
        if not cv2.imwrite(str(output_path), annotated):
            raise OSError(f"Could not write annotated image: {output_path}")
    else:
        capture = cv2.VideoCapture(str(args.input))
        if not capture.isOpened():
            raise FileNotFoundError(
                f"Could not open input video: {args.input}"
            )
        output_path = args.output or args.input.with_name(
            f"{args.input.stem}_court_debug{args.input.suffix}"
        )
        writer = None
        frame_number = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                annotated = _annotate_and_report(
                    mapper,
                    frame,
                    frame_number,
                    args.conf,
                    timestamp_ms,
                )
                if writer is None:
                    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(output_path),
                        fourcc,
                        fps,
                        (annotated.shape[1], annotated.shape[0]),
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not create annotated video: {output_path}")
                writer.write(annotated)
                frame_number += 1
                if args.max_frames > 0 and frame_number >= args.max_frames:
                    break
        finally:
            capture.release()
            if writer is not None:
                writer.release()
    print(f"Annotated output written to: {output_path}")


if __name__ == "__main__":
    main()
