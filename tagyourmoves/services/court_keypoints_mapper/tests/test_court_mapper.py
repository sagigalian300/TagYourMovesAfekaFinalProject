"""Focused tests for court mapping contracts and inference behavior."""

import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from contract.court.CourtMapping import CourtMapping
from src import court_mapper
from src import debug_visualize
from src.court_keypoints import (
    CourtKeypoint,
    NBA_KEYPOINTS_METERS,
    NBA_LEFT_3PT_ARC_APEX,
    NBA_RIGHT_3PT_ARC_APEX,
    get_active_keypoints,
)
from src.court_mapper import CourtMapper


def test_court_mapping_serializes_all_fields():
    mapping = CourtMapping(
        frame_number=7,
        timestamp_ms=233.3,
        court_detected=True,
        status="fresh",
        homography_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        num_keypoints_used=4,
        confidence=0.87,
    )

    serialized = json.loads(json.dumps(mapping.to_dict()))

    assert serialized["status"] == "fresh"
    assert serialized["confidence"] == pytest.approx(0.87)
    assert serialized["court_detected"] is True
    assert serialized["court_standard"] == "NBA"


def test_active_keypoints_contains_only_the_24_verified_landmarks():
    active = get_active_keypoints()
    expected = {
        0: (0.0, 0.0),
        1: (0.0, 0.914),
        2: (0.0, 5.18),
        3: (0.0, 10.06),
        4: (0.0, 14.326),
        6: (1.575, 7.62),
        7: (4.27, 0.914),
        8: (4.27, 14.326),
        9: (5.79, 5.18),
        10: (5.79, 7.62),
        11: (5.79, 10.06),
        12: (14.325, 0.0),
        18: (14.325, 0.0),
        19: (19.836, 7.62),
        21: (22.86, 5.18),
        22: (22.86, 7.62),
        23: (22.86, 10.06),
        24: (24.38, 0.914),
        25: (24.38, 14.326),
        26: (27.075, 7.62),
        27: (28.65, 0.0),
        28: (28.65, 0.914),
        29: (28.65, 5.18),
        30: (28.65, 10.06),
    }

    assert active == expected
    assert len(active) == len(NBA_KEYPOINTS_METERS) == 24
    assert 13 not in active
    assert all(int(keypoint) != 13 for keypoint in CourtKeypoint)
    assert set(active).isdisjoint(
        {5, 13, 14, 15, 16, 17, 20, 31, 32}
    )


def test_verified_landmark_enum_matches_full_court_mapping():
    active = get_active_keypoints()

    assert CourtKeypoint.TOP_LEFT_CORNER == 0
    assert active[int(CourtKeypoint.TOP_LEFT_CORNER)] == (0.0, 0.0)
    assert CourtKeypoint.LEFT_PAINT_TOP_BASELINE == 2
    assert active[int(CourtKeypoint.LEFT_PAINT_TOP_BASELINE)] == (0.0, 5.18)
    assert CourtKeypoint.LEFT_HOOP_CENTER == 6
    assert active[int(CourtKeypoint.LEFT_HOOP_CENTER)] == (1.575, 7.62)
    assert CourtKeypoint.LEFT_3PT_BREAK_TOP == 7
    assert active[int(CourtKeypoint.LEFT_3PT_BREAK_TOP)] == (4.27, 0.914)
    assert CourtKeypoint.LEFT_3PT_BREAK_BOTTOM == 8
    assert active[int(CourtKeypoint.LEFT_3PT_BREAK_BOTTOM)] == (4.27, 14.326)
    assert CourtKeypoint.LEFT_FREE_THROW_TOP == 9
    assert active[int(CourtKeypoint.LEFT_FREE_THROW_TOP)] == (5.79, 5.18)
    assert CourtKeypoint.LEFT_FREE_THROW_CENTER == 10
    assert active[int(CourtKeypoint.LEFT_FREE_THROW_CENTER)] == (5.79, 7.62)
    assert CourtKeypoint.LEFT_FREE_THROW_BOTTOM == 11
    assert active[int(CourtKeypoint.LEFT_FREE_THROW_BOTTOM)] == (5.79, 10.06)
    assert 13 not in active
    assert 16 not in active
    assert CourtKeypoint.HALF_COURT_TOP_SIDELINE == 12
    assert active[int(CourtKeypoint.HALF_COURT_TOP_SIDELINE)] == (14.325, 0.0)
    assert CourtKeypoint.HALF_COURT_TOP_SIDELINE_RIGHT == 18
    assert active[int(CourtKeypoint.HALF_COURT_TOP_SIDELINE_RIGHT)] == (14.325, 0.0)
    assert CourtKeypoint.RIGHT_3PT_ARC_APEX == 19
    assert active[int(CourtKeypoint.RIGHT_3PT_ARC_APEX)] == (19.836, 7.62)
    assert CourtKeypoint.RIGHT_FREE_THROW_TOP == 21
    assert active[int(CourtKeypoint.RIGHT_FREE_THROW_TOP)] == (22.86, 5.18)
    assert CourtKeypoint.RIGHT_FREE_THROW_CENTER == 22
    assert active[int(CourtKeypoint.RIGHT_FREE_THROW_CENTER)] == (22.86, 7.62)
    assert CourtKeypoint.RIGHT_3PT_BREAK_TOP == 24
    assert active[int(CourtKeypoint.RIGHT_3PT_BREAK_TOP)] == (24.38, 0.914)
    assert CourtKeypoint.RIGHT_3PT_BREAK_BOTTOM == 25
    assert active[int(CourtKeypoint.RIGHT_3PT_BREAK_BOTTOM)] == (24.38, 14.326)
    assert CourtKeypoint.TOP_RIGHT_CORNER == 27
    assert active[int(CourtKeypoint.TOP_RIGHT_CORNER)] == (28.65, 0.0)
    assert CourtKeypoint.RIGHT_PAINT_TOP_BASELINE == 29
    assert active[int(CourtKeypoint.RIGHT_PAINT_TOP_BASELINE)] == (28.65, 5.18)


def test_unmapped_arc_apexes_are_available_as_court_geometry():
    assert NBA_LEFT_3PT_ARC_APEX == (8.814, 7.62)
    assert NBA_RIGHT_3PT_ARC_APEX == (19.836, 7.62)
    assert len(get_active_keypoints()) == 24
    assert 13 not in get_active_keypoints()


def test_court_to_pixel_round_trips_through_image_to_court_homography():
    homography = [
        [0.02, 0.001, -1.0],
        [0.002, 0.015, -0.5],
        [0.00001, -0.00002, 1.0],
    ]

    pixel = CourtMapper.court_to_pixel(NBA_LEFT_3PT_ARC_APEX, homography)
    assert pixel is not None
    projected_court = CourtMapper.pixel_to_court_coords(
        pixel[0],
        pixel[1],
        homography,
    )

    assert projected_court == pytest.approx(NBA_LEFT_3PT_ARC_APEX)


def test_court_to_pixel_returns_none_for_missing_or_singular_homography():
    assert CourtMapper.court_to_pixel(NBA_LEFT_3PT_ARC_APEX, None) is None
    assert CourtMapper.court_to_pixel(
        NBA_LEFT_3PT_ARC_APEX,
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ) is None


def test_straight_court_lines_use_fifty_evenly_spaced_samples():
    line = np.asarray([[0.0, 2.0], [10.0, 2.0]])

    sampled = debug_visualize._sample_court_line(line)

    assert sampled.shape == (50, 2)
    assert sampled[0] == pytest.approx((0.0, 2.0))
    assert sampled[-1] == pytest.approx((10.0, 2.0))
    assert np.diff(sampled[:, 0]) == pytest.approx(np.full(49, 10.0 / 49))


def _mapper_with_four_landmarks(monkeypatch):
    active = {
        0: (0.0, 0.0),
        27: (28.65, 0.0),
        24: (28.65, 10.06),
        3: (0.0, 10.06),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: active)
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        0: (100.0, 100.0, 0.9),
        27: (900.0, 100.0, 0.9),
        24: (900.0, 500.0, 0.9),
        3: (100.0, 500.0, 0.9),
    }
    return mapper, np.zeros((600, 1000, 3), dtype=np.uint8)


def test_process_frame_uses_right_half_landmarks_without_flipping(monkeypatch):
    observed_targets = []
    original_find_homography = cv2.findHomography

    def capture_find_homography(source, target, *args):
        observed_targets.append(target.copy())
        return original_find_homography(source, target, *args)

    monkeypatch.setattr(
        court_mapper.cv2, "findHomography", capture_find_homography
    )
    monkeypatch.setattr(
        court_mapper.cv2,
        "flip",
        lambda *args: pytest.fail("Court frames must keep their native orientation."),
    )
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        21: (22.86, 5.18, 0.9),
        22: (22.86, 7.62, 0.9),
        23: (22.86, 10.06, 0.9),
        26: (27.075, 7.62, 0.9),
    }

    mapping = mapper.process_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        0,
        0.0,
    )

    assert mapping.status == "fresh"
    assert np.allclose(
        observed_targets[0],
        np.asarray(
            [
                (22.86, 5.18),
                (22.86, 7.62),
                (22.86, 10.06),
                (27.075, 7.62),
            ]
        ),
    )


def test_excessive_reprojection_error_carries_over_cached_mapping(monkeypatch):
    mapper, frame = _mapper_with_four_landmarks(monkeypatch)
    fresh = mapper.process_frame(frame, 0, 0.0)
    assert fresh.status == "fresh"

    monkeypatch.setattr(
        court_mapper.cv2,
        "findHomography",
        lambda *args: (np.eye(3), np.ones((4, 1), dtype=np.uint8)),
    )
    carried = mapper.process_frame(frame, 1, 33.3)

    assert carried.status == "carried_over"
    assert carried.homography_matrix == fresh.homography_matrix


def test_reprojection_guard_uses_ransac_inliers(monkeypatch):
    active = {
        0: (0.0, 0.0),
        1: (28.65, 0.0),
        2: (28.65, 15.24),
        3: (0.0, 15.24),
        18: (14.325, 7.62),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: active)
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        0: (100.0, 100.0, 0.9),
        1: (900.0, 100.0, 0.9),
        2: (900.0, 700.0, 0.9),
        3: (100.0, 700.0, 0.9),
        18: (10000.0, 10000.0, 0.9),
    }

    mapping = mapper.process_frame(
        np.zeros((800, 1000, 3), dtype=np.uint8),
        0,
        0.0,
    )

    assert mapping.status == "fresh"
    assert mapping.num_keypoints_used == 4


def test_process_frame_rejects_landmarks_over_ransac_court_tolerance(monkeypatch):
    active = {
        0: (0.0, 0.0),
        1: (28.65, 0.0),
        2: (28.65, 15.24),
        3: (0.0, 15.24),
        18: (16.0, 7.62),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: active)
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        0: (100.0, 100.0, 0.9),
        1: (673.0, 100.0, 0.9),
        2: (673.0, 404.8, 0.9),
        3: (100.0, 404.8, 0.9),
        18: (386.5, 252.4, 0.9),
    }

    mapping = mapper.process_frame(
        np.zeros((500, 800, 3), dtype=np.uint8),
        0,
        0.0,
    )

    assert mapping.status == "fresh"
    assert mapping.num_keypoints_used == 4


def test_singular_homography_is_rejected(monkeypatch):
    mapper, frame = _mapper_with_four_landmarks(monkeypatch)
    monkeypatch.setattr(
        court_mapper.cv2,
        "findHomography",
        lambda *args: (np.zeros((3, 3)), np.ones((4, 1), dtype=np.uint8)),
    )

    mapping = mapper.process_frame(frame, 0, 0.0)

    assert mapping.status == "lost"
    assert mapping.court_detected is False
    assert mapping.homography_matrix is None


def test_visualizer_labels_mapped_and_raw_keypoints_skipping_13_and_14(monkeypatch):
    labels = []
    backgrounds = []

    def capture_label(image, text, *args, **kwargs):
        labels.append(text)
        return image

    monkeypatch.setattr(debug_visualize.cv2, "putText", capture_label)
    monkeypatch.setattr(
        debug_visualize.cv2,
        "rectangle",
        lambda image, start, end, color, thickness: backgrounds.append(
            (start, end, color, thickness)
        ),
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    debug_visualize._annotate_frame(
        frame,
        {
            6: (25.0, 25.0, 0.9),
            9: (35.0, 35.0, 0.8),
            10: (40.0, 40.0, 0.99),
            11: (45.0, 45.0, 0.99),
            25: (60.0, 60.0, 0.84),
            32: (70.0, 70.0, 0.8),
            13: (50.0, 50.0, 0.99),
            14: (55.0, 55.0, 0.99),
        },
        0.5,
    )

    assert labels == [
        "6 LEFT_HOOP_CENTER (0.90)",
        "9 LEFT_FREE_THROW_TOP (0.80)",
        "10 LEFT_FREE_THROW_CENTER (0.99)",
        "11 LEFT_FREE_THROW_BOTTOM (0.99)",
        "25 RIGHT_3PT_BREAK_BOTTOM (0.84)",
        "32 (0.80)",
    ]
    assert len(backgrounds) == 6
    assert backgrounds[0][2:] == ((30, 30, 30), -1)
    assert backgrounds[1][2:] == ((30, 30, 30), -1)
    assert backgrounds[2][2:] == ((30, 30, 30), -1)
    assert backgrounds[3][2:] == ((30, 30, 30), -1)
    assert backgrounds[4][2:] == ((30, 30, 30), -1)
    assert backgrounds[5][2:] == ((30, 30, 30), -1)


def test_visualizer_does_not_draw_court_overlay(monkeypatch):
    monkeypatch.setattr(
        debug_visualize,
        "_draw_court_overlay",
        lambda *args: pytest.fail("Court lines must not be drawn in debug output."),
    )

    annotated = debug_visualize._annotate_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        {6: (25.0, 25.0, 0.9)},
        0.5,
    )

    assert annotated.shape == (100, 100, 3)


def test_visualizer_draws_computed_left_arc_apex_from_homography(monkeypatch):
    labels = []
    centers = []
    monkeypatch.setattr(
        debug_visualize.cv2,
        "putText",
        lambda image, text, *args, **kwargs: labels.append(text),
    )
    monkeypatch.setattr(
        debug_visualize.cv2,
        "circle",
        lambda image, center, *args, **kwargs: centers.append(center),
    )
    mapping = SimpleNamespace(
        court_detected=True,
        homography_matrix=np.eye(3).tolist(),
    )

    debug_visualize._annotate_frame(
        np.zeros((100, 100, 3), dtype=np.uint8),
        {},
        0.35,
        mapping,
    )

    assert centers == [(9, 8)]
    assert labels == ["LEFT_3PT_ARC_APEX (computed)"]


def test_visualizer_skips_computed_apex_outside_frame():
    mapping = SimpleNamespace(
        court_detected=True,
        homography_matrix=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    annotated = debug_visualize._annotate_frame(frame, {}, 0.35, mapping)

    assert np.array_equal(annotated, frame)


def test_court_overlay_is_invariant_to_homography_sign():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    positive, _ = debug_visualize._draw_court_overlay(frame, np.eye(3))
    negative, _ = debug_visualize._draw_court_overlay(frame, -np.eye(3))

    assert np.array_equal(positive, negative)


def test_visualizer_logs_court_mapping_status(capsys):
    class FakeMapper:
        def process_frame(
            self,
            frame,
            frame_number,
            timestamp_ms,
            conf_threshold,
        ):
            assert frame_number == 3
            assert timestamp_ms == 3.0
            assert conf_threshold == 0.35
            return SimpleNamespace(
                status="fresh",
                court_detected=True,
                homography_matrix=None,
                num_keypoints_used=8,
            )

        def detect_keypoints(self, frame, conf_threshold):
            return {25: (1500.0, 850.0, 0.84)}

    debug_visualize._annotate_and_report(
        FakeMapper(),
        np.zeros((100, 200, 3), dtype=np.uint8),
        3,
        0.35,
    )

    output = capsys.readouterr().out
    assert "status=fresh" in output
    assert "num_keypoints_used=8" in output
    assert "25 RIGHT_3PT_BREAK_BOTTOM (0.84) at (1500.0, 850.0)" in output


def test_visualizer_drawing_helpers_normalize_four_channel_frames():
    frame = np.zeros((220, 400, 4), dtype=np.uint8)
    identity = np.eye(3, dtype=np.float64)

    annotated = debug_visualize._annotate_frame(frame, {}, 0.5)
    overlaid, _ = debug_visualize._draw_court_overlay(frame, identity)

    assert annotated.shape == (220, 400, 3)
    assert overlaid.shape == (220, 400, 3)


def test_visible_line_projection_rejects_behind_camera_and_offscreen_points():
    line = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    behind_camera = np.diag([1.0, 1.0, -1.0])
    far_offscreen = np.asarray(
        [[1.0, 0.0, 500.0], [0.0, 1.0, 500.0], [0.0, 0.0, 1.0]]
    )

    assert debug_visualize._project_visible_line_runs(
        line, behind_camera, 100, 100
    ) == []
    assert debug_visualize._project_visible_line_runs(
        line, far_offscreen, 100, 100
    ) == []


def test_visible_line_projection_keeps_the_on_screen_part_of_a_segment():
    line = np.asarray([[-200.0, 50.0], [300.0, 50.0]])

    visible_runs = debug_visualize._project_visible_line_runs(
        line, np.eye(3), 100, 100
    )

    assert len(visible_runs) == 1
    assert len(visible_runs[0]) < 50
    points = visible_runs[0].reshape(-1, 2)
    assert np.all(points[:, 0] >= -100)
    assert np.all(points[:, 0] <= 200)


def test_standard_court_lines_include_center_circle():
    center_circle = debug_visualize._court_lines()[5]

    assert (center_circle[:, 0].min() + center_circle[:, 0].max()) / 2 == pytest.approx(
        14.325
    )
    assert (center_circle[:, 1].min() + center_circle[:, 1].max()) / 2 == pytest.approx(
        7.62
    )
def test_image_loader_falls_back_to_imdecode_for_unicode_paths(tmp_path, monkeypatch):
    image_path = tmp_path / "court_é.png"
    success, encoded = cv2.imencode(
        ".png", np.zeros((24, 32, 4), dtype=np.uint8)
    )
    assert success
    image_path.write_bytes(encoded.tobytes())
    monkeypatch.setattr(debug_visualize.cv2, "imread", lambda *args: None)

    image = debug_visualize._load_image(image_path)

    assert image.shape == (24, 32, 3)


def test_image_input_does_not_open_video_capture(tmp_path, monkeypatch):
    image_path = tmp_path / "court.png"
    assert cv2.imwrite(
        str(image_path), np.zeros((24, 32, 4), dtype=np.uint8)
    )
    output_path = tmp_path / "court_annotated.png"

    class FakeMapper:
        def process_frame(
            self,
            frame,
            frame_number,
            timestamp_ms,
            conf_threshold,
        ):
            return SimpleNamespace(
                status="lost",
                court_detected=False,
                num_keypoints_used=0,
            )

        def detect_keypoints(self, frame, conf_threshold):
            assert frame.ndim == 3 and frame.shape[2] == 3
            assert conf_threshold == 0.0
            return {}

    monkeypatch.setattr(
        debug_visualize, "CourtMapper", lambda model_path=None: FakeMapper()
    )
    monkeypatch.setattr(sys, "argv", [
        "debug_visualize",
        str(image_path),
        "--output",
        str(output_path),
    ])
    monkeypatch.setattr(
        debug_visualize.cv2,
        "VideoCapture",
        lambda *args: pytest.fail("Still images must not use VideoCapture."),
    )

    debug_visualize.main()

    assert output_path.is_file()


def test_square_stretch_coordinates_rescale_to_original_frame():
    class FakePoseModel:
        def __call__(self, frame, **kwargs):
            self.input_frame = frame.copy()
            self.input_shape = frame.shape
            self.kwargs = kwargs
            coordinates = np.zeros((1, 33, 2), dtype=np.float32)
            coordinates[0, 0] = (640.0, 640.0)
            coordinates[0, 25] = (1200.0, 1000.0)
            confidences = np.zeros((1, 33), dtype=np.float32)
            confidences[0, 0] = 0.9
            confidences[0, 25] = 0.84
            return [
                SimpleNamespace(
                    keypoints=SimpleNamespace(
                        xy=coordinates,
                        conf=confidences,
                    )
                )
            ]

    model = FakePoseModel()
    mapper = CourtMapper(model=model, stretch_to_square=False)
    frame = np.full((1080, 1920, 3), 127, dtype=np.uint8)
    scaled = mapper.detect_keypoints(frame, conf_threshold=0.35)

    assert model.input_shape == (1280, 1280, 3)
    assert np.array_equal(model.input_frame, cv2.resize(frame, (1280, 1280)))
    assert model.kwargs == {"imgsz": 1280, "conf": 0.01, "verbose": False}
    assert scaled[0] == pytest.approx((960.0, 540.0, 0.9))
    assert scaled[25] == pytest.approx((1800.0, 843.75, 0.84))


def test_pixel_projection_and_zone_classification():
    matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    assert CourtMapper.pixel_to_court_coords(10.0, 7.62, matrix) == pytest.approx(
        (10.0, 7.62)
    )
    assert CourtMapper.get_player_zone(2.0, 0.0, 2.0, 7.62, matrix) == "2pt"
    assert CourtMapper.get_player_zone(10.0, 0.0, 10.0, 7.62, matrix) == "3pt"
    assert CourtMapper.get_player_zone(2.0, 0.0, 2.0, 0.5, matrix) == "3pt"
    assert CourtMapper.get_player_zone(-1.0, 0.0, -1.0, 4.0, matrix) == "out_of_bounds"
    assert CourtMapper.get_player_zone(1.0, 0.0, 1.0, 1.0, None) == "unknown"


def test_carry_over_expires_after_fifteen_missed_frames(monkeypatch):
    keypoint_map = {
        0: (0.0, 0.0),
        1: (28.65, 0.0),
        2: (28.65, 15.24),
        3: (0.0, 15.24),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: keypoint_map)
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        0: (100.0, 100.0, 0.9),
        1: (900.0, 100.0, 0.8),
        2: (900.0, 700.0, 0.9),
        3: (100.0, 700.0, 0.8),
    }
    frame = np.zeros((800, 1000, 3), dtype=np.uint8)

    fresh = mapper.process_frame(frame, 0, 0.0)
    assert fresh.status == "fresh"
    assert fresh.confidence == pytest.approx(0.85)

    mapper.detect_keypoints = lambda frame, conf_threshold: {}
    carried = None
    for frame_number in range(1, 16):
        carried = mapper.process_frame(frame, frame_number, frame_number * 33.3)
        assert carried.status == "carried_over"
        assert carried.court_detected is True

    lost = mapper.process_frame(frame, 16, 16 * 33.3)
    assert lost.status == "lost"
    assert lost.court_detected is False
    assert lost.homography_matrix is None
    assert lost.confidence == 0.0


def test_frame_stride_reuses_cache_on_intermediate_frames(monkeypatch):
    keypoint_map = {
        0: (0.0, 0.0),
        1: (28.65, 0.0),
        2: (28.65, 15.24),
        3: (0.0, 15.24),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: keypoint_map)
    mapper = CourtMapper(model=object())
    inference_calls = []

    def detect(frame, conf_threshold):
        inference_calls.append(frame)
        return {
            0: (100.0, 100.0, 0.9),
            1: (900.0, 100.0, 0.9),
            2: (900.0, 700.0, 0.9),
            3: (100.0, 700.0, 0.9),
        }

    mapper.detect_keypoints = detect
    frame = np.zeros((800, 1000, 3), dtype=np.uint8)

    assert mapper.process_frame(frame, 10, 0.0, frame_stride=2).status == "fresh"
    assert mapper.process_frame(frame, 11, 33.3, frame_stride=2).status == "carried_over"
    assert mapper.process_frame(frame, 12, 66.6, frame_stride=2).status == "fresh"
    assert len(inference_calls) == 2


def test_static_camera_reuses_the_first_valid_homography(monkeypatch):
    keypoint_map = {
        0: (0.0, 0.0),
        1: (28.65, 0.0),
        2: (28.65, 15.24),
        3: (0.0, 15.24),
    }
    monkeypatch.setattr(court_mapper, "get_active_keypoints", lambda: keypoint_map)
    mapper = CourtMapper(model=object())
    mapper.detect_keypoints = lambda frame, conf_threshold: {
        0: (100.0, 100.0, 0.9),
        1: (900.0, 100.0, 0.9),
        2: (900.0, 700.0, 0.9),
        3: (100.0, 700.0, 0.9),
    }
    frame = np.zeros((800, 1000, 3), dtype=np.uint8)
    fresh = mapper.process_frame(frame, 0, 0.0, camera_mode="static")
    first_homography = fresh.homography_matrix

    def unexpected_inference(frame, conf_threshold):
        raise AssertionError("Static camera mode should reuse its first mapping.")

    mapper.detect_keypoints = unexpected_inference
    carried = mapper.process_frame(frame, 1, 33.3, camera_mode="static")

    assert carried.status == "carried_over"
    assert carried.homography_matrix == first_homography


def test_process_frame_converts_bgra_before_inference():
    mapper = CourtMapper(model=object())
    observed_shapes = []

    def capture_inference_frame(frame, conf_threshold):
        observed_shapes.append(frame.shape)
        return {}

    mapper.detect_keypoints = capture_inference_frame
    frame = np.zeros((20, 30, 4), dtype=np.uint8)

    mapper.process_frame(frame, 0, 0.0)

    assert observed_shapes == [(20, 30, 3)]


def test_missing_model_reports_expected_path(tmp_path):
    missing_path = tmp_path / "not-installed.pt"

    with pytest.raises(FileNotFoundError, match="not-installed.pt"):
        CourtMapper(model_path=str(missing_path))
