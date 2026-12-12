# Court Keypoints Mapper

## Overview and architecture

`court_keypoints_mapper` is a standalone FastAPI microservice that estimates a
projective transform from image pixels to NBA court coordinates. It uses local
YOLO11m-pose weights trained to detect 33 full-court keypoints (indices `0..32`). Frames are
stretched to `1280x1280` for inference by default, then predicted coordinates
are rescaled to their original image dimensions. The service exposes the
result as a `CourtMapping` contract, including its homography, confidence, and
whether the mapping was freshly estimated or reused.

The service owns an internal `contract/` copy so the Docker image does not
depend on repository-root files. The model weights are intentionally not
committed; put `yolo11m_court_v15_db_1280px_best.pt` in `weights/` or configure
`COURT_MODEL_PATH`.

## Contract specification

The `CourtMapping` object is returned by `POST /map` as JSON.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `frame_number` | `int` | Required | Sequential video frame number. |
| `timestamp_ms` | `float` | Required | Milliseconds since the video began. |
| `court_detected` | `bool` | Required | True when a usable homography is present. |
| `status` | `str` | `"lost"` | State of this frame's mapping. |
| `homography_matrix` | `Optional[List[List[float]]]` | `None` | 3x3 transform from original image pixels to NBA court meters. |
| `num_keypoints_used` | `int` | `0` | Number of RANSAC inlier keypoints used. |
| `confidence` | `float` | `0.0` | Mean confidence of the inlier keypoints, from 0.0 to 1.0. |
| `court_standard` | `str` | `"NBA"` | Court specification represented by the transform. |

`status` has three possible values:

- **`fresh`**: At least four assigned landmarks passed the confidence threshold
  and produced a valid homography with at least four RANSAC inliers and a mean
  image-space reprojection error no greater than 25 pixels.
- **`carried_over`**: Inference did not produce a new valid mapping, so the
  cached transform and its confidence are reused. Moving-camera mappings are
  retained through 15 consecutive missed frames; static-camera mappings are
  locked to the first valid transform.
- **`lost`**: No mapping is available, either because one has not yet been
  found or because the 15-frame moving-camera carry-over window expired. The
  matrix is `null`, `court_detected` is false, and confidence is zero.

## Coordinate system and preprocessing

Court coordinates are in meters, with the origin `(0, 0)` at the top-left
corner. Court length is `28.65m` along x and width is `15.24m` along y. The
left and right hoop centers are `(1.575, 7.62)` and `(27.075, 7.62)`.

For square-stretched inference, an original frame of width `orig_w` and height
`orig_h` is resized to `imgsz x imgsz`. Predicted coordinates are restored by:

```text
x_orig = x_pred * (orig_w / imgsz)
y_orig = y_pred * (orig_h / imgsz)
```

`get_player_zone` projects the player's bottom-center (foot point). A projected
point outside the court rectangle is `out_of_bounds`. Points within the corner
three-point strip (up to x=4.27m from the left baseline or from x=24.38m to the
right baseline, and within 0.914m of either sideline) are `3pt`. Elsewhere, a
point at least 7.24m from its nearest hoop is `3pt`; points closer to the hoop
are `2pt`. Without a homography, the zone is `unknown`.

## Verified keypoint reference

The trained model has 33 raw output indices (`0..32`). The following 24
geometric landmarks are enabled in `src/court_keypoints.py`. Unverified or
ambiguous indices are intentionally excluded from homography fitting.

| Court region | Landmark | Model index | NBA court coordinates (m) |
| --- | --- | ---: | --- |
| Left | `TOP_LEFT_CORNER` | 0 | `(0.0, 0.0)` |
| Left | `LEFT_CORNER_3_TOP` | 1 | `(0.0, 0.914)` |
| Left | `LEFT_PAINT_TOP_BASELINE` | 2 | `(0.0, 5.18)` |
| Left | `LEFT_PAINT_BOTTOM_BASELINE` | 3 | `(0.0, 10.06)` |
| Left | `LEFT_CORNER_3_BOTTOM` | 4 | `(0.0, 14.326)` |
| Left | `LEFT_HOOP_CENTER` | 6 | `(1.575, 7.62)` |
| Left | `LEFT_3PT_BREAK_TOP` | 7 | `(4.27, 0.914)` |
| Left | `LEFT_3PT_BREAK_BOTTOM` | 8 | `(4.27, 14.326)` |
| Left | `LEFT_FREE_THROW_TOP` | 9 | `(5.79, 5.18)` |
| Left | `LEFT_FREE_THROW_CENTER` | 10 | `(5.79, 7.62)` |
| Left | `LEFT_FREE_THROW_BOTTOM` | 11 | `(5.79, 10.06)` |
| Half court | `HALF_COURT_TOP_SIDELINE` | 12 | `(14.325, 0.0)` |
| Half court | `HALF_COURT_TOP_SIDELINE_RIGHT` | 18 | `(14.325, 0.0)` |
| Right | `RIGHT_3PT_ARC_APEX` | 19 | `(19.836, 7.62)` |
| Right | `RIGHT_FREE_THROW_TOP` | 21 | `(22.86, 5.18)` |
| Right | `RIGHT_FREE_THROW_CENTER` | 22 | `(22.86, 7.62)` |
| Right | `RIGHT_FREE_THROW_BOTTOM` | 23 | `(22.86, 10.06)` |
| Right | `RIGHT_3PT_BREAK_TOP` | 24 | `(24.38, 0.914)` |
| Right | `RIGHT_3PT_BREAK_BOTTOM` | 25 | `(24.38, 14.326)` |
| Right | `RIGHT_HOOP_CENTER` | 26 | `(27.075, 7.62)` |
| Right | `TOP_RIGHT_CORNER` | 27 | `(28.65, 0.0)` |
| Right | `RIGHT_CORNER_3_TOP` | 28 | `(28.65, 0.914)` |
| Right | `RIGHT_PAINT_TOP_BASELINE` | 29 | `(28.65, 5.18)` |
| Right | `RIGHT_PAINT_BOTTOM_BASELINE` | 30 | `(28.65, 10.06)` |

Homography estimation uses only these verified indices; unverified indices
`5, 13-17, 20, 31, 32` are not included in
`get_active_keypoints()` or `NBA_KEYPOINTS_METERS`. Inference uses the native
full-court frame without horizontal flipping, so left and right landmarks
preserve their model indices.

The exported checkpoint exposes 33 keypoints but no per-keypoint names. A
multi-image audit found no reliable output index for the left three-point arc
apex `(8.814, 7.62)`, so the apex remains court geometry rather than a model
landmark. `NBA_LEFT_3PT_ARC_APEX` and `NBA_RIGHT_3PT_ARC_APEX` define the
left/right arc apex coordinates. `CourtMapper.court_to_pixel` projects these
coordinates through the inverse homography; the visualizer draws
`LEFT_3PT_ARC_APEX (computed)` when the left apex is not directly mapped and
the projected location is inside the image.

A candidate homography is accepted only if it has at least four RANSAC inliers,
uses a court-space RANSAC threshold of `0.3m`, is invertible, and its mean
reprojection error (court landmarks projected back to the source image for
RANSAC inliers) is at most 25 pixels. Outlier matches do not invalidate an
otherwise consistent homography. Invalid estimates are treated as misses and
follow the normal carry-over behavior.

To visually inspect model output on sample left/right court views:

```powershell
python -m src.debug_visualize path\to\left_half.jpg
python -m src.debug_visualize path\to\right_half.jpg
python -m src.debug_visualize path\to\sample_video.mp4 --max-frames 100
```

The visualizer runs `CourtMapper.process_frame` for each input frame and prints
the mapping status and number of keypoints used. Its annotated output shows
detected keypoints with confidence at least `--conf`, excluding indices 13 and
14. Mapped points show their index and enum name; other points show their raw
index. Labels use dark backgrounds, and projected court lines are disabled.
Inference always stretches the frame to `imgsz` by `imgsz` (default
`1280 x 1280`), calls the model with `conf=0.01`, and rescales predictions to
the source image dimensions. When a court homography is available, the output
also marks the computed left three-point arc apex if it falls within the frame.
The configured `--conf` controls mapping and visualization filtering.

## Configuration and running

### Local

Run commands from this service directory. Install `requirements.txt`, place
the weights as described above, and start the API:

```powershell
pip install -r requirements.txt
$env:COURT_MODEL_PATH = "weights\yolo11m_court_v15_db_1280px_best.pt"
python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

`COURT_MODEL_PATH` overrides the default path. `CourtMapper` also accepts
`model_path`, `imgsz`, and a compatibility `stretch_to_square` argument;
inference always stretches to a square. `POST /map` accepts
multipart fields `image`, `frame_number`, and `timestamp_ms`; optional fields
are `camera_mode` (`moving` or `static`), `conf_threshold` (default `0.5`),
and `frame_stride` (default `1`). For stride-based inference, skipped frames
reuse the cache and count toward the moving-camera carry-over limit.

### Docker

Build from the service directory; the image includes its own source,
contracts, and weights directory:

```powershell
docker build -t tagyourmoves-court-keypoints-mapper .
docker run --rm -p 8000:8000 `
  -e COURT_MODEL_PATH=/app/weights/yolo11m_court_v15_db_1280px_best.pt `
  tagyourmoves-court-keypoints-mapper
```

The `.pt` file must be present in `weights/` at image-build time unless an
alternate model path is mounted into the container.

## Tests

Run the standalone service tests from its directory:

```powershell
pytest
```

The tests cover contract serialization, verified landmark coordinates,
homography reprojection validation, square-stretch coordinate conversion,
court projection and zone classification, model-path validation, and the
15-frame carry-over/reset boundary.
