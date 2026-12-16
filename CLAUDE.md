# CLAUDE.md

Guidance for working in this repo. Project overview and progress checklist: [README.md](README.md).

## Ground rules
- **Never commit data or checkpoints.** `data/` and `outputs/` are git-ignored. RailSem19 must not be redistributed, so it also can't go into a public demo asset bundle (showing our own model's predictions is fine).
- When a README checklist item is finished and verified, tick it off in the same change.

## Environment
- macOS on Apple Silicon (M3 Pro, 18 GB RAM). Use the `mps` device locally and fall back to `cpu`. Heavy training may move to a CUDA machine, so keep the device configurable and never hard-code `cuda`.
- Python 3.12, managed with `uv`. Add dependencies with `uv add <pkg>`, and run everything through `uv run ...`.

## Commands
```bash
uv sync
uv run python scripts/check_env.py      # verify torch / MPS / OpenCV / transformers
uv run python scripts/check_data.py     # verify dataset layout + report sensor rates
uv run pytest
uv run ruff check . && uv run ruff format .
```

## Code layout and conventions
- Library code lives in `src/railvo/`. `scripts/` only parses arguments and calls into the library. Notebooks are for exploration only, so move anything reused into `src/`.
- Paths come from `configs/paths.yaml` (or environment overrides), never absolute paths in code.
- Units are SI throughout (meters, seconds, m/s). Convert to km/h only for display. Put the unit in the variable name when it's ambiguous (`speed_mps`, `t_s`).
- Timestamps are float seconds (or int nanoseconds where precision matters). Always align sensors by timestamp, never by frame index.
- Add type hints and short docstrings. Unit-test pure geometry and filtering code: projection, homography, Kalman filter, metrics.

## Domain notes / gotchas
- **Track gauge is 1435 mm** (standard gauge, Hamburg S-Bahn/DB) and is the metric reference for the BEV. Gauge is measured between the inner faces of the railheads, not the rail centerlines.
- **Sleeper spacing is about 0.6 m but not constant**: it differs at switches and between track types. Don't use it as the scale reference; use it only as a matching prior.
- **Temporal aliasing**: if displacement per frame exceeds about half the sleeper spacing, sleeper matching becomes ambiguous. Know each sequence's fps and speed range before interpreting results.
- **OSDaR23** (verified on `1_calibration_1.1`):
  - Each sequence folder contains `<seq>_labels.json` (OpenLABEL: streams with `intrinsics_pinhole`, `coordinate_systems` with the extrinsics, and per-frame sync timestamps), a human-readable `calibration.txt`, and one folder per sensor. Files are named `<frame>_<unix_ts>.<ext>`.
  - Sensors: `rgb_{left,center,right}`, `rgb_highres_{left,center,right}`, `ir_{left,center,right}`, `lidar` (.pcd), `radar` (.png, 4 Hz), `novatel_oem7_{inspva,corrimu,insstdev}` (.csv). Everything else runs at **10 Hz**.
  - **Ground-truth velocity is in `novatel_oem7_inspva/*.csv`**: `north_velocity`, `east_velocity`, `up_velocity` (m/s), plus lat/lon/height and roll/pitch/azimuth. Speed = the horizontal norm; no differentiation needed.
  - **Reference frame `base`**: X = driving direction, Y = left, Z = up. **The XY plane is the top of the rails (Z = 0).** Camera extrinsics are given relative to it, so a ground-plane homography can be computed directly from the calibration (a useful reference for the mask-based BEV).
  - Size: about 95 MB per multi-sensor frame. Sequences have 10–100 frames (1–10 s).
  - On disk: `1_calibration_1.1` (~0 m/s, wooden sleepers), `9_station_ruebenkamp_9.3` (8.2 m/s), `19_vegetation_curve_19.1` (11.4 m/s), `12_vegetation_steady_12.1` (0 m/s; **trimmed to frames 0–9**; the original labels are kept as `*_labels.full.json.bak`). The moving clips have concrete sleepers. Sequence names don't say whether the train moves ("steady" = standing still), so check with `scripts/gt_speed.py`.
  - Use the official [RailLabel](https://github.com/DSD-DBS/raillabel) package for the JSON if our own parsing gets fiddly.
- **Aliasing at 10 Hz**: sleeper-only matching is ambiguous above about 3 m/s. Aperiodic texture (ballast) doesn't alias, so whole-BEV correlation can supply the coarse displacement while sleepers refine it.
- **RailSem19**: 8,500 images at 1920×1080, with `uint8/` masks (255 = ignore) and 19 classes (`rs19-config.json`). Rail-relevant ids: 3 tram-track, 12 rail-track, 15 trackbed, 17 rail-raised, 18 rail-embedded.
- **RailSem19** dense masks are partly auto-generated and noisy. Label noise is a known issue, not a bug in our code.
- Coordinate frames: document each transform as `T_target_source` (it maps points from `source` into `target`).
