# CLAUDE.md

Guidance for working in this repo. Project overview and progress checklist: [README.md](README.md).

## Ground rules
- **Never commit data or checkpoints.** `data/` and `outputs/` are git-ignored. RailSem19 must not be redistributed, so it also can't go into a public demo asset bundle (showing our own model's results on a few example images is fine).
- When a README checklist item is finished and verified, tick it off in the same change.

## Environment
- macOS on Apple Silicon (M3 Pro, 18 GB RAM). Use the `mps` device locally and fall back to `cpu`. Heavy training may move to a CUDA machine, so keep the device configurable and never hard-code `cuda`.
- Python 3.12, managed with `uv`. Add dependencies with `uv add <pkg>`, and run everything through `uv run ...`.

## Commands
```bash
uv sync
uv run python scripts/check_env.py      # verify torch / MPS / OpenCV / transformers
uv run python scripts/check_data.py     # verify dataset layout + report frame rates
uv run python scripts/run_speed.py      # speed, videos and report for every clip
uv run python scripts/run_benchmark.py  # the 22 camera A clips with ground truth, one download at a time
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
- **Track gauge is 1435 mm** (standard gauge) and is the metric reference for the BEV. Gauge is measured between the inner faces of the railheads, not the rail centerlines.
- **Sleeper spacing is about 0.6 m but not constant**: it differs at switches and between track types. Don't use it as the scale reference; use it only as a matching prior.
- **Temporal aliasing**: if displacement per frame exceeds about half the sleeper spacing, sleeper matching becomes ambiguous. Know each sequence's fps and speed range before interpreting results.
- **RAIL-BENCH Odometry** (the evaluation data; `railvo.data.railbench`):
  - Images are `<frame>_<unix_ts>.png` at **10 Hz**, 4112×2504 (some scenes are 5472 px wide at ~4.5 Hz). Scenes 1–30 have ground-truth poses; 31–50 are the test split without them.
  - It provides lens intrinsics but **no camera height, tilt or LiDAR**. `railvo.bev.rail_pose` solves height and tilt from the rails in every frame.
  - There is no speed column: speed comes from the GNSS/IMU positions, averaged over 0.5 s.
  - Two cameras: scenes 1–22 at 10 Hz (camera A), scenes 23–30 at ~4.6 Hz (5472 px). Only camera A is tested; at 4.6 Hz the train moves several sleepers between images. In scenes 6 and 8 the train reverses; matching searches both ways, and the table gives the speed with a `reversing` flag.
  - `scripts/run_benchmark.py` deletes the PNGs it downloaded and keeps JPEG copies in `data/processed/railbench_jpg/`. Results from the frozen settings are in `outputs/benchmark/`; report later fixes separately from them. `--again` measures again with the current code (from the saved rail masks and JPEG copies) into `outputs/benchmark_fixed/`, which the report and chart use.
  - Non-commercial research use only; cite it and don't redistribute the dataset.
- **Pictures in the README** (`docs/images/`) are copied from the report by `scripts/run_speed.py --readme`. Showing our results on a few example frames is fine, with the credits in the README. RailSem19 asks to remove personal data first, so don't pick frames with people or cars up close.
- **A rail mask gives rail centers, 1507 mm apart** (gauge 1435 + railhead 72), so use that for scale.
- **The sleepers lie about 0.18 m below the rail tops** (`TRACKBED_DROP_M`). Scale comes from the rails but motion is measured on the sleepers; ignoring the difference makes speeds read 5% low.
- The Kalman settings were chosen on scene 11. Don't tune on the other clips; they are the test.
- OSDaR23 was used early on to validate the geometry and is no longer part of the project.
- **Aliasing at 10 Hz**: sleeper-only matching is ambiguous above about 3 m/s. Aperiodic texture (ballast) doesn't alias, so whole-strip correlation plus the Kalman prediction picks the right sleeper.
- **RailSem19**: 8,500 images at 1920×1080, with `uint8/` masks (255 = ignore) and 19 classes (`rs19-config.json`). Rail-relevant ids: 3 tram-track, 12 rail-track, 15 trackbed, 17 rail-raised, 18 rail-embedded.
- **RailSem19** dense masks are partly auto-generated and noisy. Label noise is a known issue, not a bug in our code.
- Coordinate frames: document each transform as `T_target_source` (it maps points from `source` into `target`).
