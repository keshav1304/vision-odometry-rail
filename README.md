# Rail Vision Odometry

Estimating a train's speed from a single forward-facing camera by tracking the sleepers (ties) as they pass under it. Every result is checked against GNSS/IMU ground truth.

The project chains classical geometry with fine-tuned foundation models:

```
 RGB frame ──► SegFormer rail mask ──► rail fit ──► homography (BEV, metric via 1435 mm gauge)
                                                          │
 LiDAR ──► projection onto RGB (calibration check,        ▼
           ground plane for scale cross-check)   sleeper positions along the track (1D), from:
                                                   • classical BEV intensity profile (baseline)
                                                   • SAM3 on BEV crops (offline labeler)
                                                   • distilled 1D heatmap detector (final model)
                                                          │
                                                          ▼
                                       1D tracking along track axis
                                (Kalman filter on sleepers  vs.  phase-correlation baseline)
                                                          │
                                                          ▼
                                       speed estimate ──► compare with GNSS/IMU ground truth
```

## Why it's interesting

- **Metric scale from a monocular camera.** Monocular visual odometry normally recovers motion only up to scale. Here the standard track gauge (1435 mm) fixes the bird's-eye-view (BEV) scale, so speeds come out in m/s with no alignment step.
- **The right output for the job.** The tracker only needs each sleeper's position along the track, not its mask. In the BEV, sleeper detection therefore becomes 1D peak detection rather than instance segmentation.
- **Foundation models → deployable models.** SAM3 is too heavy to run on every frame at the edge. It runs offline on BEV crops to label sleepers, alongside a classical labeler for the easy frames. A small 1D heatmap detector (e.g. on a frozen DINOv2 backbone) is then distilled from those labels.
- **An honest failure analysis.** Sleepers are about 0.6 m apart, so per-frame matching becomes ambiguous (temporal aliasing) once the train moves more than about 0.3 m between frames. The Kalman filter's motion prior is what resolves that ambiguity; the phase-correlation baseline has no such prior. Results are broken out by speed band to show exactly where each method breaks.

## Datasets

| Dataset | Used for | Access | License |
|---|---|---|---|
| [OSDaR23](https://data.fid-move.de/dataset/osdar23) | LiDAR + RGB, calibration, GNSS/IMU ground truth, evaluation | Browser download (bot-check blocks scripts) | Sensor data CC BY-SA 3.0 DE; annotations CC0 |
| [RailSem19](https://www.wilddash.cc/railsem19) | SegFormer fine-tuning (rail / track-bed classes) | WildDash account required | Research-only; **do not redistribute** |
| [RAIL-BENCH](https://www.mrt.kit.edu/railbench/ego_motion_estimation) (later) | Longer odometry sequences, standardized splits | TBD | TBD |

Raw data lives in `data/raw/` and is never committed. See [data/README.md](data/README.md) for the expected layout.

## Repository layout

```
configs/            YAML configs (paths, model + training params)
data/               raw/ and processed/ data (git-ignored)
src/railvo/
  data/             dataset loaders (OSDaR23, RailSem19)
  calib/            camera/LiDAR calibration, point projection
  seg/              SegFormer fine-tuning + inference
  bev/              rail fitting, homography, metric scale
  sleepers/         classical profile detector, SAM3 labeler, 1D heatmap detector
  tracking/         1D Kalman sleeper tracker, phase-correlation baseline
  eval/             ground-truth speed, metrics, plots
  viz/              overlays and videos
scripts/            entry points (environment/data checks, training, evaluation)
notebooks/          exploration only; real logic lives in src/
tests/              unit tests (geometry, Kalman filter, metrics)
outputs/            figures, videos, checkpoints (git-ignored)
```

## Setup

```bash
uv sync                          # creates .venv with Python 3.12 and all dependencies
uv run python scripts/check_env.py
uv run python scripts/check_data.py
```

## Progress

### 0. Setup and checks
- [x] Repository structure, README, CLAUDE.md
- [x] Python environment builds (`uv sync`)
- [x] `check_env.py` passes (torch + MPS, OpenCV, transformers)
- [x] Download OSDaR23 calibration sequence (`1_calibration_1.1`)
- [x] Download OSDaR23 driving sequences: `9_station_ruebenkamp_9.3` (29 km/h), `19_vegetation_curve_19.1` (41 km/h), `12_vegetation_steady_12.1` (stationary, trimmed to 10 frames)
- [ ] Get more moving data for evaluation (more OSDaR23 sequences and/or RAIL-BENCH Odometry)
- [x] Register on WildDash and download RailSem19 (8,500 images, 19 classes)
- [x] `check_data.py` passes for both datasets
- [x] Measure the actual sensor rates in OSDaR23: **cameras, LiDAR and INS all run at 10 Hz; radar at 4 Hz**
- [x] Compute the aliasing limit: 0.5 × 0.6 m × 10 Hz ≈ **3 m/s (11 km/h)** for sleeper-only matching
- [x] Measure the ground-truth speed range of each driving sequence (`scripts/gt_speed.py`): moving clips run 1.4–1.9 sleeper spacings per frame, so they **are aliased**

### 1. Data loading and LiDAR → RGB overlay
- [x] OSDaR23 loader: frames, timestamps, LiDAR PCD, calibration (intrinsics and extrinsics), INS
- [x] Project LiDAR points into the RGB image, colored by depth (`scripts/lidar_overlay.py`)
- [x] Visually confirm the projection lines up (cars, ground objects, fence; camera-LiDAR dt < 1 ms)
- [ ] Fit a ground plane from the LiDAR points on the track

### 2. Ground-truth speed
- [x] Parse the GNSS/IMU stream and sync it with the camera timestamps
- [x] Ground-truth speed per frame from INS velocity (agrees with GNSS-position speed to within 0.04 m/s)
- [ ] Plot speed per sequence; choose evaluation sequences that cover a range of speeds

### 3. Rail segmentation (SegFormer)
- [ ] RailSem19 loader with remapped classes (rail, track bed, background)
- [ ] Baseline: pretrained SegFormer, zero-shot, no fine-tuning
- [ ] Fine-tune SegFormer (mit-b2) on RailSem19
- [ ] Report mIoU on the RailSem19 validation split
- [ ] Qualitative check on OSDaR23 (the domain shift)
- [ ] Optional: audit and clean noisy RailSem19 labels, then measure the mIoU change

### 4. Bird's-eye view (homography)
- [ ] Fit the ego-track rails (polyline / spline) from the mask
- [ ] Compute the homography to a BEV strip in which the rails are parallel
- [ ] Set metric scale from the 1435 mm gauge
- [ ] Cross-check that scale against the LiDAR ground plane
- [ ] Handle curves (limit the BEV to the near field, or fit per frame)

### 5. Sleeper detection (1D positions along the track)
Target output: sleeper centerline positions in meters along the track axis, per frame.

**5a. Classical baseline**
- [ ] Check the sleeper type in the OSDaR23 frames (concrete vs. wooden) and record it
- [ ] Row-average the BEV strip between the rails → 1D intensity profile along the track
- [ ] Detrend / band-pass the profile around the expected sleeper frequency (~0.6 m), then detect peaks
- [ ] Optional second baseline: LSD / Hough line segments in the BEV
- [ ] Document the failure cases (shadows, vegetation, covered sleepers, low contrast)

**5b. Labels (classical + SAM3)**
- [ ] Run SAM3 on BEV crops with a neutral prompt ("railway sleeper" / "railroad tie", not "wooden")
- [ ] Turn the masks into centerline positions; filter on orientation, width and spacing priors
- [ ] Merge the label sources: classical peaks on high-confidence frames, SAM3 on the hard ones
- [ ] Hand-label a small held-out set (~100 BEV strips) as a clean test set
- [ ] Measure the precision/recall of each label source against that test set

**5c. Distilled 1D sleeper-line detector**
- [ ] Model: BEV strip → 1D heatmap along the track (CenterNet-style, Gaussian targets)
- [ ] Backbone comparison: small CNN vs. frozen DINOv2 + light head
- [ ] Train on the merged labels; evaluate on the hand-labeled test set
- [ ] Compare classical vs. SAM3 vs. distilled: detection F1, downstream speed RMSE, FPS

### 6. Tracking and speed
- [ ] Baseline: 1D phase correlation on the BEV strip → displacement → speed
- [ ] 1D Kalman filter (state: position, velocity) with gated nearest-neighbor sleeper association
- [ ] Handle sleepers entering and leaving the view, and missed detections
- [ ] Optional: dense optical flow (RAFT) on the BEV as a third comparison

### 7. Evaluation
- [ ] Speed RMSE / MAE per sequence and overall
- [ ] Errors broken out by speed band, with the aliasing limit marked
- [ ] Failure analysis: switches, stations, low speed, vegetation, motion blur
- [ ] Ablations: rail-mask source, sleeper detector (classical / SAM3 / distilled), tracker
- [ ] Plots of predicted vs. ground-truth speed

### 8. Demo and write-up
- [ ] Side-by-side video: RGB + LiDAR overlay | BEV with tracked sleepers | speed plot
- [ ] Foxglove visualization (MCAP export)
- [ ] Jetson deployment + FPS numbers (optional)
- [ ] Write-up for the personal site
