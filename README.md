# Rail Vision Odometry

Measuring a train's speed from a single forward-facing camera, checked against GPS and motion-sensor data.

| We trained [SegFormer (MiT-B2)](https://arxiv.org/abs/2105.15203) on [RailSem19](https://www.wilddash.cc/railsem19) to find the rails | From the rails we measure speed, typically within 0.15 to 0.83 km/h |
|---|---|
| ![Camera image next to the network's output](docs/images/split_view.jpg) | ![Clip with the measured speed next to the true speed](docs/images/scene_21.webp) |
| Camera image on the left, its output on the right. [More details](#the-neural-network-that-finds-the-rails) | Checked against GPS and motion sensors on four clips. [More details](#results) |

Only the video and the lens calibration are used. The camera's height and tilt are worked out from the rails themselves.

## How it works

![The five steps of the method](docs/images/how_it_works.png)

1. **Find the rails.** A SegFormer network, fine-tuned on RailSem19, labels every pixel.
2. **Turn pixels into meters.** Standard track is 1435 mm between the rails. That known width gives the camera's height and tilt and the curve of the track in every frame, and with them the distance to every point on the track. Video from one camera normally has no scale; here the track provides it.
3. **Look from above.** The track 13 to 25 m ahead is redrawn as a flat strip in which one pixel is one centimeter.
4. **Measure the shift.** The strip is compared with the one from 0.1 s earlier at every shift from 0 to 3 m. The best match is the distance travelled.
5. **Filter.** Sleepers repeat about every 60 cm, so a shift that is wrong by one whole sleeper also matches well. A Kalman filter knows a train can't change speed abruptly, so it picks the right match and smooths the rest.

## The neural network that finds the rails

The network is SegFormer with its mid-size encoder, MiT-B2. It gives every pixel one of ten classes, and the speed measurement uses the rail pixels.

### What it learned from: RailSem19

[RailSem19](https://www.wilddash.cc/railsem19) is a set of 8,500 labeled images taken from the front of trains and trams.

<img src="docs/images/class_share.png" width="640" alt="Share of pixels per class; rails cover about 3%">

Because rails are so rare, a mistake on a rail pixel counts five times as much as one on vegetation. The labels are partly machine-made, so they contain errors too.

### Why SegFormer

![The network: image, encoder at four scales, decoder, class map](docs/images/network.png)

Rails are thin but run through the whole picture, and SegFormer looks at fine detail and the whole scene together. The colorful pictures are its real internal signals for one image: similar colors mean the network sees similar things.

SAM3 and Mask R-CNN were tested as well, but their accuracy was poor and they took very long to process an image. Other SegFormer sizes were also tested, and MiT-B2 gave the best results.

### How well it works

![Validation score during training and test score per class](docs/images/training.png)

The score levels off after about 16,000 steps, so longer training wouldn't help. Rail scores only 0.68 because one extra pixel of width costs a lot on something so thin. Its position, which is what matters here, is accurate: the typical error is 9 mm on the train's own track close to the camera.

![Predicted classes for four test images](docs/images/predictions.png)

*Four test images the network never trained on, each with its prediction on the right.*

<details>
<summary>Training settings</summary>

| Setting | Value |
|---|---|
| Model | SegFormer-B2, 27 million parameters, encoder pretrained on ImageNet (`nvidia/mit-b2`) |
| Length | 20,000 steps of 8 images at 1024×576, 97 minutes on one RTX PRO 4500 |
| Optimizer | AdamW, learning rate 6e-5 (ten times higher for the decoder), 500 warm-up steps, then linear decay |
| Loss | Cross-entropy, weighted by class frequency |
| Augmentation | Random scale, crop, horizontal flip, brightness, contrast, saturation |
| Score | Mean IoU 0.746 on held-out test images |

</details>

## Videos

The yellow bars are painted on the track every 5 m and moved only by the measured distance. If the speed is right, they stay glued to the same sleepers. Their labels are meters from where the clip started, not from the train.

| RAIL-BENCH scene 11 | RAIL-BENCH scene 12 |
|---|---|
| Gentle right curve into a station, then a slow stop at the end of the track. 0–24 km/h. | Speeding up through a station on almost straight track. 16–36 km/h. |
| ![Scene 11](docs/images/scene_11.webp) | ![Scene 12](docs/images/scene_12.webp) |
| **RAIL-BENCH scene 18** | **RAIL-BENCH scene 21** |
| The high-speed clip: straight track in dim light, with visible motion blur. 53–66 km/h. | Straight past freight sidings, then a left curve and a stop at a road crossing. 0–30 km/h. |
| ![Scene 18](docs/images/scene_18.webp) | ![Scene 21](docs/images/scene_21.webp) |

*Eight seconds of each clip.*

## Results

![Measured and true speed over time for each clip](docs/images/results.png)

| RAIL-BENCH clip | True speed | Typical error | Worst error | Distance, measured / true |
|---|---|---|---|---|
| Scene 11 | 0–24 km/h | **0.33 km/h** | 1.3 km/h | 115.4 / 115.8 m |
| Scene 12 | 16–36 km/h | **0.15 km/h** | 0.4 km/h | 216.6 / 215.5 m |
| Scene 18 | 53–66 km/h | **0.83 km/h** | 2.1 km/h | 323.1 / 326.8 m |
| Scene 21 | 0–30 km/h | **0.28 km/h** | 1.7 km/h | 125.7 / 125.8 m |

Typical error is the root mean square error over all frames, after the filter. The filter was set up on scene 11 only. One of its rules was corrected after looking at scene 18, so scene 18 is not a fully independent test.

## Why high speeds are less reliable

![Blurred ground, reading errors against speed, and scatter with and without blur](docs/images/high_speed.png)

- **Motion blur is the main cause.** At 65 km/h the train moves 18 cm in a hundredth of a second, so the stones and sleeper edges being matched smear into streaks.
- **The longer jump between frames is not the problem.** Skipping every other frame of the slower clips gives the same 1.5–1.8 m jump with sharp images. Those distances scatter by 0.7–0.9 cm, against 3.8 cm in the blurred clip.
- **A small steady error grows with speed.** Scene 18 reads about 1% low throughout, which the filter can't remove. The cause is still open.
- **There is a hard limit at 108 km/h:** the search covers 3 m between images, at 10 images per second.

This rests on one fast clip, which is also the darkest, so treat the size of the effect as an indication.

## Known limits

- The filter overshoots when the train stops and can briefly show about −1 km/h.
- A train standing at a switch needs a known camera height, because more than two rails are in view.
- The ground is assumed to lie 0.18 m below the top of the rails. An error of 3–4 cm there changes the speed by about 1%.
- Four clips (95 seconds) is a small test. All were filmed in daylight.

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and, for the videos, `ffmpeg`. It runs on Apple Silicon, CUDA or CPU.

```bash
uv sync
uv run python scripts/check_env.py

# Data: RailSem19 needs a free account, see data/README.md
uv run python scripts/download_railbench.py --scenes 11 12 18 21
uv run python scripts/check_data.py

# Network: train on a GPU (see docs/gpu_training.md), then score it
uv run python scripts/train_segformer.py --name b2_full
uv run python scripts/eval_segformer.py --run b2_full

# Speed: tables, figures, videos and outputs/speed/report.html
uv run python scripts/run_speed.py
uv run pytest
```

## Repository layout

```
configs/            dataset and output paths
data/               raw/ and processed/ data (git-ignored)
docs/               GPU training guide, figures for this page
scripts/            entry points: checks, download, training, evaluation, speed
src/railvo/
  data/             RAIL-BENCH download and loader
  calib/            camera model
  seg/              SegFormer training, evaluation, rail lines from masks
  bev/              camera pose from the rails, top-down strip
  tracking/         strip matching, Kalman filter
  viz/              figures, videos, report
  pipeline.py       all steps from images to speed
tests/              unit tests
outputs/            results and checkpoints (git-ignored)
```

## Data and credits

The pictures on this page show this project's results on a few example frames. The datasets themselves are not included; get them from their owners. Both are for non-commercial use.

- **RailSem19**, for training the network: [download](https://www.wilddash.cc/railsem19) (free registration). O. Zendel et al., [*RailSem19: A Dataset for Semantic Rail Scene Understanding*](https://openaccess.thecvf.com/content_CVPRW_2019/html/WAD/Zendel_RailSem19_A_Dataset_for_Semantic_Rail_Scene_Understanding_CVPRW_2019_paper.html), CVPR Workshops 2019. Images are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The four shown here, resized, come from the YouTube channels [1](https://www.youtube.com/channel/UCZXB_WOu2iSYZeWj1C4p2Zg), [2](https://www.youtube.com/user/Bstuff2k6), [3](https://www.youtube.com/user/esbek2), [4](https://www.youtube.com/user/zakopiec911) (in reading order).
- **RAIL-BENCH Odometry**, for testing the speed: [download](https://www.mrt.kit.edu/railbench/ego_motion_estimation). A. Bätz, P. Klasek, S.-Y. Ham and M. Lauer, [*Railway Artificial Intelligence Learning Benchmark (RAIL-BENCH)*](https://arxiv.org/abs/2604.22507), 2026.
- **SegFormer**, the network: E. Xie et al., [*SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*](https://arxiv.org/abs/2105.15203), NeurIPS 2021.

## What's next

The speed currently comes from matching the whole strip. The next step is to detect individual sleepers: first with classical peak detection, then with a small network trained on labels from SAM3 (made once, offline, so its speed doesn't matter there), to see whether tracking them beats whole-strip matching. After that: fix the overshoot at stops, find the cause of the 1% offset, and test on more fast clips.

<details>
<summary>Detailed checklist</summary>

### 0. Setup and checks
- [x] Repository structure, README, CLAUDE.md
- [x] Python environment builds (`uv sync`)
- [x] `check_env.py` passes (torch + MPS, OpenCV, transformers)
- [x] Get more moving data for evaluation: RAIL-BENCH Odometry scenes 11, 12, 18, 21 (95 s, 0-18.4 m/s)
- [x] Register on WildDash and download RailSem19 (8,500 images, 19 classes)
- [x] `check_data.py` passes for both datasets
- [x] Compute the aliasing limit: 0.5 × 0.6 m × 10 Hz ≈ **3 m/s (11 km/h)** for sleeper-only matching
- [x] Measure the speed range: the fast clip covers about three sleeper spacings per frame, so the clips **are aliased**

### 1. Data loading
- [x] Download single RAIL-BENCH scenes out of the 140 GB archive (`scripts/download_railbench.py`)
- [x] Loader: images, timestamps, lens calibration, ground-truth poses

### 2. Ground-truth speed
- [x] Speed per frame from the GNSS/IMU poses (least-squares velocity over 0.5 s)
- [x] Evaluation clips covering 0-18.4 m/s

### 3. Rail segmentation (SegFormer)
- [x] RailSem19 loader with remapped classes (10 classes, see `src/railvo/seg/classes.py`)
- [ ] Baseline: pretrained SegFormer, zero-shot, no fine-tuning
- [x] Fine-tune SegFormer (mit-b2) on RailSem19 (20k iterations, 1024×576, batch 8)
- [x] Report mIoU on RailSem19 (`scripts/eval_segformer.py`): **0.745 val / 0.746 test**; rail IoU 0.67 / 0.68
- [x] Check on footage it was not trained on (OSDaR23, annotated rails): near rails (≥150 px apart) found in 96% of rows, median center error ≈ 1 cm
- [ ] Optional: audit and clean noisy RailSem19 labels, then measure the mIoU change

### 4. Bird's-eye view (homography)
Camera height, tilt and the track curve are solved per frame from the two rails, with no extrinsics. 
- [x] Fit the ego-track rails from the mask (`src/railvo/bev/rail_pose.py`)
- [x] Warp to a BEV strip in which the rails are parallel (`src/railvo/bev/strip.py`)
- [x] Set metric scale from the 1435 mm gauge (1507 mm between the rail *centers* that a mask gives)
- [x] Correct for the sleepers lying about 0.18 m below the rail tops (measured earlier with OSDaR23 LiDAR; ignoring it makes speeds read 5% low)
- [x] Cross-check the scale: height 3.50-3.55 m vs. 3.51 m calibrated; checked on OSDaR23 clips
- [x] Handle curves (per-frame curvature, distance measured along the track)
- [ ] Switches: standing at one needs a known camera height, and the track is then found in only half of the frames

### 5. Sleeper detection (1D positions along the track)
Target output: sleeper centerline positions in meters along the track axis, per frame.

**5a. Classical baseline**
- [ ] Check the sleeper type in the RAIL-BENCH frames (concrete vs. wooden) and record it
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
- [x] Baseline: correlation of the whole BEV strip → displacement → speed (`src/railvo/tracking/correlate.py`)
- [x] 1D Kalman filter on that displacement (speed, acceleration): picks the right sleeper-sized peak, down-weights poor matches, coasts through bad frames (`src/railvo/tracking/kalman.py`)
- [x] Independent check on a clip never used for tuning (OSDaR23 `5_station_bergedorf_5.1`, 9.9 s, 35-39 km/h): RMSE 0.41 km/h, 101.7 m measured vs. 101.5 m
- [x] Run on every clip with videos, figures and an HTML report (`scripts/run_speed.py`)
- [ ] Same filter on individually detected sleepers, to compare against whole-strip matching
- [ ] Handle sleepers entering and leaving the view, and missed detections
- [ ] Optional: dense optical flow (RAFT) on the BEV as a third comparison

### 7. Evaluation
- [x] Speed RMSE per clip
- [ ] Errors broken out by speed band, with the aliasing limit marked
- [x] Failure analysis: motion blur against long jumps between frames
- [ ] Failure analysis: switches, vegetation, low speed
- [ ] Ablations: rail-mask source, sleeper detector (classical / SAM3 / distilled), tracker
- [x] Plots of predicted vs. ground-truth speed

### 8. Demo and write-up
- [ ] Side-by-side video with tracked sleepers (done without them: `scripts/run_speed.py`)
- [ ] Foxglove visualization (MCAP export)
- [ ] Jetson deployment + FPS numbers (optional)
- [ ] Write-up for the personal site

</details>
