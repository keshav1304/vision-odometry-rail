# Data

Nothing in `raw/` or `processed/` is committed.

## OSDaR23 → `raw/osdar23/`

Download from <https://data.fid-move.de/dataset/osdar23> **in a browser**. The server runs a bot-check, so `curl`/`wget` won't work. Unzip each archive so that every sequence gets its own folder:

```
raw/osdar23/
  1_calibration_1.1/
    1_calibration_1.1_labels.json   # OpenLABEL: annotations + calibration + streams
    rgb_center/ rgb_highres_center/ ir_center/ lidar/ radar/ novatel/ ...
  3_fire_site_3.1/
  ...
```

Start small; disk space is limited. Suggested first batch:
- `1_calibration_1.1`: calibration target, good for checking the LiDAR → RGB projection
- `9_station_ruebenkamp_9.1`: a station approach (speed changes)
- `12_vegetation_steady_12.1`: open track
- `18_vegetation_switch_18.1`: a switch (irregular sleepers)
- `19_vegetation_curve_19.1`: a curve (stress-tests the BEV)

## RailSem19 → `raw/railsem19/`

Register at <https://www.wilddash.cc/railsem19>, download, and unzip:

```
raw/railsem19/
  rs19-config.json
  jpgs/rs19_val/*.jpg
  uint8/rs19_val/*.png
  jsons/rs19_val/*.json
```

License: research use only, and it may not be redistributed.

## Verify

```bash
uv run python scripts/check_data.py
```
