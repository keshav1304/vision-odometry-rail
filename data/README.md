# Data

Nothing in `raw/` or `processed/` is committed.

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

## RAIL-BENCH Odometry → `raw/railbench_odometry/`

```bash
uv run python scripts/download_railbench.py --scenes 11 12 18 21
```

Fetches only those scenes (2-5 GB each) from the 140 GB archive; re-run to resume. Scenes 1-30 have ground-truth poses. Non-commercial research use only, and it may not be redistributed.

## Verify

```bash
uv run python scripts/check_data.py
```
