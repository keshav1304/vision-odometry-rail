"""Evaluate a trained SegFormer on RailSem19.

uv run python scripts/eval_segformer.py --run b2_full

Writes <outputs>/segformer/<run>/eval/: metrics.json and rail_rows_*.csv.
"""

import argparse
import json

import pandas as pd

from railvo.device import get_device
from railvo.paths import get_path
from railvo.seg.evaluate import (
    eval_railsem19,
    load_checkpoint,
)


def show(title: str, s: dict) -> None:
    print(f"\n{title}")
    print(pd.DataFrame(s).T.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    run = get_path("outputs") / "segformer" / a.run
    out = run / "eval"
    out.mkdir(exist_ok=True)
    device = get_device()
    model, ckpt = load_checkpoint(run / a.ckpt, device)
    print(f"{a.ckpt}: iter {ckpt['iter']}, val mIoU in training {ckpt['val_miou']:.4f}")
    result = {"checkpoint": a.ckpt, "iter": ckpt["iter"]}

    for split in a.splits:
        hw = ckpt["config"]["input_hw"]
        r = eval_railsem19(model, get_path("railsem19"), split, hw, device, a.limit)
        pd.DataFrame(r.pop("records")).to_csv(out / f"rail_rows_{split}.csv", index=False)
        result[split] = r
        print(f"\n=== {split}: mIoU {r['miou']:.4f}, pixel acc {r['pixel_acc']:.4f}")
        t = pd.DataFrame(r["classes"]).T
        t["iou_quarter_res_oracle"] = [
            c["iou"] for c in r["quarter_res_oracle"]["classes"].values()
        ]
        print(t.round(3).to_string())
        show("rail position, all tracks", r["rail_position"])
        show("rail position, widest (ego) track", r["rail_position_ego"])

    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
