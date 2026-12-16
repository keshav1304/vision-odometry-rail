"""Fine-tune SegFormer on RailSem19.

Smoke test (Mac, a few minutes):
    uv run python scripts/train_segformer.py --smoke
Full run (GPU box):
    uv run python scripts/train_segformer.py --name b2_full
Decode-head-only baseline:
    uv run python scripts/train_segformer.py --name b2_headonly --freeze-encoder --max-iters 4000
"""

import argparse
import time

from railvo.paths import get_path
from railvo.seg.train import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="run name (default: timestamp)")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-iters", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--input-hw", type=int, nargs=2, default=(576, 1024), metavar=("H", "W"))
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--no-class-weighting", action="store_true")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument(
        "--smoke", action="store_true", help="tiny run to check the pipeline end to end"
    )
    a = ap.parse_args()

    if a.smoke:
        a.name = a.name or "smoke"
        a.batch_size, a.max_iters, a.eval_every = 2, 40, 40
        a.limit_train, a.limit_val, a.num_workers = 64, 16, 2
    name = a.name or time.strftime("%Y%m%d_%H%M%S")

    cfg = TrainConfig(
        data_root=str(get_path("railsem19")),
        out_dir=str(get_path("outputs") / "segformer" / name),
        backbone=a.backbone,
        input_hw=tuple(a.input_hw),
        batch_size=a.batch_size,
        max_iters=a.max_iters,
        lr=a.lr,
        eval_every=a.eval_every,
        warmup_iters=min(500, a.max_iters // 10),
        num_workers=a.num_workers,
        freeze_encoder=a.freeze_encoder,
        class_weighting=not a.no_class_weighting,
        limit_train=a.limit_train,
        limit_val=a.limit_val,
    )
    train(cfg)


if __name__ == "__main__":
    main()
