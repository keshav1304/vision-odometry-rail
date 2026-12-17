"""Evaluate a trained checkpoint: per-class metrics, rail position error, resolution ceiling."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from railvo.seg.classes import CLASSES, IGNORE_INDEX
from railvo.seg.metrics import ConfusionMatrix
from railvo.seg.rail_lines import (
    rail_position_records,
    railsem19_pairs,
    summarize,
)
from railvo.seg.railsem19 import AugConfig, RailSem19
from railvo.seg.train import TrainConfig, build_model

RAIL = CLASSES.index("rail")


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(TrainConfig("", "", backbone=ckpt["config"]["backbone"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, x: torch.Tensor) -> torch.Tensor:
    logits = model(pixel_values=x).logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False).argmax(1)


def quarter_res_oracle(lab: torch.Tensor) -> torch.Tensor:
    """Best case for a 1/4-resolution output: the labels themselves, averaged down and back up."""
    valid = lab != IGNORE_INDEX
    onehot = F.one_hot(lab.where(valid, 0), len(CLASSES)).permute(0, 3, 1, 2).float()
    small = F.avg_pool2d(onehot * valid[:, None], 4)
    return F.interpolate(small, size=lab.shape[-2:], mode="bilinear", align_corners=False).argmax(1)


def class_table(cm: ConfusionMatrix) -> dict:
    prec, rec = cm.precision_recall()
    per = {
        c: {"iou": float(i), "precision": float(p), "recall": float(r)}
        for c, i, p, r in zip(CLASSES, cm.iou(), prec, rec, strict=True)
    }
    return {"miou": cm.miou(), "pixel_acc": cm.pixel_acc(), "classes": per}


def eval_railsem19(model, root: Path, split: str, hw, device, limit=None, workers=4) -> dict:
    ds = RailSem19(root, split, train=False, aug=AugConfig(out_hw=tuple(hw)), limit=limit)
    cm, oracle, records = ConfusionMatrix(len(CLASSES)), ConfusionMatrix(len(CLASSES)), []
    i = 0
    for x, lab in DataLoader(ds, 4, num_workers=workers):
        pred = predict(model, x.to(device)).cpu()
        cm.update(pred, lab)
        oracle.update(quarter_res_oracle(lab), lab)
        for p in pred.numpy():
            fid = ds.ids[i]
            pairs = railsem19_pairs(ds.root / "jsons" / "rs19_val" / f"{fid}.json")
            for r in rail_position_records(p == RAIL, pairs, (1080, 1920)):
                records.append({"image": fid, **r})
            i += 1
    return {
        "images": len(ds),
        **class_table(cm),
        "quarter_res_oracle": class_table(oracle),
        "rail_position": summarize(records),
        "rail_position_ego": summarize([r for r in records if r["ego"]]),
        "confusion": cm.mat.tolist(),
        "records": records,
    }
