"""SegFormer fine-tuning on RailSem19 (plain PyTorch loop).

Device-agnostic (CUDA / MPS / CPU). Writes to <out_dir>/: config.json, log.csv, best.pt, last.pt.
"""

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
from transformers.utils import logging as hf_logging

from railvo.device import get_device
from railvo.seg.classes import CLASSES, IGNORE_INDEX
from railvo.seg.metrics import ConfusionMatrix
from railvo.seg.railsem19 import AugConfig, RailSem19


@dataclass
class TrainConfig:
    data_root: str
    out_dir: str
    backbone: str = "nvidia/mit-b2"
    input_hw: tuple[int, int] = (576, 1024)
    batch_size: int = 8
    max_iters: int = 20000
    lr: float = 6e-5
    head_lr_mult: float = 10.0
    weight_decay: float = 0.01
    warmup_iters: int = 500
    eval_every: int = 1000
    num_workers: int = 4
    freeze_encoder: bool = False  # decode-head-only baseline
    class_weighting: bool = True
    amp: bool = True  # used on CUDA only
    limit_train: int | None = None
    limit_val: int | None = None
    seed: int = 0
    class_names: list[str] = field(default_factory=lambda: list(CLASSES))


def class_weights(ds: RailSem19, max_images: int = 400) -> torch.Tensor:
    """ENet-style weights 1 / ln(1.02 + freq), from a deterministic subset of training labels."""
    counts = np.zeros(len(CLASSES), np.int64)
    step = max(1, len(ds) // max_images)
    for i in range(0, len(ds), step):
        _, lab = ds.load_raw(i)
        counts += np.bincount(lab[lab != IGNORE_INDEX], minlength=len(CLASSES))[: len(CLASSES)]
    freq = counts / max(counts.sum(), 1)
    w = 1.0 / np.log(1.02 + freq)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def build_model(cfg: TrainConfig) -> SegformerForSemanticSegmentation:
    hf_logging.set_verbosity_error()  # encoder-only checkpoint: "missing decode head" is expected
    return SegformerForSemanticSegmentation.from_pretrained(
        cfg.backbone,
        num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)},
        ignore_mismatched_sizes=True,
    )


def lr_factor(it: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_iters:
        return (it + 1) / cfg.warmup_iters
    return (1 - (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)) ** 1.0


@torch.no_grad()
def evaluate(model, loader, device) -> ConfusionMatrix:
    model.eval()
    cm = ConfusionMatrix(len(CLASSES))
    for img, lab in loader:
        img, lab = img.to(device), lab.to(device)
        logits = model(pixel_values=img).logits
        logits = F.interpolate(logits, size=lab.shape[-2:], mode="bilinear", align_corners=False)
        cm.update(logits.argmax(1), lab)
    model.train()
    return cm


def train(cfg: TrainConfig) -> Path:
    torch.manual_seed(cfg.seed)
    device = get_device()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    aug = AugConfig(out_hw=tuple(cfg.input_hw))
    train_ds = RailSem19(cfg.data_root, "train", train=True, aug=aug, limit=cfg.limit_train)
    val_ds = RailSem19(cfg.data_root, "val", train=False, aug=aug, limit=cfg.limit_val)
    loader_kw = dict(num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    train_dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(val_ds, max(1, cfg.batch_size // 2), shuffle=False, **loader_kw)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} -> {out}")

    weights = class_weights(train_ds).to(device) if cfg.class_weighting else None
    if weights is not None:
        print("class weights:", dict(zip(CLASSES, np.round(weights.cpu().numpy(), 2), strict=True)))

    model = build_model(cfg).to(device).train()
    enc_params = list(model.segformer.parameters())
    head_params = list(model.decode_head.parameters())
    if cfg.freeze_encoder:
        for p in enc_params:
            p.requires_grad_(False)
    groups = [{"params": head_params, "lr": cfg.lr * cfg.head_lr_mult}]
    if not cfg.freeze_encoder:
        groups.append({"params": enc_params, "lr": cfg.lr})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]

    use_amp = cfg.amp and device.type == "cuda"
    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "loss", "lr", "sec_per_iter", "val_miou", "val_acc", *CLASSES])
    best, it, t0, run_loss = -1.0, 0, time.perf_counter(), 0.0

    while it < cfg.max_iters:
        for img, lab in train_dl:
            for g, b in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = b * lr_factor(it, cfg)
            img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(pixel_values=img).logits
            logits = F.interpolate(
                logits.float(), size=lab.shape[-2:], mode="bilinear", align_corners=False
            )
            loss = F.cross_entropy(logits, lab, weight=weights, ignore_index=IGNORE_INDEX)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at iter {it}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item()
            it += 1

            if it % 20 == 0 or it == cfg.max_iters:
                spi = (time.perf_counter() - t0) / it
                eta_min = spi * (cfg.max_iters - it) / 60
                msg = f"it {it}/{cfg.max_iters} loss {run_loss / 20:.3f}"
                print(f"{msg} {spi:.2f}s/it eta {eta_min:.0f}m")
                log.writerow(
                    [
                        it,
                        run_loss / 20,
                        opt.param_groups[0]["lr"],
                        spi,
                        "",
                        "",
                        *[""] * len(CLASSES),
                    ]
                )
                run_loss = 0.0

            if it % cfg.eval_every == 0 or it == cfg.max_iters:
                cm = evaluate(model, val_dl, device)
                miou, ious = cm.miou(), cm.iou()
                print(
                    f"  val mIoU {miou:.4f} | "
                    + " ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, ious, strict=True))
                )
                log.writerow([it, "", "", "", miou, cm.pixel_acc(), *ious])
                ckpt = {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "iter": it,
                    "val_miou": miou,
                }
                torch.save(ckpt, out / "last.pt")
                if miou > best:
                    best = miou
                    torch.save(ckpt, out / "best.pt")
            log_f.flush()
            if it >= cfg.max_iters:
                break
    log_f.close()
    print(f"done. best val mIoU {best:.4f}")
    return out
