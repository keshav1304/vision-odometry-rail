"""Benchmark SegFormer training speed on this machine: GPU compute vs. data loading.

uv run python scripts/bench_segformer.py --backbones nvidia/mit-b0 nvidia/mit-b2 --batch-sizes 2 4 8
"""

import argparse
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from railvo.device import get_device
from railvo.paths import get_path
from railvo.seg.classes import CLASSES
from railvo.seg.railsem19 import AugConfig, RailSem19
from railvo.seg.train import TrainConfig, build_model


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def mem_gb(dev: torch.device) -> float:
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    return float("nan")


def bench_compute(
    backbone: str, bs: int, hw: tuple[int, int], dev, iters: int
) -> tuple[float, float]:
    cfg = TrainConfig(data_root="", out_dir="", backbone=backbone)
    model = build_model(cfg).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x = torch.randn(bs, 3, *hw, device=dev)
    y = torch.randint(0, len(CLASSES), (bs, *hw), device=dev)
    times = []
    for i in range(iters + 3):  # 3 warm-up iterations
        t0 = time.perf_counter()
        # match training: bf16 autocast on CUDA, fp32 elsewhere
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(pixel_values=x).logits
        logits = F.interpolate(logits.float(), size=hw, mode="bilinear")
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sync(dev)
        if i >= 3:
            times.append(time.perf_counter() - t0)
    m = mem_gb(dev)
    del model, opt, x, y
    if dev.type == "mps":
        torch.mps.empty_cache()
    return sum(times) / len(times), m


def bench_loader(bs: int, workers: int, batches: int) -> float:
    ds = RailSem19(get_path("railsem19"), "train", train=True, aug=AugConfig())
    dl = DataLoader(ds, bs, shuffle=True, num_workers=workers, persistent_workers=workers > 0)
    it = iter(dl)
    next(it)  # worker start-up
    t0 = time.perf_counter()
    for _ in range(batches):
        next(it)
    return (time.perf_counter() - t0) / batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["nvidia/mit-b0", "nvidia/mit-b2"])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--hw", type=int, nargs=2, default=(576, 1024))
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--workers", type=int, nargs="+", default=[2, 4, 8])
    a = ap.parse_args()
    dev = get_device()
    hw = tuple(a.hw)
    train_imgs = 6900
    print(f"device={dev}, input {hw[1]}x{hw[0]}\n")

    print("data loading (sec per batch of 8):")
    for w in a.workers:
        print(f"  workers={w}: {bench_loader(8, w, 12):.2f}s")

    cols = f"{'backbone':<16}{'batch':>6}{'s/iter':>8}{'img/s':>7}{'mem GB':>8}"
    print(f"\n{cols}{'1 epoch':>10}{'20k iters':>11}")
    for bb in a.backbones:
        for bs in a.batch_sizes:
            try:
                spi, m = bench_compute(bb, bs, hw, dev, a.iters)
            except RuntimeError as e:  # OOM
                print(f"{bb:<16}{bs:>6}   failed: {str(e)[:60]}")
                continue
            epoch_min = spi * train_imgs / bs / 60
            total_h = spi * 20000 / 3600
            row = f"{bb:<16}{bs:>6}{spi:>8.2f}{bs / spi:>7.1f}{m:>8.1f}"
            print(f"{row}{epoch_min:>9.0f}m{total_h:>10.1f}h")


if __name__ == "__main__":
    main()
