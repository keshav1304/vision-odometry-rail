"""Sanity-check the Python environment: core libs, accelerator, and a SegFormer forward pass."""

import platform
import sys
import time

OK, FAIL = "\033[32mOK\033[0m", "\033[31mFAIL\033[0m"
failures: list[str] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        print(f"[{OK}] {name}: {detail}")
    except Exception as e:  # noqa: BLE001 - report every failure, keep going
        failures.append(name)
        print(f"[{FAIL}] {name}: {type(e).__name__}: {e}")


def _python():
    assert sys.version_info[:2] == (3, 12), f"expected 3.12, got {sys.version.split()[0]}"
    return f"{sys.version.split()[0]} on {platform.machine()}"


def _numpy_cv():
    import cv2
    import numpy as np

    img = np.zeros((64, 64, 3), np.uint8)
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [63, 0], [63, 63], [0, 63]]),
        np.float32([[8, 0], [55, 0], [63, 63], [0, 63]]),
    )
    cv2.warpPerspective(img, H, (64, 64))
    return f"numpy {np.__version__}, opencv {cv2.__version__} (warpPerspective ok)"


def _torch_device():
    import torch

    from railvo.device import get_device

    dev = get_device()
    a = torch.randn(512, 512, device=dev)
    (a @ a).sum().item()
    return f"torch {torch.__version__}, device={dev}"


def _segformer():
    import torch
    from transformers import SegformerForSemanticSegmentation
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # mit-b0 has no decode head; "MISSING" weights are expected

    from railvo.device import get_device

    dev = get_device()
    # Small ImageNet-pretrained encoder (~15 MB); also verifies Hugging Face Hub access.
    model = (
        SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b0", num_labels=3, ignore_mismatched_sizes=True
        )
        .to(dev)
        .eval()
    )
    x = torch.randn(1, 3, 512, 512, device=dev)
    with torch.no_grad():
        model(pixel_values=x)  # warm-up
        t0 = time.perf_counter()
        out = model(pixel_values=x).logits
        if dev.type == "mps":
            torch.mps.synchronize()
        dt = (time.perf_counter() - t0) * 1000
    return f"mit-b0 logits {tuple(out.shape)} in {dt:.0f} ms on {dev}"


def _paths():
    from railvo.paths import get_path

    return ", ".join(f"{k}={get_path(k)}" for k in ("railsem19", "railbench"))


if __name__ == "__main__":
    check("python", _python)
    check("numpy/opencv", _numpy_cv)
    check("torch + accelerator", _torch_device)
    check("paths config", _paths)
    check("segformer forward", _segformer)
    print()
    print("All checks passed." if not failures else f"Failed: {', '.join(failures)}")
    sys.exit(1 if failures else 0)
