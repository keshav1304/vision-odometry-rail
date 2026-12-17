import numpy as np
import torch

from railvo.seg.metrics import ConfusionMatrix
from railvo.seg.rail_lines import (
    RailPair,
    rail_position_records,
    row_runs,
    summarize,
    x_at_rows,
)


def test_row_runs():
    c, w = row_runs(np.array([1, 1, 0, 0, 1, 1, 1, 0], bool))
    assert np.allclose(c, [0.5, 5]) and np.allclose(w, [2, 3])
    assert row_runs(np.zeros(5, bool))[0].size == 0


def test_x_at_rows_interpolates_and_masks_outside():
    x = x_at_rows(np.array([[10, 20], [0, 0]], float), np.array([-1, 10, 30.0]))
    assert np.isnan(x[[0, 2]]).all() and x[1] == 5


def _pair():
    ys = np.array([0.0, 199.0])
    return RailPair(np.stack([[100, 100], ys], 1), np.stack([[200, 200], ys], 1), ego=True)


def test_known_shift_is_recovered_and_width_does_not_matter():
    for half in (1, 6):
        mask = np.zeros((200, 400), bool)
        mask[:, 105 - half : 105 + half + 1] = True  # left rail, 5 px right of truth
        mask[:, 200 - half : 200 + half + 1] = True  # right rail, exact
        rec = rail_position_records(mask, [_pair()], (200, 400))
        assert np.allclose([r["off_left"] for r in rec], 5)
        assert np.allclose([r["off_right"] for r in rec], 0)
        s = summarize(rec)["all"]
        assert s["found"] == 1 and np.isclose(s["gauge_bias_pct"], -5)


def test_downscaled_mask_and_missing_rail():
    mask = np.zeros((100, 200), bool)  # half resolution, left rail only
    mask[:, 50] = True  # covers original px 100-101, center 100.5
    s = summarize(rail_position_records(mask, [_pair()], (200, 400)))["all"]
    assert s["found"] == 0.5 and s["both_found"] == 0 and np.isclose(s["median_err_px"], 0.5)


def test_precision_recall():
    cm = ConfusionMatrix(2)
    cm.update(torch.tensor([1, 1, 1, 0]), torch.tensor([1, 0, 1, 1]))
    p, r = cm.precision_recall()
    assert np.allclose(p[1], 2 / 3) and np.allclose(r[1], 2 / 3)
