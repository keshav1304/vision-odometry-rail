import numpy as np
import torch

from railvo.seg.classes import CLASSES, IGNORE_INDEX, rs19_lut
from railvo.seg.metrics import ConfusionMatrix
from railvo.seg.railsem19 import split_of


def test_lut_maps_all_rs19_classes():
    lut = rs19_lut()
    assert all(lut[i] < len(CLASSES) for i in range(19))
    assert lut[255] == IGNORE_INDEX
    assert CLASSES[lut[17]] == "rail" and CLASSES[lut[18]] == "rail"
    assert CLASSES[lut[12]] == "track" and CLASSES[lut[3]] == "track"
    assert CLASSES[lut[5]] == "other"  # pole


def test_block_split_proportions_and_contiguity():
    splits = [split_of(i) for i in range(8500)]
    # 8 full blocks-of-1000 (800/100/100) + a final partial 500 that is all train
    assert splits.count("train") == 6900 and splits.count("val") == 800
    assert splits.count("test") == 800
    # blocks of 100 consecutive ids share a split
    assert all(len({splits[b * 100 + k] for k in range(100)}) == 1 for b in range(85))


def test_confusion_matrix_iou_ignores_255():
    cm = ConfusionMatrix(3)
    target = torch.tensor([0, 0, 1, 1, 2, IGNORE_INDEX])
    pred = torch.tensor([0, 1, 1, 1, 2, 0])
    cm.update(pred, target)
    # class0: tp1 fp0 fn1 -> 0.5 ; class1: tp2 fp1 fn0 -> 2/3 ; class2: 1
    assert np.allclose(cm.iou(), [0.5, 2 / 3, 1.0])
