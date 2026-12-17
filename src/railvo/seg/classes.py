"""Our segmentation label set and the mapping from RailSem19's 19 classes.

Everything not in our named classes maps to `other` (trained, not ignored), so the model learns
that poles, vehicles, people etc. are *not* rail/track. RailSem19's unlabeled (255) is ignored.
"""

import numpy as np

IGNORE_INDEX = 255

CLASSES: list[str] = [
    "other",
    "rail",
    "track",
    "trackbed",
    "vegetation",
    "terrain",
    "sky",
    "construction",
    "road",
    "sidewalk",
]

# BGR colors for visualization
COLORS_BGR = np.array(
    [
        [190, 190, 190],  # other
        [255, 255, 0],  # rail (cyan)
        [140, 150, 230],  # track
        [40, 40, 90],  # trackbed
        [35, 142, 107],  # vegetation
        [152, 251, 152],  # terrain
        [180, 130, 70],  # sky
        [70, 70, 70],  # construction
        [128, 64, 128],  # road
        [232, 35, 244],  # sidewalk
    ],
    dtype=np.uint8,
)

# RailSem19 id -> our class name
_RS19_TO_OURS = {
    0: "road",
    1: "sidewalk",
    2: "construction",
    3: "track",  # tram-track
    4: "other",  # fence
    5: "other",  # pole
    6: "other",  # traffic-light
    7: "other",  # traffic-sign
    8: "vegetation",
    9: "terrain",
    10: "sky",
    11: "other",  # human
    12: "track",  # rail-track
    13: "other",  # car
    14: "other",  # truck
    15: "trackbed",
    16: "other",  # on-rails
    17: "rail",  # rail-raised
    18: "rail",  # rail-embedded
}


def rs19_lut() -> np.ndarray:
    """256-entry lookup table: RailSem19 label id -> our class id (unknown ids -> ignore)."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for rs_id, name in _RS19_TO_OURS.items():
        lut[rs_id] = CLASSES.index(name)
    return lut


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """(H, W) class ids -> (H, W, 3) BGR; ignore pixels are black."""
    out = np.zeros((*mask.shape, 3), np.uint8)
    valid = mask != IGNORE_INDEX
    out[valid] = COLORS_BGR[mask[valid]]
    return out
