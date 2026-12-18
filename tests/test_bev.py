import cv2
import numpy as np
import pytest

from railvo.bev.rail_pose import (
    RAIL_SPACING_M,
    RailPose,
    candidate_poses,
    fit_rail_pose,
    sequence_poses,
)
from railvo.bev.strip import StripSpec, project_all, track_points, warp_strip
from railvo.tracking.correlate import match_strips, texture

K = np.array([[1800.0, 0, 510], [0, 1800.0, 305], [0, 0, 1]])
DIST = np.array([-0.076, -0.188, 0, 0, 1.78])
W, H = 1028, 626
TRUE = RailPose(3.5, np.radians(6.4), 0.33, -0.01, 0.0)
CURVE = RailPose(3.5, np.radians(6.8), 0.43, 0.02, 0.0054)


def _rails(pose: RailPose, side: float):
    s = np.linspace(9, 60, 3000)
    cam = pose.camera(K, DIST, W, H)
    return project_all(cam, track_points(pose, s, np.full_like(s, side * RAIL_SPACING_M), 0.0))


def _rows(uv: np.ndarray) -> np.ndarray:
    rows = np.arange(160, H, dtype=float)
    order = np.argsort(uv[:, 1])
    return np.column_stack([np.interp(rows, uv[order, 1], uv[order, 0]), rows])


@pytest.mark.parametrize("true", [TRUE, CURVE])
def test_fit_recovers_pose(true):
    p = fit_rail_pose(_rows(_rails(true, 0.5)), _rows(_rails(true, -0.5)), K, DIST)
    assert np.isclose(p.height_m, true.height_m, atol=0.005)
    assert np.isclose(p.pitch_rad, true.pitch_rad, atol=np.radians(0.02))
    assert np.isclose(p.offset_m, true.offset_m, atol=0.01)
    assert np.isclose(p.curvature, true.curvature, atol=1e-4)


def test_candidate_poses_from_mask_ignores_a_third_rail():
    mask = np.zeros((H, W), np.uint8)
    for side in (0.5, -0.5, -0.95):  # the last is like a conductor rail beside the track
        cv2.polylines(mask, [_rails(TRUE, side).round().astype(int)], False, 1, 5)
    best = candidate_poses(mask > 0, K, DIST, (H, W))[0][0]
    assert np.isclose(best.height_m, 3.5, atol=0.04)
    assert np.isclose(best.pitch_rad, TRUE.pitch_rad, atol=np.radians(0.15))


def _mask(*poses: RailPose) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for p in poses:
        for side in (0.5, -0.5):
            cv2.polylines(m, [_rails(p, side).round().astype(int)], False, 1, 5)
    return m > 0


def test_sequence_does_not_jump_to_another_track():
    other = RailPose(3.5, TRUE.pitch_rad, 0.33, 0.06, 0.0)  # the other route of a switch
    poses = sequence_poses([_mask(TRUE), _mask(other), _mask(TRUE)], K, DIST, (H, W))
    assert poses[0] and poses[2] and poses[1] is None


def test_empty_mask_gives_no_candidates():
    assert candidate_poses(np.zeros((H, W), bool), K, DIST, (H, W)) == []


def test_track_points_spacing_is_arc_length():
    p = track_points(CURVE, np.arange(5, 30, 0.5), np.zeros(50), 0.0)
    assert np.allclose(np.linalg.norm(np.diff(p, axis=0), axis=1), 0.5, atol=1e-3)


def test_warp_puts_a_point_at_its_true_place():
    spec, drop = StripSpec(), 0.18
    cam = TRUE.camera(K, DIST, W, H)
    uv = project_all(cam, track_points(TRUE, np.array([15.0]), np.array([0.4]), drop))[0]
    img = np.zeros((H, W), np.uint8)
    cv2.circle(img, tuple(int(v) for v in uv.round()), 3, 255, -1)
    r, c = np.nonzero(warp_strip(img, cam, TRUE, spec, drop) > 128)
    assert np.isclose(spec.s[r].mean(), 15.0, atol=0.08)
    assert np.isclose(spec.lateral[c].mean(), 0.4, atol=0.02)


@pytest.mark.parametrize("travel_px", [0, 37, 114, 237])
def test_match_resolves_travel_beyond_one_sleeper(travel_px):
    spec = StripSpec()
    n, m = len(spec.s), len(spec.lateral)
    rng = np.random.default_rng(0)
    ballast = cv2.GaussianBlur(rng.normal(size=(n + 300, m)).astype(np.float32), (0, 0), 3) * 300
    sleepers = 40.0 * ((np.arange(n + 300) % 60) < 24)[:, None]
    world = (100 + ballast + sleepers).astype(np.float32)
    # Row 0 is the farthest; moving forward slides the world down the strip.
    before, after = world[300 : 300 + n], world[300 - travel_px : 300 - travel_px + n]
    shift = match_strips(texture(before), texture(after), spec)
    assert np.isclose(shift.distance_m, travel_px * spec.m_per_px, atol=0.005)
    assert shift.margin > 0
    assert (shift.distance_m, shift.score) == shift.peaks[0]


@pytest.mark.parametrize("travel_px", [-237, -114, -37, 0, 37, 237])
def test_match_both_ways_gives_the_direction(travel_px):
    spec = StripSpec()
    n, m = len(spec.s), len(spec.lateral)
    rng = np.random.default_rng(1)
    ballast = cv2.GaussianBlur(rng.normal(size=(n + 600, m)).astype(np.float32), (0, 0), 3) * 300
    sleepers = 40.0 * ((np.arange(n + 600) % 60) < 24)[:, None]
    world = (100 + ballast + sleepers).astype(np.float32)
    before, after = world[300 : 300 + n], world[300 - travel_px : 300 - travel_px + n]
    shift = match_strips(texture(before), texture(after), spec, both_ways=True)
    assert np.isclose(shift.distance_m, travel_px * spec.m_per_px, atol=0.005)
    assert np.isclose(shift.curve_start_m, -3.0)
    assert len(shift.curve) == 2 * round(3.0 / spec.m_per_px) + 1


def test_tied_neighboring_shifts_still_give_a_listed_peak(monkeypatch):
    curve = np.full((301, 1), 0.1, np.float32)
    curve[150:152] = 0.9  # flat top
    monkeypatch.setattr("railvo.tracking.correlate.cv2.matchTemplate", lambda *a: curve)
    strip = np.zeros((len(StripSpec().s), len(StripSpec().lateral)), np.float32)
    shift = match_strips(strip, strip, StripSpec())
    assert (shift.distance_m, shift.score) == shift.peaks[0]
    assert np.isclose(shift.distance_m, 1.495, atol=0.011)
