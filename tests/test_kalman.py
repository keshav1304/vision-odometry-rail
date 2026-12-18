import numpy as np

from railvo.tracking.correlate import Shift
from railvo.tracking.kalman import KalmanConfig, SpeedKalman

DT, SLEEPER = 0.1, 0.6


def _shift(d: float, score: float = 0.99, *others: tuple[float, float]) -> Shift:
    peaks = sorted([(d, score), *others], key=lambda p: -p[1])
    return Shift(peaks[0][0], peaks[0][1], 0.0, peaks)


def _run(shifts):
    kf = SpeedKalman()
    return [kf.step(s, DT) for s in shifts]


def test_smooths_noise_and_follows_braking():
    rng = np.random.default_rng(0)
    v = np.concatenate([np.full(50, 8.0), 8 - 0.8 * DT * np.arange(80)])
    mean_v = np.concatenate([[v[0]], (v[1:] + v[:-1]) / 2])  # travel covers the step before
    raw = mean_v * DT + rng.normal(0, 0.008, len(v))
    kf = np.array([e.speed_mps for e in _run([_shift(d) for d in raw])])
    assert np.abs(kf - v).max() < 0.25
    assert np.std((kf - v)[10:]) < 0.85 * np.std((raw / DT - mean_v)[10:])


def test_prediction_overrules_a_wrong_sleeper_that_scores_higher():
    good = [_shift(0.8)] * 20
    tricky = _shift(0.8, 0.90, (0.8 + SLEEPER, 0.95), (0.8 - SLEEPER, 0.94))
    assert np.isclose(tricky.distance_m, 1.4)  # the raw answer is wrong
    e = _run([*good, tricky])[-1]
    assert np.isclose(e.used_m, 0.8) and np.isclose(e.speed_mps, 8, atol=0.05)


def test_coasts_through_bad_or_missing_frames_with_growing_uncertainty():
    out = _run([*[_shift(0.8)] * 20, None, _shift(0.3, 0.3), None])
    assert [e.used_m for e in out[-3:]] == [None] * 3
    assert np.isclose(out[-1].speed_mps, 8, atol=0.1)
    assert out[-1].speed_sd > out[-4].speed_sd


def test_recovers_from_a_wrong_start():
    n = KalmanConfig().max_coast + 2
    out = _run([_shift(1.4), *[_shift(0.8)] * n])
    assert np.isclose(out[-1].speed_mps, 8, atol=0.1)


def test_no_start_without_a_usable_match():
    assert _run([None, _shift(0.8, 0.2)]) == [None, None]


def test_blurred_match_cannot_jump_half_a_sleeper():
    blurred = _shift(0.79, 0.52, (0.8 + SLEEPER / 2, 0.60))  # nearest wrong peak scores higher
    e = _run([*[_shift(0.8)] * 20, blurred])[-1]
    assert np.isclose(e.used_m, 0.79)


def test_follows_a_reversing_train():
    kf = [e.speed_mps for e in _run([_shift(-0.35, 0.99, (0.25, 0.9))] * 30)]
    assert np.allclose(kf[-10:], -3.5, atol=0.05)
