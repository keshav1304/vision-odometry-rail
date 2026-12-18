import numpy as np
import pandas as pd

from railvo.benchmark import clip_metrics, verdict


def _table(kf: np.ndarray, true: np.ndarray) -> pd.DataFrame:
    n = len(true)
    return pd.DataFrame(
        {
            "dt_s": np.full(n, 0.1),
            "kf_mps": kf,
            "raw_mps": kf,
            "true_mps": true,
            "true_step_mps": true,
            "coasted": np.zeros(n, bool),
        }
    )


def test_metrics_of_a_constant_offset():
    true = np.full(50, 10.0)
    m = clip_metrics(_table(true + 0.1, true))
    assert np.isclose(m["rmse_kmh"], 0.36)
    assert np.isclose(m["bias_kmh"], 0.36)
    assert np.isclose(m["distance_m"], 50.5)
    assert verdict(m) == "good"


def test_missing_frames_are_not_hidden():
    true = np.full(50, 10.0)
    kf = true.copy()
    kf[:10] = np.nan
    m = clip_metrics(_table(kf, true))
    assert np.isclose(m["coverage"], 0.8)
    assert np.isclose(m["within_1kmh"], 0.8)
    assert verdict(m) == "weak"
    assert verdict(clip_metrics(_table(np.full(50, np.nan), true))) == "failed"


def test_wrong_speed_fails():
    true = np.full(50, 20.0)
    assert verdict(clip_metrics(_table(true - 6, true))) == "failed"
