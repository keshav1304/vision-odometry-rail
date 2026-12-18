"""1D Kalman filter for train speed, fed by the travel measured between consecutive frames.

State: speed and acceleration. Acceleration drifts slowly (a train cannot change it abruptly), so a
reading that disagrees with the recent motion is either down-weighted or ignored.

The filter also settles which sleeper is which. Sleepers repeat every ~0.6 m, so the strip
correlation has several peaks; only peaks near the predicted travel are considered.
"""

from dataclasses import dataclass

import numpy as np

from railvo.tracking.correlate import Shift


@dataclass(frozen=True)
class KalmanConfig:
    """Set on RAIL-BENCH scene 11 only; every other clip is a test of these values."""

    jerk_sd: float = 1.0  # m/s^3, how quickly acceleration may drift
    noise_floor_m: float = 0.007  # travel error of a perfect match (mostly camera tilt jitter)
    noise_per_score_m: float = 0.15  # extra error per unit of (1 - score)
    min_score: float = 0.5  # below this the strips do not show the same ground
    gate_sd: float = 4.0  # reject peaks farther than this from the prediction ...
    max_gate_m: float = 0.15  # ... or than this: wrong peaks are at least ~0.3 m from the right one
    start_speed_sd: float = 0.5
    start_accel_sd: float = 0.7
    max_coast: int = 10  # after this many rejected frames, start again from the best match


@dataclass(frozen=True)
class SpeedEstimate:
    speed_mps: float  # negative when the train moves backward (away from where the camera looks)
    speed_sd: float
    accel_mps2: float
    used_m: float | None  # travel reading used in the update; None = coasted on the prediction
    predicted_m: float | None  # travel expected before looking at the reading
    gate_m: float | None  # half-width of the accepted range around it


class SpeedKalman:
    def __init__(self, cfg: KalmanConfig | None = None):
        self.cfg = cfg or KalmanConfig()
        self.x: np.ndarray | None = None  # [speed, acceleration] at the latest frame
        self.P = np.zeros((2, 2))
        self._rejected = 0

    def _noise_sd(self, score: float) -> float:
        return self.cfg.noise_floor_m + self.cfg.noise_per_score_m * (1 - score)

    def _start(self, shift: Shift, dt_s: float) -> SpeedEstimate | None:
        if shift.score < self.cfg.min_score:
            return None
        self.x = np.array([shift.distance_m / dt_s, 0.0])
        self.P = np.diag([self.cfg.start_speed_sd**2, self.cfg.start_accel_sd**2])
        self._rejected = 0
        return self._estimate(shift.distance_m, None, None)

    def _estimate(self, used, predicted, gate) -> SpeedEstimate:
        sd = float(np.sqrt(self.P[0, 0]))
        return SpeedEstimate(float(self.x[0]), sd, float(self.x[1]), used, predicted, gate)

    def step(self, shift: Shift | None, dt_s: float) -> SpeedEstimate | None:
        """Advance by one frame. `shift` is the strip match, or None if there was no track."""
        if self.x is None:
            return self._start(shift, dt_s) if shift else None
        F = np.array([[1, dt_s], [0, 1]])
        g = np.array([dt_s**2 / 2, dt_s]) * self.cfg.jerk_sd
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.outer(g, g)

        # Travel over the last step, in terms of the speed and acceleration at its end.
        H = np.array([dt_s, -(dt_s**2) / 2])
        predicted = float(H @ self.x)
        spread = float(H @ self.P @ H)

        def gate_for(score: float) -> float:
            sd = np.sqrt(spread + self._noise_sd(score) ** 2)
            return min(self.cfg.gate_sd * float(sd), self.cfg.max_gate_m)

        gate = gate_for(self.cfg.min_score)  # the widest range any peak can have
        best = None
        for d, score in shift.peaks if shift else []:
            if score >= self.cfg.min_score and abs(d - predicted) <= gate_for(score):
                if best is None or score > best[1]:
                    best = (d, score)
        if best is None:
            self._rejected += 1
            if self._rejected > self.cfg.max_coast and shift:
                return self._start(shift, dt_s) or self._estimate(None, predicted, gate)
            return self._estimate(None, predicted, gate)

        self._rejected = 0
        d, score = best
        S = spread + self._noise_sd(score) ** 2
        gain = self.P @ H / S
        self.x = self.x + gain * (d - predicted)
        self.P = self.P - np.outer(gain, H @ self.P)
        return self._estimate(d, predicted, gate)
