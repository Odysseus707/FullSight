"""Time to collision per track.

Two estimates are kept side by side:
  distance TTC  = smoothed distance / closing speed (needs calibration and a class height)
  bbox TTC      = box height / (d box height / dt)   (needs neither, only the box growing)

The bbox TTC is computed from 1/height, which equals h / (dh/dt) but changes linearly in time during a steady
approach (height itself grows like 1/distance), so the straight-line slope fit stays unbiased.

Each signal is smoothed with a time-constant EMA (so it behaves the same at 30 fps or 6 fps) and its rate
of change is the least-squares slope of the smoothed values over the last slope_window_s seconds.
"""
import math
from collections import deque, namedtuple

INF = float("inf")

# closing_mps is None until the track has enough history; ttc values are INF when not approaching
Kinematics = namedtuple("Kinematics", "distance_m closing_mps ttc_s ttc_bbox_s")


def ls_slope(samples):
    """Least-squares slope of a sequence of (t, value) pairs, or None if it can't be computed."""
    n = len(samples)
    if n < 2:
        return None
    mean_t = sum(t for t, _ in samples) / n
    mean_v = sum(v for _, v in samples) / n
    num = sum((t - mean_t) * (v - mean_v) for t, v in samples)
    den = sum((t - mean_t) ** 2 for t, _ in samples)
    if den <= 0:
        return None
    return num / den


class SmoothedSeries(object):
    def __init__(self, tau_s, window_s):
        self.tau_s = tau_s
        self.window_s = window_s
        self.value = None
        self.last_t = None
        self.history = deque()

    def add(self, t, x):
        if self.value is None:
            self.value = x
        elif t <= self.last_t:
            return
        else:
            alpha = 1.0 - math.exp(-(t - self.last_t) / self.tau_s) if self.tau_s > 0 else 1.0
            self.value += alpha * (x - self.value)
        self.last_t = t
        self.history.append((t, self.value))
        while self.history and self.history[0][0] < t - self.window_s:
            self.history.popleft()

    def slope(self, min_span_s, min_samples=3):
        if len(self.history) < min_samples or self.history[-1][0] - self.history[0][0] < min_span_s:
            return None
        return ls_slope(self.history)

    def current(self, slope):
        """Smoothed value with the EMA lag removed: for a steady trend the EMA trails it by tau * slope."""
        if slope is None:
            return self.value
        return self.value + self.tau_s * slope


class TTCEstimator(object):
    def __init__(self, cfg):
        self.tau_s = float(cfg["smoothing_tau_s"])
        self.window_s = float(cfg["slope_window_s"])
        self.min_span_s = float(cfg["min_span_s"])
        self.min_closing = float(cfg["min_closing_speed_mps"])
        self._distance = {}
        self._inv_height = {}
        self._latest = {}

    def update(self, track_id, t, distance_m, bbox_height_px):
        """Feed one measurement. A distance of None (e.g. box cut off by the frame edge) skips this frame."""
        if distance_m is not None:
            if track_id not in self._distance:
                self._distance[track_id] = SmoothedSeries(self.tau_s, self.window_s)
                self._inv_height[track_id] = SmoothedSeries(self.tau_s, self.window_s)
            self._distance[track_id].add(t, distance_m)
            self._inv_height[track_id].add(t, 1000.0 / bbox_height_px)
            self._latest[track_id] = self._compute(track_id)
        return self._latest.get(track_id)

    def get(self, track_id):
        return self._latest.get(track_id)

    def prune(self, active_ids):
        active = set(active_ids)
        for store in (self._distance, self._inv_height, self._latest):
            for track_id in list(store):
                if track_id not in active:
                    del store[track_id]

    def _compute(self, track_id):
        dist = self._distance[track_id]
        inv_height = self._inv_height[track_id]

        slope = dist.slope(self.min_span_s)
        distance_m = max(0.0, dist.current(slope))
        closing = None
        ttc = INF
        if slope is not None:
            closing = -slope
            if closing > self.min_closing:
                ttc = distance_m / closing

        ttc_bbox = INF
        inv_slope = inv_height.slope(self.min_span_s)
        if inv_slope is not None and inv_slope < 0:  # 1/height shrinking = box growing
            ttc_bbox = max(0.0, inv_height.current(inv_slope)) / -inv_slope

        return Kinematics(distance_m, closing, ttc, ttc_bbox)
