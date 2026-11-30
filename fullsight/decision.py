"""Warning level: pick the most threatening track and apply hysteresis.

GREEN  nothing approaching, or TTC > orange_ttc_s
ORANGE red_ttc_s < TTC <= orange_ttc_s
RED    TTC <= red_ttc_s (also issues the logged brake command)
"""
from collections import namedtuple

GREEN, ORANGE, RED = "GREEN", "ORANGE", "RED"
RANK = {GREEN: 0, ORANGE: 1, RED: 2}
INF = float("inf")
TTC_SOURCES = ("distance", "bbox", "min")

# track/kin are the most threatening track (lowest TTC, or nearest if nothing is approaching), or None
Decision = namedtuple("Decision", "level raw_level track kin ttc_s brake_cmd entered_red")


class DecisionMaker(object):
    def __init__(self, cfg):
        self.orange_ttc_s = float(cfg["orange_ttc_s"])
        self.red_ttc_s = float(cfg["red_ttc_s"])
        self.confirm_frames = int(cfg["confirm_frames"])
        self.red_clear_frames = int(cfg["red_clear_frames"])
        self.ttc_source = cfg["ttc_source"]
        if self.ttc_source not in TTC_SOURCES:
            raise ValueError("decision.ttc_source must be one of %s" % ", ".join(TTC_SOURCES))
        self.level = GREEN
        self._up_count = 0
        self._down_count = 0

    def track_ttc(self, kin):
        if kin is None:
            return INF
        if self.ttc_source == "distance":
            return kin.ttc_s
        if self.ttc_source == "bbox":
            return kin.ttc_bbox_s
        return min(kin.ttc_s, kin.ttc_bbox_s)

    def level_for(self, ttc):
        if ttc <= self.red_ttc_s:
            return RED
        if ttc <= self.orange_ttc_s:
            return ORANGE
        return GREEN

    def update(self, candidates):
        """candidates: list of (track, kinematics or None). Call once per processed frame."""
        best = None
        for track, kin in candidates:
            ttc = self.track_ttc(kin)
            dist = kin.distance_m if kin is not None else INF
            key = (ttc, dist)
            if best is None or key < best[0]:
                best = (key, track, kin)
        track, kin = (best[1], best[2]) if best else (None, None)
        ttc = best[0][0] if best else INF

        raw = self.level_for(ttc)
        previous = self.level
        # a higher level must hold for confirm_frames; a lower one for confirm_frames, or red_clear_frames to leave RED
        if RANK[raw] > RANK[self.level]:
            self._up_count += 1
            self._down_count = 0
            if self._up_count >= self.confirm_frames:
                self.level = raw
                self._up_count = 0
        elif RANK[raw] < RANK[self.level]:
            self._down_count += 1
            self._up_count = 0
            needed = self.red_clear_frames if self.level == RED else self.confirm_frames
            if self._down_count >= needed:
                self.level = raw
                self._down_count = 0
        else:
            self._up_count = 0
            self._down_count = 0

        entered_red = self.level == RED and previous != RED
        return Decision(self.level, raw, track, kin, ttc, self.level == RED, entered_red)
