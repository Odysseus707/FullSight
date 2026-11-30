"""IoU tracker: matches each frame's detections to existing tracks so objects keep a stable ID."""


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter) / (area_a + area_b - inter)


class Track(object):
    def __init__(self, track_id, det, t):
        self.track_id = track_id
        self.cls = det.cls
        self.conf = det.conf
        self.bbox = det.bbox
        self.hits = 1
        self.last_seen = t
        self.updated = True  # matched a detection on the latest processed frame

    @property
    def height(self):
        return self.bbox[3] - self.bbox[1]

    def update(self, det, t):
        self.conf = det.conf
        self.bbox = det.bbox
        self.hits += 1
        self.last_seen = t
        self.updated = True


class IoUTracker(object):
    def __init__(self, cfg):
        self.iou_threshold = float(cfg["iou_threshold"])
        self.timeout_s = float(cfg["timeout_s"])
        self.min_hits = int(cfg["min_hits"])
        self.tracks = []
        self._next_id = 1

    def update(self, detections, t):
        """Match detections to tracks (greedy, highest IoU first, same class only). Returns all live tracks."""
        for track in self.tracks:
            track.updated = False

        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                if det.cls != track.cls:
                    continue
                overlap = iou(track.bbox, det.bbox)
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, ti, di))
        pairs.sort(reverse=True)

        used_tracks, used_dets = set(), set()
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            self.tracks[ti].update(detections[di], t)
            used_tracks.add(ti)
            used_dets.add(di)

        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(Track(self._next_id, det, t))
                self._next_id += 1

        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= self.timeout_s]
        return self.tracks

    def confirmed(self):
        """Tracks seen often enough to be trusted for warnings."""
        return [tr for tr in self.tracks if tr.hits >= self.min_hits]
