"""Per-frame CSV log of the warning state, for plot_log.py and debugging."""
import csv
import math
import os

FIELDS = (
    "t_s", "frame", "processed", "fps", "level", "raw_level", "brake_cmd", "n_tracks",
    "threat_id", "threat_cls", "threat_dist_m", "threat_closing_mps", "threat_ttc_s", "threat_ttc_bbox_s",
)
FLUSH_EVERY = 30


def fmt_num(value):
    """Empty for missing, "inf" for infinite, otherwise 3 decimals."""
    if value is None:
        return ""
    if math.isinf(value):
        return "inf"
    return "%.3f" % value


class CsvLogger(object):
    def __init__(self, path):
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._file = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self._rows = 0

    def log(self, t, frame_idx, processed, fps, decision, n_tracks):
        track, kin = decision.track, decision.kin
        self._writer.writerow({
            "t_s": "%.3f" % t,
            "frame": frame_idx,
            "processed": int(processed),
            "fps": "%.1f" % fps,
            "level": decision.level,
            "raw_level": decision.raw_level,
            "brake_cmd": int(decision.brake_cmd),
            "n_tracks": n_tracks,
            "threat_id": track.track_id if track is not None else "",
            "threat_cls": track.cls if track is not None else "",
            "threat_dist_m": fmt_num(kin.distance_m if kin else None),
            "threat_closing_mps": fmt_num(kin.closing_mps if kin else None),
            "threat_ttc_s": fmt_num(kin.ttc_s if kin else None),
            "threat_ttc_bbox_s": fmt_num(kin.ttc_bbox_s if kin else None),
        })
        self._rows += 1
        if self._rows % FLUSH_EVERY == 0:
            self._file.flush()

    def log_camera_lost(self, t, frame_idx):
        """A row for time spent without a camera; plot_log shows it as a grey gap in the level strip."""
        row = dict((field, "") for field in FIELDS)
        row.update({"t_s": "%.3f" % t, "frame": frame_idx, "processed": 0, "level": "CAMERA_LOST",
                    "raw_level": "CAMERA_LOST", "brake_cmd": 0, "n_tracks": 0})
        self._writer.writerow(row)
        self._rows += 1
        if self._rows % FLUSH_EVERY == 0:
            self._file.flush()

    def close(self):
        self._file.close()
