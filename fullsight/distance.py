"""Pinhole distance from bounding-box height, plus a one-shot focal-length calibration.

distance = f_px * real_height_m / bbox_height_px
"""
import statistics


class DistanceEstimator(object):
    def __init__(self, cfg):
        self.focal_px = float(cfg["focal_px"])
        self.ref_frame_height = float(cfg["focal_ref_frame_height"])
        self.edge_margin = int(cfg["edge_margin_px"])
        self.class_heights = dict(cfg["class_heights_m"])

    def set_focal(self, focal_px, frame_height):
        self.focal_px = float(focal_px)
        self.ref_frame_height = float(frame_height)

    def focal_for(self, frame_height):
        # focal length in pixels scales with resolution, so a value calibrated at 720p still works at 480p
        # (as long as the camera keeps the same field of view at both resolutions)
        return self.focal_px * frame_height / self.ref_frame_height

    def is_clipped(self, bbox, frame_height):
        """True when the box touches the top or bottom edge, so its height is not the object's full height."""
        return bbox[1] <= self.edge_margin or bbox[3] >= frame_height - 1 - self.edge_margin

    def estimate(self, cls, bbox, frame_height):
        """Distance in metres, or None if the class height is unknown or the box is cut off by the frame edge."""
        real_height = self.class_heights.get(cls)
        box_height = bbox[3] - bbox[1]
        if real_height is None or box_height <= 0 or self.is_clipped(bbox, frame_height):
            return None
        return self.focal_for(frame_height) * real_height / box_height


class Calibrator(object):
    """Finds focal_px from a person standing at a known distance: f = distance * box_height / person_height."""

    def __init__(self, distance_m, estimator, frames_needed):
        self.distance_m = float(distance_m)
        self.estimator = estimator
        self.frames_needed = int(frames_needed)
        self.samples = []
        self.collecting = False
        self.last_clipped = False
        self.focal_px = None

    @property
    def waiting(self):
        return not self.collecting and self.focal_px is None

    def start(self):
        self.samples = []
        self.collecting = True
        self.focal_px = None

    def feed(self, detections, frame_height):
        """Call once per processed frame. Returns focal_px when calibration completes, else None."""
        if not self.collecting:
            return None
        people = [d for d in detections if d.cls == "person"]
        if not people:
            return None
        bbox = max(people, key=lambda d: d.bbox[3] - d.bbox[1]).bbox  # nearest person = tallest box
        self.last_clipped = self.estimator.is_clipped(bbox, frame_height)
        if self.last_clipped:
            return None

        self.samples.append(bbox[3] - bbox[1])
        if len(self.samples) < self.frames_needed:
            return None
        self.collecting = False
        self.focal_px = self.distance_m * statistics.median(self.samples) / self.estimator.class_heights["person"]
        return self.focal_px

    def status(self):
        """One-line message for the screen."""
        if self.focal_px is not None:
            return "Saved focal_px %.1f. Your distance should now read about %.1f m" % (self.focal_px, self.distance_m)
        if self.collecting:
            msg = "Calibrating, hold still (%d/%d)" % (len(self.samples), self.frames_needed)
            if self.last_clipped:
                msg += " - head and feet must be in view"
            return msg
        return "CALIBRATION: press C, then stand %.1f m away with your whole body in view" % self.distance_m
