"""Object detector: MobileNet-SSD (Caffe) through OpenCV's dnn module."""
import os
from collections import namedtuple

import cv2

# class order the MobileNet-SSD (PASCAL VOC) model was trained with
VOC_CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
)

# bbox is (x1, y1, x2, y2) in frame pixels
Detection = namedtuple("Detection", "cls conf bbox")


class Detector(object):
    def __init__(self, cfg, base_dir):
        prototxt = os.path.join(base_dir, cfg["prototxt"])
        caffemodel = os.path.join(base_dir, cfg["caffemodel"])
        for path in (prototxt, caffemodel):
            if not os.path.isfile(path):
                raise IOError("Model file not found: %s" % path)

        self.net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        self.input_size = int(cfg["input_size"])
        self.scale = float(cfg["scale"])
        self.mean = float(cfg["mean"])
        self.swap_rb = bool(cfg["swap_rb"])
        self.conf_threshold = float(cfg["conf_threshold"])
        self.classes = set(cfg["classes"])
        unknown = self.classes - set(VOC_CLASSES)
        if unknown:
            raise ValueError("Classes not in the MobileNet-SSD model: %s" % ", ".join(sorted(unknown)))

    def detect(self, frame):
        """Return a list of Detection(cls, conf, bbox) for the configured classes."""
        h, w = frame.shape[:2]
        size = (self.input_size, self.input_size)
        blob = cv2.dnn.blobFromImage(frame, self.scale, size, (self.mean, self.mean, self.mean),
                                     swapRB=self.swap_rb, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()

        detections = []
        # out has shape (1, 1, N, 7); each row is [image_id, class_id, conf, x1, y1, x2, y2] with coords in 0..1
        for i in range(out.shape[2]):
            conf = float(out[0, 0, i, 2])
            if conf < self.conf_threshold:
                continue
            class_id = int(out[0, 0, i, 1])
            if class_id < 0 or class_id >= len(VOC_CLASSES):
                continue
            cls = VOC_CLASSES[class_id]
            if cls not in self.classes:
                continue

            x1 = int(_clamp01(out[0, 0, i, 3]) * w)
            y1 = int(_clamp01(out[0, 0, i, 4]) * h)
            x2 = int(_clamp01(out[0, 0, i, 5]) * w)
            y2 = int(_clamp01(out[0, 0, i, 6]) * h)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection(cls, conf, (x1, y1, x2, y2)))
        return detections


def _clamp01(v):
    return min(1.0, max(0.0, float(v)))
