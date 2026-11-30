"""Video recording at the frame rate actually achieved, so a recording replays at real speed.

Uses MJPG in .avi, which OpenCV can write on macOS and on the Jetson without extra codecs.
"""
import os

import cv2

DEFAULT_FPS = 15.0


class VideoRecorder(object):
    def __init__(self, path, fps=None, warmup_frames=30):
        """With fps=None the rate is measured from the timestamps of the first warmup_frames frames."""
        self.path = path
        self.fps = fps
        self.warmup_frames = warmup_frames
        self._buffer = []
        self._writer = None

    def write(self, frame, t):
        if self._writer is not None:
            self._writer.write(frame)
            return
        self._buffer.append((frame, t))
        if self.fps is not None or len(self._buffer) >= self.warmup_frames:
            self._open()

    def _open(self):
        if self.fps is None:
            span = self._buffer[-1][1] - self._buffer[0][1]
            self.fps = (len(self._buffer) - 1) / span if span > 0 else DEFAULT_FPS
        h, w = self._buffer[0][0].shape[:2]
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (w, h))
        if not self._writer.isOpened():
            raise IOError("Couldn't open video writer for %s" % self.path)
        for frame, _ in self._buffer:
            self._writer.write(frame)
        self._buffer = []

    def close(self):
        if self._writer is None and self._buffer:
            self._open()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
