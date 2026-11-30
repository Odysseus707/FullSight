"""Video sources with one interface: read() -> (ok, frame, t), t in seconds since the source started.

Webcams are read on a background thread that keeps only the newest frame. Otherwise, when detection is slower
than the camera (as on the Jetson Nano's CPU), OpenCV hands out frames from a queue that can be a second old.
If the webcam drops off USB (e.g. a power dip), the thread keeps reopening it until it comes back. On Linux it
may come back under a different number (/dev/video0 -> /dev/video1), so every /dev/videoN is tried, the
configured one first.

read() returns ok=False either when the source has ended for good (ended is True: end of a video file) or,
for a webcam, when no new frame arrived in time (check connected to tell a lost camera from a slow one).
"""
import os
import sys
import threading
import time

import cv2

READ_TIMEOUT_S = 0.5


class LatestFrameCamera(object):
    def __init__(self, index, width, height, fps, reconnect_interval_s):
        self.index = index
        self.width = int(width)
        self.height = int(height)
        self.request_fps = float(fps)
        self.reconnect_interval_s = float(reconnect_interval_s)
        self.fps = None  # live source: recordings measure their own rate
        self.ended = False  # a webcam never ends; it is reopened instead
        self.connected = False
        self.reconnects = 0
        self.start = time.monotonic()
        self._cond = threading.Condition()
        self._frame = None
        self._frame_t = None
        self._seq = 0
        self._last_read_seq = 0
        self._running = False
        self._thread = None

        self._cap = self._open()
        if self._cap is None:
            return
        self.connected = True
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, name="camera")
        self._thread.daemon = True
        self._thread.start()

    def is_opened(self):
        return self.connected

    def elapsed(self):
        return time.monotonic() - self.start

    def _candidates(self):
        """Camera indices to try: the configured one, then (on Linux) every other /dev/videoN."""
        if not sys.platform.startswith("linux"):
            return [self.index]
        try:
            names = os.listdir("/dev")
        except OSError:
            names = []
        found = sorted(int(name[5:]) for name in names if name.startswith("video") and name[5:].isdigit())
        return [self.index] + [index for index in found if index != self.index]

    def _open(self):
        api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        for index in self._candidates():
            cap = cv2.VideoCapture(index, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.request_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # some webcams also create a metadata node that opens but never gives frames, so test-read one
            try:
                ok = cap.read()[0]
            except cv2.error:
                ok = False
            if not ok:
                cap.release()
                continue
            if index != self.index:
                print("\n[CAMERA] camera %d not found, using camera %d (/dev/video%d)" % (self.index, index, index))
                self.index = index
            return cap
        return None

    def _grab_loop(self):
        while self._running:
            if self._cap is None:
                time.sleep(self.reconnect_interval_s)
                if not self._running:
                    break
                self._cap = self._open()
                if self._cap is not None:
                    with self._cond:
                        self.connected = True
                        self.reconnects += 1
                continue

            try:
                ok, frame = self._cap.read()
            except cv2.error:
                ok, frame = False, None
            now = time.monotonic()
            if not ok:
                # release the device so it can come back under the same /dev/video number
                self._cap.release()
                self._cap = None
                with self._cond:
                    self.connected = False
                    self._cond.notify_all()
                continue

            with self._cond:
                self._frame = frame
                self._frame_t = now - self.start
                self._seq += 1
                self._cond.notify_all()

    def read(self):
        """Wait for a frame newer than the last one returned. Returns (ok, frame, t)."""
        deadline = time.monotonic() + READ_TIMEOUT_S
        with self._cond:
            # also wait while disconnected, so callers poll about twice a second instead of spinning
            while self._seq == self._last_read_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            if self._seq == self._last_read_seq:
                return False, None, None
            self._last_read_seq = self._seq
            return True, self._frame, self._frame_t

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(2.0)
        if self._cap is not None:
            self._cap.release()


class FileSource(object):
    """A video file on its own timeline (frame index / file fps), so a replay gives the same TTC as live."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.ended = False
        self.connected = True
        self._index = 0

    def is_opened(self):
        return self.cap.isOpened()

    def elapsed(self):
        return self._index / self.fps

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            self.ended = True
            return False, None, None
        t = self._index / self.fps
        self._index += 1
        return True, frame, t

    def release(self):
        self.cap.release()
