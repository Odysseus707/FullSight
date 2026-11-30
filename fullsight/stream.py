"""Live MJPEG stream of the annotated view, so the Nano can be watched from a laptop browser.

Open http://<nano address>:<port>/ in any browser. Uses only the standard library (Python 3.6 compatible).
"""
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

PAGE = (b"<!doctype html><html><head><title>FullSight</title><style>"
        b"html,body{margin:0;height:100%;background:#111}"
        b"img{display:block;width:100%;height:100%;object-fit:contain}"
        b"</style></head><body><img src='/stream.mjpg'></body></html>")
WAIT_TIMEOUT_S = 2.0


class _ThreadingServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MjpegStreamer(object):
    def __init__(self, port, jpeg_quality):
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._clients = 0
        self._closed = False
        self._server = _ThreadingServer(("0.0.0.0", self.port), self._handler_class())
        self._thread = threading.Thread(target=self._server.serve_forever, name="stream")
        self._thread.daemon = True
        self._thread.start()

    def urls(self):
        addresses = []
        if sys.platform.startswith("linux"):
            try:
                addresses = subprocess.check_output(["hostname", "-I"]).decode().split()
            except (OSError, subprocess.CalledProcessError):
                pass
        addresses = [a for a in addresses if ":" not in a] or ["localhost"]  # skip IPv6
        return ["http://%s:%d/" % (address, self.port) for address in addresses]

    def publish(self, img):
        """Send a frame to connected viewers. Skips the JPEG encoding when nobody is watching."""
        with self._cond:
            if self._clients == 0:
                return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()

    def _next_frame(self, last_seq):
        """Block until a frame newer than last_seq. Returns (seq, jpeg), or (last_seq, None) on timeout/close."""
        with self._cond:
            if self._seq == last_seq and not self._closed:
                self._cond.wait(WAIT_TIMEOUT_S)
            if self._closed or self._seq == last_seq:
                return last_seq, None
            return self._seq, self._jpeg

    def _handler_class(self):
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(PAGE)))
                    self.end_headers()
                    self.wfile.write(PAGE)
                elif self.path.startswith("/stream.mjpg"):
                    self._stream()
                else:
                    self.send_error(404)

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with streamer._cond:
                    streamer._clients += 1
                last_seq = 0
                try:
                    while not streamer._closed:
                        last_seq, jpeg = streamer._next_frame(last_seq)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # viewer closed the tab
                finally:
                    with streamer._cond:
                        streamer._clients -= 1

            def log_message(self, fmt, *args):
                pass  # keep the terminal status line clean

        return Handler
