"""Live view: warning banner, labeled boxes, driver alert light, FPS and sensor-mode label."""
import math

import cv2
import numpy as np

LEVEL_COLORS = {"GREEN": (60, 170, 60), "ORANGE": (0, 140, 255), "RED": (0, 0, 220)}  # BGR
LEVEL_WORDS = {"GREEN": "CLEAR", "ORANGE": "CAUTION", "RED": "BRAKE"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (30, 30, 30)
YELLOW = (0, 230, 255)
LOST_GREY = (110, 110, 110)


def fmt_ttc(ttc):
    if ttc is None or math.isinf(ttc):
        return "--"
    return "%.1fs" % ttc


def fmt_dist(kin):
    if kin is None or kin.distance_m is None:
        return "--"
    return "%.1fm" % kin.distance_m


def draw_text(img, text, org, scale, color, thickness=1, bg=None, pad=4):
    """Draw text with its bottom-left corner at org, optionally on a filled box. Returns the text width."""
    (w, h), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - pad, y - h - pad), (x + w + pad, y + baseline + pad), bg, cv2.FILLED)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return w


class Display(object):
    def __init__(self, cfg, show_window=True):
        self.window_name = cfg["window_name"]
        self.mode_label = cfg["mode_label"]
        self.fullscreen = bool(cfg["fullscreen"])
        self.show_window = show_window
        if show_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self._apply_fullscreen()

    def _apply_fullscreen(self):
        mode = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, mode)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._apply_fullscreen()

    def render(self, frame, items, decision, fps, det_ms, notice=None):
        """Return an annotated copy of frame.

        items: list of (track, kinematics or None, level) for the boxes to draw.
        """
        img = frame.copy()
        h, w = img.shape[:2]
        # sizes are designed for 1280x720 and scaled from there, with a floor so 640x480 stays readable
        s = max(0.6, min(h / 720.0, w / 1280.0))
        banner = self._banner_layout(w, s, decision)

        for track, kin, level in items:
            self._draw_track(img, track, kin, level, s, banner["height"])
        self._draw_banner(img, decision, s, banner)

        footer_y = h - int(14 * s)
        draw_text(img, self.mode_label, (int(12 * s), footer_y), 0.7 * s, YELLOW, max(1, int(2 * s)), bg=DARK)
        fps_text = "%.1f FPS  det %.0f ms" % (fps, det_ms)
        fps_w = cv2.getTextSize(fps_text, FONT, 0.7 * s, max(1, int(2 * s)))[0][0]
        draw_text(img, fps_text, (w - fps_w - int(12 * s), footer_y), 0.7 * s, WHITE, max(1, int(2 * s)), bg=DARK)

        if notice:
            scale, thick = 0.8 * s, max(1, int(2 * s))
            text_w = cv2.getTextSize(notice, FONT, scale, thick)[0][0]
            draw_text(img, notice, ((w - text_w) // 2, banner["height"] + int(45 * s)), scale, YELLOW, thick,
                      bg=DARK, pad=8)
        return img

    def _draw_track(self, img, track, kin, level, s, banner_h):
        x1, y1, x2, y2 = track.bbox
        color = LEVEL_COLORS[level]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, int(3 * s)))

        line1 = "#%d %s %s" % (track.track_id, track.cls, fmt_dist(kin))
        line2 = "TTC %s  box %s" % (fmt_ttc(kin.ttc_s if kin else None), fmt_ttc(kin.ttc_bbox_s if kin else None))
        scale, thick = 0.6 * s, max(1, int(round(1.5 * s)))
        line_h = int(26 * s)
        # labels go above the box, or inside it when there's no room under the banner
        y = y1 - int(8 * s) - line_h
        if y - line_h < banner_h:
            y = max(y1, banner_h) + line_h + int(4 * s)
        draw_text(img, line1, (x1 + int(4 * s), y), scale, color, thick, bg=DARK)
        draw_text(img, line2, (x1 + int(4 * s), y + line_h), scale, color, thick, bg=DARK)

    def _banner_layout(self, w, s, decision):
        """Banner text and size; the detail text moves to a second row when it doesn't fit beside the level."""
        title = "%s  %s" % (decision.level, LEVEL_WORDS[decision.level])
        detail = None
        if decision.track is not None:
            detail = "TTC %s   #%d %s %s" % (fmt_ttc(decision.ttc_s), decision.track.track_id,
                                           decision.track.cls, fmt_dist(decision.kin))
        title_w = cv2.getTextSize(title, FONT, 1.6 * s, max(2, int(4 * s)))[0][0]
        detail_w = cv2.getTextSize(detail, FONT, 0.8 * s, max(1, int(2 * s)))[0][0] if detail else 0
        alert_w = int(220 * s)  # driver alert light and its label
        two_rows = detail is not None and int(20 * s) + title_w + int(30 * s) + detail_w > w - alert_w
        return {"title": title, "title_w": title_w, "detail": detail, "two_rows": two_rows,
                "height": int(96 * s) + (int(40 * s) if two_rows else 0)}

    def _draw_banner(self, img, decision, s, banner):
        w = img.shape[1]
        level = decision.level
        row_h = int(96 * s)
        cv2.rectangle(img, (0, 0), (w, banner["height"]), LEVEL_COLORS[level], cv2.FILLED)
        fg = BLACK if level == "ORANGE" else WHITE

        x = int(20 * s)
        draw_text(img, banner["title"], (x, int(row_h * 0.68)), 1.6 * s, fg, max(2, int(4 * s)))
        if banner["detail"]:
            if banner["two_rows"]:
                org = (x, row_h + int(22 * s))
            else:
                org = (x + banner["title_w"] + int(30 * s), int(row_h * 0.64))
            draw_text(img, banner["detail"], org, 0.8 * s, fg, max(1, int(2 * s)))

        # "driver alert light": lit while RED
        radius = int(28 * s)
        center = (w - int(20 * s) - radius, row_h // 2)
        cv2.circle(img, center, radius, (0, 0, 255) if level == "RED" else (70, 70, 70), cv2.FILLED)
        cv2.circle(img, center, radius, WHITE, max(1, int(2 * s)))
        label = "DRIVER ALERT"
        label_w = cv2.getTextSize(label, FONT, 0.5 * s, 1)[0][0]
        draw_text(img, label, (center[0] - radius - label_w - int(10 * s), center[1] + int(6 * s)), 0.5 * s, fg, 1)

    def render_camera_lost(self, width, height):
        """Grey screen shown while the webcam reconnects: no warnings can be given without a camera."""
        img = np.full((height, width, 3), 40, np.uint8)
        s = max(0.6, min(height / 720.0, width / 1280.0))
        cv2.rectangle(img, (0, 0), (width, int(96 * s)), LOST_GREY, cv2.FILLED)
        draw_text(img, "CAMERA LOST", (int(20 * s), int(96 * s * 0.68)), 1.6 * s, WHITE, max(2, int(4 * s)))
        msg = "Reconnecting... check the webcam cable and power"
        msg_w = cv2.getTextSize(msg, FONT, 0.8 * s, max(1, int(2 * s)))[0][0]
        draw_text(img, msg, ((width - msg_w) // 2, height // 2), 0.8 * s, YELLOW, max(1, int(2 * s)))
        draw_text(img, self.mode_label, (int(12 * s), height - int(14 * s)), 0.7 * s, YELLOW, max(1, int(2 * s)),
                  bg=DARK)
        return img

    def show(self, img):
        """Show img and return the key pressed (or 255 for none)."""
        cv2.imshow(self.window_name, img)
        return cv2.waitKey(1) & 0xFF

    def close(self):
        if self.show_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
