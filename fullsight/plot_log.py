"""Plot a FullSight run log (distance, TTC and warning level over time) to a PNG for slides.

  python plot_log.py                       newest log in logs/
  python plot_log.py logs/run_XXXX.csv     a specific log
  python plot_log.py --show                also open the plot in a window

Drawn with OpenCV so it needs no extra dependencies.
"""
import argparse
import csv
import glob
import math
import os

import cv2
import numpy as np

from display import LEVEL_COLORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WIDTH, HEIGHT = 1600, 1000
MARGIN_L, MARGIN_R = 100, 40
TTC_MAX_S = 10.0
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (255, 255, 255)
AXIS = (60, 60, 60)
GRID = (225, 225, 225)
BLUE = (200, 110, 30)
PURPLE = (160, 60, 160)


def parse_num(text):
    if text is None or text == "":
        return None
    try:
        return float(text)  # also parses "inf"
    except ValueError:
        return None


def read_log(path):
    cols = {"t": [], "level": [], "dist": [], "ttc": [], "ttc_bbox": []}
    with open(path) as f:
        for row in csv.DictReader(f):
            cols["t"].append(float(row["t_s"]))
            cols["level"].append(row["level"])
            cols["dist"].append(parse_num(row["threat_dist_m"]))
            cols["ttc"].append(parse_num(row["threat_ttc_s"]))
            cols["ttc_bbox"].append(parse_num(row["threat_ttc_bbox_s"]))
    return cols


def nice_step(span, target_ticks):
    raw = span / float(target_ticks)
    magnitude = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * magnitude >= raw:
            return m * magnitude
    return 10 * magnitude


def tick_values(lo, hi, target_ticks):
    step = nice_step(hi - lo, target_ticks)
    v = math.ceil(lo / step) * step
    values = []
    while v <= hi + 1e-9:
        values.append(v)
        v += step
    return values


def put(img, text, org, scale=0.55, color=AXIS, thickness=1):
    cv2.putText(img, text, (int(org[0]), int(org[1])), FONT, scale, color, thickness, cv2.LINE_AA)


class Panel(object):
    def __init__(self, img, top, bottom, t_range, y_range, title):
        self.img = img
        self.x0, self.x1 = MARGIN_L, WIDTH - MARGIN_R
        self.y0, self.y1 = top, bottom
        self.t_lo, self.t_hi = t_range
        self.v_lo, self.v_hi = y_range
        put(img, title, (self.x0, top - 10), 0.65, AXIS, 2)

    def x(self, t):
        return int(self.x0 + (t - self.t_lo) / (self.t_hi - self.t_lo) * (self.x1 - self.x0))

    def y(self, v):
        v = min(max(v, self.v_lo), self.v_hi)
        return int(self.y1 - (v - self.v_lo) / (self.v_hi - self.v_lo) * (self.y1 - self.y0))

    def axes(self, unit):
        for v in tick_values(self.v_lo, self.v_hi, 5):
            yy = self.y(v)
            cv2.line(self.img, (self.x0, yy), (self.x1, yy), GRID, 1)
            label = ("%g %s" % (v, unit)).strip()
            put(self.img, label, (self.x0 - 10 - cv2.getTextSize(label, FONT, 0.5, 1)[0][0], yy + 5), 0.5)
        for t in tick_values(self.t_lo, self.t_hi, 10):
            cv2.line(self.img, (self.x(t), self.y0), (self.x(t), self.y1), GRID, 1)
        cv2.rectangle(self.img, (self.x0, self.y0), (self.x1, self.y1), AXIS, 1)

    def time_labels(self):
        for t in tick_values(self.t_lo, self.t_hi, 10):
            label = "%g" % t
            w = cv2.getTextSize(label, FONT, 0.5, 1)[0][0]
            put(self.img, label, (self.x(t) - w // 2, self.y1 + 20), 0.5)
        put(self.img, "time (s)", ((self.x0 + self.x1) // 2 - 30, self.y1 + 45), 0.55)

    def hline(self, v, color, label):
        yy = self.y(v)
        cv2.line(self.img, (self.x0, yy), (self.x1, yy), color, 2)
        put(self.img, label, (self.x1 - 8 - cv2.getTextSize(label, FONT, 0.5, 1)[0][0], yy - 6), 0.5, color)

    def series(self, ts, vs, color):
        """Line through the finite values; missing or infinite values leave a gap."""
        segment = []
        for t, v in zip(ts, vs):
            if v is None or math.isinf(v):
                self._polyline(segment, color)
                segment = []
            else:
                segment.append((self.x(t), self.y(v)))
        self._polyline(segment, color)

    def _polyline(self, points, color):
        if len(points) > 1:
            cv2.polylines(self.img, [np.array(points, np.int32)], False, color, 2, cv2.LINE_AA)

    def legend(self, entries):
        """Right-aligned on the title row, above the plot area."""
        widths = [cv2.getTextSize(label, FONT, 0.5, 1)[0][0] for label, _ in entries]
        x = self.x1 - sum(68 + w for w in widths) + 20
        y = self.y0 - 14
        for (label, color), w in zip(entries, widths):
            cv2.line(self.img, (x, y - 5), (x + 30, y - 5), color, 3)
            put(self.img, label, (x + 38, y), 0.5)
            x += 68 + w

    def level_strip(self, ts, levels):
        for i in range(len(ts)):
            t_next = ts[i + 1] if i + 1 < len(ts) else ts[i]
            color = LEVEL_COLORS.get(levels[i], GRID)
            cv2.rectangle(self.img, (self.x(ts[i]), self.y0), (max(self.x(t_next), self.x(ts[i]) + 1), self.y1),
                          color, cv2.FILLED)
        cv2.rectangle(self.img, (self.x0, self.y0), (self.x1, self.y1), AXIS, 1)


def plot(cols, title):
    img = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    ts = cols["t"]
    t_range = (ts[0], ts[-1] if ts[-1] > ts[0] else ts[0] + 1.0)
    put(img, title, (MARGIN_L, 40), 0.8, AXIS, 2)

    finite_dists = [d for d in cols["dist"] if d is not None and not math.isinf(d)]
    dist_max = max(finite_dists) * 1.1 if finite_dists else 12.0
    dist_panel = Panel(img, 90, 400, t_range, (0.0, max(dist_max, 1.0)), "Distance to most threatening object")
    dist_panel.axes("m")
    dist_panel.series(ts, cols["dist"], BLUE)

    ttc_panel = Panel(img, 450, 760, t_range, (0.0, TTC_MAX_S), "Time to collision (capped at %g s; gaps = not approaching)"
                      % TTC_MAX_S)
    ttc_panel.axes("s")
    ttc_panel.hline(6.0, LEVEL_COLORS["ORANGE"], "ORANGE 6 s")
    ttc_panel.hline(3.0, LEVEL_COLORS["RED"], "RED 3 s")
    ttc_panel.series(ts, cols["ttc_bbox"], PURPLE)
    ttc_panel.series(ts, cols["ttc"], BLUE)
    ttc_panel.legend([("distance TTC", BLUE), ("bbox-growth TTC", PURPLE)])

    level_panel = Panel(img, 810, 880, t_range, (0.0, 1.0), "Warning level shown")
    level_panel.level_strip(ts, cols["level"])
    level_panel.time_labels()
    return img


def latest_log():
    logs = sorted(glob.glob(os.path.join(BASE_DIR, "logs", "run_*.csv")))
    return logs[-1] if logs else None


def main():
    parser = argparse.ArgumentParser(description="Plot a FullSight run log to PNG")
    parser.add_argument("log", nargs="?", help="CSV log (default: newest in logs/)")
    parser.add_argument("--out", help="output PNG (default: next to the log)")
    parser.add_argument("--show", action="store_true", help="also show the plot in a window")
    args = parser.parse_args()

    path = args.log or latest_log()
    if not path or not os.path.isfile(path):
        raise SystemExit("No log found. Run main.py first, or pass a CSV path.")
    cols = read_log(path)
    if len(cols["t"]) < 2:
        raise SystemExit("Log %s has fewer than 2 rows." % path)

    img = plot(cols, os.path.basename(path))
    out = args.out or os.path.splitext(path)[0] + ".png"
    cv2.imwrite(out, img)
    print("Saved %s" % out)
    if args.show:
        cv2.imshow("FullSight log", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
