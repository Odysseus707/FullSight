"""Simulated approach, no camera needed.

Feeds synthetic person boxes (pinhole model plus noise) through tracker -> distance -> TTC -> decision with the
settings in config.json, and prints where each warning level starts. Use it to sanity-check thresholds
before walking in front of the camera.

  python sim_approach.py               walk in at 1.4 m/s from 12 m at 30 fps, stop at 2.5 m
  python sim_approach.py --fps 4 --profile jetson     Jetson Nano settings at a Nano-like rate
"""
import argparse
import random

import config
from decision import DecisionMaker, GREEN
from detector import Detection
from distance import DistanceEstimator
from tracker import IoUTracker
from ttc import TTCEstimator


def main():
    parser = argparse.ArgumentParser(description="Simulated approach through the FullSight pipeline")
    parser.add_argument("--speed", type=float, default=1.4, help="walking speed in m/s")
    parser.add_argument("--start", type=float, default=12.0, help="start distance in m")
    parser.add_argument("--stop", type=float, default=2.5, help="distance where the person stops, in m")
    parser.add_argument("--hold", type=float, default=3.0, help="seconds to stand still at the end")
    parser.add_argument("--fps", type=float, default=30.0, help="processed frames per second")
    parser.add_argument("--noise", type=float, default=0.03, help="box height noise (fraction, 1 sigma)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", help="config profile to apply, e.g. jetson")
    args = parser.parse_args()

    cfg = config.effective(config.load(), args.profile)
    frame_w, frame_h = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
    distance = DistanceEstimator(cfg["distance"])
    tracker = IoUTracker(cfg["tracker"])
    ttc = TTCEstimator(cfg["ttc"])
    decision_maker = DecisionMaker(cfg["decision"])
    focal = distance.focal_for(frame_h)
    person_h = distance.class_heights["person"]
    rng = random.Random(args.seed)

    arrive_t = (args.start - args.stop) / args.speed
    end_t = arrive_t + args.hold
    expected_orange = decision_maker.orange_ttc_s * args.speed
    expected_red = decision_maker.red_ttc_s * args.speed
    print("Person walks %.1f -> %.1f m at %.1f m/s, %g fps, %.0f%% box noise. Ideal: ORANGE at %.1f m, RED at %.1f m"
          % (args.start, args.stop, args.speed, args.fps, args.noise * 100, expected_orange, expected_red))

    level = GREEN
    first_at = {}
    frame = 0
    while True:
        t = frame / args.fps
        if t > end_t:
            break
        true_d = max(args.stop, args.start - args.speed * t)

        box_h = focal * person_h / true_d * (1.0 + rng.gauss(0.0, args.noise))
        cx, cy = frame_w / 2.0, frame_h / 2.0
        x1, x2 = int(cx - 0.2 * box_h), int(cx + 0.2 * box_h)
        y1, y2 = max(0, int(cy - box_h / 2)), min(frame_h - 1, int(cy + box_h / 2))
        tracks = tracker.update([Detection("person", 0.9, (x1, y1, x2, y2))], t)
        for track in tracks:
            if track.updated:
                ttc.update(track.track_id, t, distance.estimate(track.cls, track.bbox, frame_h), track.height)
        decision = decision_maker.update([(tr, ttc.get(tr.track_id)) for tr in tracker.confirmed()])

        if decision.level != level:
            kin = decision.kin
            print("t=%5.2fs  true %5.2f m  est %5.2f m  closing %4.2f m/s  TTC %5.2fs  -> %s"
                  % (t, true_d, kin.distance_m, kin.closing_mps or 0.0, decision.ttc_s, decision.level))
            first_at.setdefault(decision.level, true_d)
            level = decision.level
        frame += 1

    print("Summary: ORANGE first at %s, RED first at %s (true distance), final level %s"
          % (_m(first_at.get("ORANGE")), _m(first_at.get("RED")), level))


def _m(value):
    return "never" if value is None else "%.2f m" % value


if __name__ == "__main__":
    main()
