"""FullSight: camera-only collision warning.

Run from this folder:
  python main.py                       webcam from config.json
  python main.py --source 1            another webcam index
  python main.py --source clip.avi     replay a recorded video
  python main.py --calibrate 3.0       press C, then stand 3.0 m from the camera within 5 s
  python main.py --record              also save raw + annotated video in recordings/
  python main.py --headless            no window: status line in the terminal (Ctrl+C to stop)
  python main.py --headless --stream   ...and watch the live view in a browser at http://<address>:8080/
  python main.py --profile jetson      use the Jetson settings (automatic on the Nano; "none" disables)

Window keys: q or Esc quit, f toggle full screen, c start the calibration countdown (with --calibrate).
Headless calibration starts its countdown on launch.
"""
import argparse
import os
import sys
import time
from collections import OrderedDict

import config
from camera import FileSource, LatestFrameCamera
from decision import DecisionMaker
from detector import Detector
from display import Display, fmt_dist, fmt_ttc
from distance import Calibrator, DistanceEstimator
from logger import CsvLogger
from recorder import VideoRecorder
from stream import MjpegStreamer
from tracker import IoUTracker
from ttc import TTCEstimator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_DELAY_S = 5
STATUS_INTERVAL_S = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="FullSight camera-only collision warning")
    parser.add_argument("--source", help="webcam index (0, 1, ...) or video file; default from config.json")
    parser.add_argument("--calibrate", type=float, metavar="METERS",
                        help="calibration mode: stand this many metres from the camera")
    parser.add_argument("--record", action="store_true", help="save raw and annotated video to recordings/")
    parser.add_argument("--headless", action="store_true", help="no window; print a status line instead")
    parser.add_argument("--stream", nargs="?", const=-1, type=int, metavar="PORT",
                        help="serve the live view to a browser (port from config.json unless given)")
    parser.add_argument("--profile", help="config profile to apply (default: jetson on a Jetson, else none)")
    return parser.parse_args()


def parse_source(value):
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def open_source(source, cam_cfg):
    if isinstance(source, int):
        cam = LatestFrameCamera(source, cam_cfg["width"], cam_cfg["height"], cam_cfg["fps"],
                                cam_cfg["reconnect_interval_s"])
        hint = (" Try another --source index (list cameras with: v4l2-ctl --list-devices on Linux). On macOS, "
                "also allow your terminal or VS Code under System Settings > Privacy & Security > Camera.")
    else:
        cam = FileSource(source)
        hint = ""
    if not cam.is_opened():
        sys.exit("Couldn't open video source %r.%s" % (source, hint))
    return cam


def save_calibration(raw_cfg, profile, focal_px, frame_height, meters):
    """Write the result into the active profile (e.g. the Nano's), or the base settings when there is none."""
    if profile is None:
        target = raw_cfg["distance"]
    else:
        target = raw_cfg["profiles"][profile].setdefault("distance", OrderedDict())
    target["focal_px"] = round(focal_px, 1)
    target["focal_ref_frame_height"] = int(frame_height)
    target["_calibrated"] = ("%s at %.2f m with a %d px tall frame. Re-run --calibrate if the camera, resolution "
                             "or person height changes." % (time.strftime("%Y-%m-%d"), meters, frame_height))
    config.save(raw_cfg)


def threat_summary(decision):
    if decision.track is None:
        return "nothing detected"
    return "#%d %s %s TTC %s" % (decision.track.track_id, decision.track.cls,
                                 fmt_dist(decision.kin), fmt_ttc(decision.ttc_s))


def new_tracking(cfg):
    """Fresh tracker, TTC and warning state (at start, and after the camera comes back)."""
    decision_maker = DecisionMaker(cfg["decision"])
    return IoUTracker(cfg["tracker"]), TTCEstimator(cfg["ttc"]), decision_maker, decision_maker.update([])


def run(args):
    raw_cfg = config.load()
    if args.profile is None:
        profile = config.detect_profile()
    else:
        profile = None if args.profile == "none" else args.profile
    cfg = config.effective(raw_cfg, profile)

    source = parse_source(args.source if args.source is not None else cfg["camera"]["source"])
    is_file = not isinstance(source, int)
    cam = open_source(source, cfg["camera"])

    detector = Detector(cfg["detector"], BASE_DIR)
    distance = DistanceEstimator(cfg["distance"])
    tracker, ttc, decision_maker, decision = new_tracking(cfg)
    display = Display(cfg["display"], show_window=not args.headless)
    every_n = max(1, int(cfg["detector"]["process_every_n"]))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(BASE_DIR, cfg["output"]["log_dir"], "run_%s.csv" % stamp)
    logger = CsvLogger(log_path)
    recorders = []
    if args.record:
        record_dir = os.path.join(BASE_DIR, cfg["output"]["record_dir"])
        recorders = [VideoRecorder(os.path.join(record_dir, "raw_%s.avi" % stamp), fps=cam.fps),
                     VideoRecorder(os.path.join(record_dir, "annotated_%s.avi" % stamp), fps=cam.fps)]

    streamer = None
    if args.stream is not None:
        port = cfg["stream"]["port"] if args.stream == -1 else args.stream
        streamer = MjpegStreamer(port, cfg["stream"]["jpeg_quality"])
        print("Live view in a browser: %s" % "  or  ".join(streamer.urls()))

    print("FullSight on %s, profile: %s. Log: %s" % (source, profile or "none", os.path.relpath(log_path)))
    items = []
    camera_lost = False
    frame_size = (int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
    fps = 0.0
    det_ms = 0.0
    frame_idx = 0
    start = time.monotonic()
    last_loop = None
    last_status = 0.0

    calibrator = None
    calibrate_at = None  # when to start capturing, so you have time to walk into position
    if args.calibrate is not None:
        calibrator = Calibrator(args.calibrate, distance, cfg["distance"]["calibration_frames"])
        if args.headless:
            calibrate_at = start + CALIBRATION_DELAY_S
            print("Calibration: stand %.2f m from the camera, whole body in view. Capturing in %d s..."
                  % (args.calibrate, CALIBRATION_DELAY_S))
    try:
        while True:
            ok, frame, t = cam.read()
            if not ok:
                if cam.ended:
                    print("\nEnd of video.")
                    break
                if cam.connected:
                    continue  # just a slow frame
                # the webcam dropped out (e.g. a USB power dip): keep running and show it while it reconnects
                if not camera_lost:
                    camera_lost = True
                    print("\n[CAMERA LOST] reconnecting...")
                    tracker, ttc, decision_maker, decision = new_tracking(cfg)
                    items = []
                logger.log_camera_lost(cam.elapsed(), frame_idx)
                lost_img = display.render_camera_lost(frame_size[0], frame_size[1])
                if streamer is not None:
                    streamer.publish(lost_img)
                if args.headless:
                    sys.stdout.write("\r[CAMERA LOST] reconnecting...%45s" % "")
                    sys.stdout.flush()
                elif display.show(lost_img) in (ord("q"), 27):
                    break
                continue
            if camera_lost:
                camera_lost = False
                print("\n[CAMERA BACK] reconnect #%d" % cam.reconnects)
            now = time.monotonic()
            if last_loop is not None and now > last_loop:
                instant = 1.0 / (now - last_loop)
                fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
            last_loop = now
            frame_h, frame_w = frame.shape[:2]
            if frame_idx == 0:
                print("Frames are %dx%d" % (frame_w, frame_h))
            frame_size = (frame_w, frame_h)

            processed = frame_idx % every_n == 0
            if processed:
                det_start = time.monotonic()
                detections = detector.detect(frame)
                elapsed_ms = (time.monotonic() - det_start) * 1000.0
                det_ms = elapsed_ms if det_ms == 0.0 else 0.9 * det_ms + 0.1 * elapsed_ms

                tracks = tracker.update(detections, t)
                for track in tracks:
                    if track.updated:
                        ttc.update(track.track_id, t, distance.estimate(track.cls, track.bbox, frame_h), track.height)
                ttc.prune(track.track_id for track in tracks)

                candidates = [(track, ttc.get(track.track_id)) for track in tracker.confirmed()]
                decision = decision_maker.update(candidates)
                items = [(track, kin, decision_maker.level_for(decision_maker.track_ttc(kin)))
                         for track, kin in candidates]
                if decision.entered_red:
                    print("\n[BRAKE CMD] t=%.2fs %s (logged only, no actuator)" % (t, threat_summary(decision)))

                if calibrator is not None:
                    if calibrate_at is not None and now >= calibrate_at:
                        calibrator.start()
                        calibrate_at = None
                    focal = calibrator.feed(detections, frame_h)
                    if focal is not None:
                        distance.set_focal(focal, frame_h)
                        save_calibration(raw_cfg, profile, focal, frame_h, args.calibrate)
                        print("\nCalibration saved to config.json (%s): focal_px = %.1f at %d px frame height"
                              % ("profiles.%s" % profile if profile else "base settings", focal, frame_h))

            logger.log(t, frame_idx, processed, fps, decision, len(items))

            annotated = None
            if not args.headless or recorders or streamer is not None:
                notice = None
                if calibrate_at is not None:
                    notice = "Get in position: capturing in %d s" % max(1, int(calibrate_at - now + 0.999))
                elif calibrator is not None:
                    notice = calibrator.status()
                annotated = display.render(frame, items, decision, fps, det_ms, notice)
            if recorders:
                recorders[0].write(frame, t)
                recorders[1].write(annotated, t)
            if streamer is not None:
                streamer.publish(annotated)

            if args.headless:
                if now - last_status >= STATUS_INTERVAL_S:
                    sys.stdout.write("\r[%-6s] %-40s %4.1f fps  det %4.0f ms " % (
                        decision.level, threat_summary(decision), fps, det_ms))
                    sys.stdout.flush()
                    last_status = now
            else:
                if is_file:
                    # play files at their real speed instead of as fast as possible
                    ahead = t - (time.monotonic() - start)
                    if ahead > 0:
                        time.sleep(ahead)
                key = display.show(annotated)
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    display.toggle_fullscreen()
                if key == ord("c") and calibrator is not None:
                    calibrate_at = time.monotonic() + CALIBRATION_DELAY_S
            frame_idx += 1
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cam.release()
        logger.close()
        for recorder in recorders:
            recorder.close()
        if streamer is not None:
            streamer.close()
        display.close()

    print("Log saved: %s" % os.path.relpath(log_path))
    for recorder in recorders:
        print("Video saved: %s" % os.path.relpath(recorder.path))
    print("Plot it with: python plot_log.py %s" % os.path.relpath(log_path, BASE_DIR))


if __name__ == "__main__":
    run(parse_args())
