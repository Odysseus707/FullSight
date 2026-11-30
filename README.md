# 🚲 FullSight

![A bike with a camera watches a person walk toward it; the warning goes green, orange, red](assets/banner.svg)

A collision-warning camera for bikes. It spots people and vehicles, works out how far away they are and how fast they're closing in, and shouts before you meet. 🛎️

| Light | Time to collision | What happens |
|:-:|:-:|---|
| 🟢 | > 6 s | Pedal on |
| 🟠 | 3 – 6 s | Heads up |
| 🔴 | ≤ 3 s | Driver alert light goes on and a brake command is logged |

**How it works:** webcam → MobileNet-SSD detector → tracker → distance from box height → time to collision → 🟢🟠🔴

## Ride it

```bash
cd fullsight
python main.py                       # laptop, live window
python main.py --calibrate 3.0       # press C, then stand 3 m from the camera
python sim_approach.py               # simulated walk-in, no camera needed
```

On a **Jetson Nano**:

```bash
./deploy.sh push user@192.168.55.1                 # copy it over
python3 main.py --headless --stream                # run on the Nano
# then open http://192.168.55.1:8080 on your laptop 🍿
```

Needs Python 3.6+, OpenCV and numpy. All tuning values live in `fullsight/config.json`.

<sub>Camera only for now, with radar coming soon. Detector: [MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD).</sub>
