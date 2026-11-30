# Real-time object detection from the webcam using a pre-trained MobileNet-SSD (Caffe) model.
# Run from a terminal:  .venv/bin/python src/detect.py   (press q in the video window to quit)

from pathlib import Path

import cv2

# model files live next to this script: https://github.com/djmv/MobilNet_SSD_opencv
MODEL_DIR = Path(__file__).resolve().parent
PROTOTXT = MODEL_DIR / "MobileNetSSD_deploy.prototxt"
CAFFE_MODEL = MODEL_DIR / "MobileNetSSD_deploy.caffemodel"

CONFIDENCE_THRESHOLD = 0.5

# class ids the model was trained on
CLASS_NAMES = {0: 'background',
    1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
    5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair',
    10: 'cow', 11: 'diningtable', 12: 'dog', 13: 'horse',
    14: 'motorbike', 15: 'person', 16: 'pottedplant',
    17: 'sheep', 18: 'sofa', 19: 'train', 20: 'tvmonitor'}


def draw_detections(frame, detections):
    height, width = frame.shape[:2]
    # detections has shape (1, 1, N, 7); each row is [image_id, label, conf, x_min, y_min, x_max, y_max]
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence <= CONFIDENCE_THRESHOLD:
            continue

        class_id = int(detections[0, 0, i, 1])
        x1 = int(detections[0, 0, i, 3] * width)
        y1 = int(detections[0, 0, i, 4] * height)
        x2 = int(detections[0, 0, i, 5] * width)
        y2 = int(detections[0, 0, i, 6] * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0))

        if class_id in CLASS_NAMES:
            label = f"{CLASS_NAMES[class_id]}: {confidence:.2f}"
            (w, h), t = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y1 = max(y1, h)
            cv2.rectangle(frame, (x1, y1 - h), (x1 + w, y1 + t), (0, 0, 0), cv2.FILLED)
            cv2.putText(frame, label, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))


def main():
    net = cv2.dnn.readNetFromCaffe(str(PROTOTXT), str(CAFFE_MODEL))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Couldn't open the webcam. Allow your terminal app under "
                         "System Settings > Privacy & Security > Camera.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Couldn't read a frame from the webcam")
                break

            blob = cv2.dnn.blobFromImage(frame, scalefactor=1/127.5, size=(300, 300),
                                         mean=(127.5, 127.5, 127.5), swapRB=True, crop=False)
            net.setInput(blob)
            draw_detections(frame, net.forward())

            cv2.imshow("Detections", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
