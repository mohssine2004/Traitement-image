import sys

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from .preprocess import EMOTION_LABELS

IMG_SIZE = 48

# BGR colours per emotion
_COLORS = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   140, 0  ),
    "Fear":     (160, 32,  240),
    "Happy":    (0,   215, 0  ),
    "Sad":      (205, 92,  92 ),
    "Surprise": (0,   215, 215),
    "Neutral":  (180, 180, 180),
}


def _preprocess_face(gray_roi: np.ndarray) -> np.ndarray:
    face = cv2.resize(gray_roi, (IMG_SIZE, IMG_SIZE))
    face = face.astype(np.float32) / 255.0
    return face[np.newaxis, ..., np.newaxis]          # (1, 48, 48, 1)


def _draw_prob_bars(frame, probs, anchor_x, anchor_y):
    """Render a small bar chart of class probabilities beside the face box."""
    bar_max_w = 110
    bar_h     = 13
    gap       = 3
    text_off  = bar_max_w + 5

    for i, (label, p) in enumerate(zip(EMOTION_LABELS, probs)):
        color = _COLORS[label]
        y0 = anchor_y + i * (bar_h + gap)
        y1 = y0 + bar_h
        bar_w = int(p * bar_max_w)

        # background rail
        cv2.rectangle(frame, (anchor_x, y0), (anchor_x + bar_max_w, y1), (50, 50, 50), -1)
        # filled portion
        if bar_w > 0:
            cv2.rectangle(frame, (anchor_x, y0), (anchor_x + bar_w, y1), color, -1)
        # label + value
        cv2.putText(
            frame, f"{label[:3]} {p:.2f}",
            (anchor_x + text_off, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 230, 230), 1,
        )


def run_demo(model_path: str = "models/emotion_model.h5") -> None:
    """Run real-time emotion recognition from the default webcam."""
    print(f"[INFO] Loading model from {model_path} ...")
    model = load_model(model_path)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam (device 0).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] Press  Q  to quit  |  S  to save a screenshot")
    screenshot_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Failed to read frame — retrying ...")
            continue

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for x, y, w, h in faces:
            face_input = _preprocess_face(gray[y : y + h, x : x + w])
            probs       = model.predict(face_input, verbose=0)[0]
            top_idx     = int(np.argmax(probs))
            emotion     = EMOTION_LABELS[top_idx]
            confidence  = probs[top_idx]
            color       = _COLORS[emotion]

            # Face bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label banner above box
            label = f"{emotion}  {confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
            cv2.putText(
                frame, label, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )

            # Probability bars — try to place them to the right, fall back to left
            bar_panel_w = 190
            bar_x = x + w + 8
            if bar_x + bar_panel_w > frame.shape[1]:
                bar_x = max(0, x - bar_panel_w - 8)
            _draw_prob_bars(frame, probs, bar_x, y)

        # HUD
        cv2.putText(
            frame, f"Faces detected: {len(faces)}",
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )
        cv2.putText(
            frame, "Q: quit   S: screenshot",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1,
        )

        cv2.imshow("Emotion Recognition — Real-Time", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            screenshot_idx += 1
            path = f"models/screenshot_{screenshot_idx:03d}.png"
            cv2.imwrite(path, frame)
            print(f"[INFO] Screenshot saved: {path}")

    cap.release()
    cv2.destroyAllWindows()
