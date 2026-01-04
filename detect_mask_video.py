# detect_mask_video.py
# --------------------------------------------
# Real-Time Face Mask Detection + Reliable Voice Alert
# --------------------------------------------

import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
import time
import os
import threading
from tensorflow.keras.models import load_model

# -------------------------------
# PATH SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_PROTO = os.path.join(BASE_DIR, "face_detector", "deploy.prototxt")
FACE_MODEL = os.path.join(BASE_DIR, "face_detector", "res10_300x300_ssd_iter_140000.caffemodel")
MASK_MODEL = os.path.join(BASE_DIR, "model", "mask_detector.model")

# -------------------------------
# LOAD MODELS
# -------------------------------
print("[INFO] Loading models...")
face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)
mask_net = load_model(MASK_MODEL)

# -------------------------------
# VOICE ALERT SETTINGS
# -------------------------------
ALERT_INTERVAL = 3  # seconds
last_alert_time = 0

def speak_alert():
    """Create a fresh TTS engine every time (RELIABLE)"""
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.setProperty("volume", 1.0)
    engine.say("Please wear a mask")
    engine.runAndWait()
    engine.stop()

# -------------------------------
# WEBCAM SETUP
# -------------------------------
cap = cv2.VideoCapture(0)
IMG_SIZE = 160
CONF_THRESHOLD = 0.5

print("[INFO] Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > CONF_THRESHOLD:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # Preprocess
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            face = face / 255.0
            face = np.expand_dims(face, axis=0)

            (mask, no_mask) = mask_net.predict(face, verbose=0)[0]

            label = "Mask" if mask > no_mask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            label_text = f"{label}: {max(mask, no_mask)*100:.1f}%"

            # -------------------------------
            # 🔊 GUARANTEED REPEATING ALERT
            # -------------------------------
            current_time = time.time()
            if label == "No Mask" and (current_time - last_alert_time) >= ALERT_INTERVAL:
                threading.Thread(target=speak_alert, daemon=True).start()
                last_alert_time = current_time

            # Draw
            cv2.putText(frame, label_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.imshow("Face Mask Detection with Voice Alert", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()



