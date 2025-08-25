# detector.py
import os
import cv2
import csv
import numpy as np
import face_recognition
from datetime import datetime
from deepface import DeepFace

# === CONFIG ===
KNOWN_DIR = r"C:\Users\Durgadevi\Desktop\Project\Dataset"
LOG_DIR = "logs"
RECOGNITION_THRESHOLD = 0.5

# === Load Known Faces ===
known_encodings = []
known_names = []

for fname in os.listdir(KNOWN_DIR):
    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(KNOWN_DIR, fname)
        img = face_recognition.load_image_file(path)
        locs = face_recognition.face_locations(img)
        if locs:
            encoding = face_recognition.face_encodings(img, locs)[0]
            known_encodings.append(encoding)
            known_names.append(os.path.splitext(fname)[0])

# === Stress Mapping ===
def get_stress(emotion):
    mapping = {
        "happy": "low stress", "sad": "medium stress", "angry": "high stress",
        "surprise": "low stress", "fear": "high stress", "disgust": "medium stress",
        "neutral": "low stress"
    }
    return mapping.get(emotion.lower(), "low stress")

# === Logging ===
def log_results(name, ts, emo, confidence, stress, face_crop):
    os.makedirs(LOG_DIR, exist_ok=True)
    img_name = f"{name}_{ts}.jpg"
    cv2.imwrite(os.path.join(LOG_DIR, img_name), face_crop)

    log_csv = os.path.join(LOG_DIR, "log.csv")
    write_header = not os.path.exists(log_csv)

    with open(log_csv, mode='a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Timestamp", "Image", "Name", "Emotion", "Confidence", "Stress"])
        writer.writerow([ts, img_name, name, emo, f"{confidence:.2f}%", stress])

# === Analyze Faces ===
def analyze_faces(frame, locs, encs, draw_labels=True, draw_boxes=True):
    info = np.ones((480, 480, 3), np.uint8) * 255

    for i, (top, right, bottom, left) in enumerate(locs):
        face_img = frame[top:bottom, left:right]
        enc = encs[i]

        name = "Unknown"
        if known_encodings:
            distances = face_recognition.face_distance(known_encodings, enc)
            best_match_index = np.argmin(distances)
            if distances[best_match_index] < RECOGNITION_THRESHOLD:
                name = known_names[best_match_index]

        try:
            res = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)[0]
            emo = res["dominant_emotion"]
            confidence = res["emotion"][emo]
        except Exception as e:
            print(f"DeepFace error: {e}")
            emo = "Unknown"
            confidence = 0.0

        stress = get_stress(emo)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_results(name, ts, emo, confidence, stress, face_img)

        if draw_boxes:
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 255), 2)
            cv2.putText(frame, f"P{i + 1}", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if draw_labels:
            y0 = 30 + i * 120
            cv2.putText(info, f"P{i + 1}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(info, f"Name: {name}", (10, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(info, f"Emotion: {emo} ({confidence:.1f}%)", (10, y0 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(info, f"Stress: {stress}", (10, y0 + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 0), 2)

    if draw_labels:
        cv2.rectangle(info, (330, 430), (460, 480), (0, 0, 255), -1)
        cv2.putText(info, "STOP", (350, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    return info
