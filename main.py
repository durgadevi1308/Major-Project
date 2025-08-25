# main.py
import cv2
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import face_recognition

from detector import analyze_faces  # import from detector.py

stop_clicked = False

def mouse_cb(event, x, y, flags, param):
    global stop_clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        if 970 <= x <= 1100 and 430 <= y <= 480:
            stop_clicked = True

def run_webcam_detection():
    global stop_clicked
    stop_clicked = False
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Live")
    cv2.setMouseCallback("Live", mouse_cb)

    while True:
        ret, frame = cap.read()
        if not ret or stop_clicked:
            break

        frame = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, locs)

        info = analyze_faces(frame, locs, encs, draw_labels=True, draw_boxes=True)
        combined = np.hstack((frame, info))
        cv2.imshow("Live", combined)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    stop_clicked = False

def run_image_upload():
    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if 970 <= x <= 1100 and 430 <= y <= 480:
                cv2.destroyWindow("Uploaded Image")

    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if not file_path:
        return

    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Error", "Unable to read the image.")
        return

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb)
    encs = face_recognition.face_encodings(rgb, locs)

    if not locs or not encs:
        messagebox.showwarning("No Face", "No faces were detected.")
        return

    display_img = img.copy()
    info_panel = analyze_faces(display_img, locs, encs, draw_labels=True, draw_boxes=True)
    display_img = cv2.resize(display_img, (640, 480))
    combined = np.hstack((display_img, info_panel))

    cv2.namedWindow("Uploaded Image")
    cv2.setMouseCallback("Uploaded Image", on_mouse_click)
    cv2.imshow("Uploaded Image", combined)

    while True:
        if cv2.getWindowProperty("Uploaded Image", cv2.WND_PROP_VISIBLE) < 1:
            break
        if cv2.waitKey(20) & 0xFF == 27:
            break

    cv2.destroyWindow("Uploaded Image")

def main_gui():
    root = tk.Tk()
    root.title("Stress Detection System")
    root.geometry("400x300")

    tk.Label(root, text="Choose Detection Mode", font=("Arial", 16)).pack(pady=20)

    tk.Button(root, text="Start Webcam Detection", font=("Arial", 12),
              command=lambda: threading.Thread(target=run_webcam_detection).start()).pack(pady=10)

    tk.Button(root, text="Upload Image", font=("Arial", 12),
              command=run_image_upload).pack(pady=10)

    tk.Button(root, text="Exit", font=("Arial", 12), command=root.destroy).pack(pady=20)

    root.mainloop()

if __name__ == "__main__":
    main_gui()
