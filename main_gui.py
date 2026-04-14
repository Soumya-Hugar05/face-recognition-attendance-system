#:::::::::::::::::::::::::::::: FACE ATTENDANCE GUI (LBPH) ::::::::::::::::::::::::::::::;
# Requirements: opencv-contrib-python, numpy, pillow

import os
import csv
import threading
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox


def list_face_images(images_dir: str) -> List[str]:
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths: List[str] = []
    for root, _, files in os.walk(images_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_ext:
                image_paths.append(os.path.join(root, fname))
    return image_paths


def name_from_path(path: str) -> str:
    parts = os.path.normpath(path).split(os.sep)
    try:
        idx = parts.index("faces")
        if idx + 1 < len(parts) - 1:
            candidate = parts[idx + 1]
            if candidate:
                formatted = " ".join(part for part in candidate.replace("_", " ").replace("-", " ").split() if part)
                return formatted.title()
    except ValueError:
        pass
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    formatted = " ".join(part for part in name.replace("_", " ").replace("-", " ").split() if part)
    return formatted.title()


def prepare_training_data(images_dir: str) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    face_detector = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    if face_detector.empty():
        raise RuntimeError("Failed to load Haar cascade for face detection")

    image_paths = list_face_images(images_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in '{images_dir}'")

    label_by_id: Dict[int, str] = {}
    id_by_label: Dict[str, int] = {}
    current_id = 0

    train_images: List[np.ndarray] = []
    train_labels: List[int] = []

    for img_path in image_paths:
        label_name = name_from_path(img_path)
        if label_name not in id_by_label:
            id_by_label[label_name] = current_id
            label_by_id[current_id] = label_name
            current_id += 1

        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            face_roi = cv2.resize(gray, (200, 200))
        else:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            face_roi = gray[y : y + h, x : x + w]
            face_roi = cv2.resize(face_roi, (200, 200))

        label_id = id_by_label[label_name]
        train_images.append(face_roi)
        train_labels.append(label_id)
        train_images.append(cv2.flip(face_roi, 1))
        train_labels.append(label_id)

    if not train_images:
        raise RuntimeError("No valid training faces prepared. Check your images.")

    return train_images, train_labels, label_by_id


class LBPHApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Face Attendance (LBPH)")
        self.images_dir = "faces"

        self.video_label = tk.Label(self.root)
        self.video_label.grid(row=0, column=0, rowspan=6, padx=10, pady=10)

        controls = tk.Frame(self.root)
        controls.grid(row=0, column=1, sticky="nw", padx=10, pady=10)

        self.start_btn = ttk.Button(controls, text="Start", command=self.start_camera)
        self.start_btn.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop_camera, state=tk.DISABLED)
        self.stop_btn.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

        self.reload_btn = ttk.Button(controls, text="Reload Faces", command=self.reload_faces)
        self.reload_btn.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        tk.Label(controls, text="Threshold (lower=stricter)").grid(row=2, column=0, columnspan=2, sticky="w")
        self.threshold_var = tk.DoubleVar(value=85.0)
        self.threshold_scale = ttk.Scale(controls, from_=40.0, to=120.0, orient=tk.HORIZONTAL, variable=self.threshold_var)
        self.threshold_scale.grid(row=3, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        tk.Label(controls, text="Present (confirmed)").grid(row=4, column=0, columnspan=2, sticky="w", pady=(10,0))
        self.present_list = tk.Listbox(controls, height=8)
        self.present_list.grid(row=5, column=0, columnspan=2, sticky="nsew")

        controls.grid_columnconfigure(0, weight=1)
        controls.grid_columnconfigure(1, weight=1)

        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.recognizer = None
        self.id_to_name: Dict[int, str] = {}
        self.known_names: List[str] = []
        self.remaining_to_log: set[str] = set()
        self.confirmed_present: set[str] = set()
        self.seen_counts: Dict[str, int] = {}
        self.min_confirmations = 5
        self.face_detector = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        if self.face_detector.empty():
            messagebox.showerror("Error", "Failed to load Haar cascade")
            return

        # Train once at startup
        try:
            self.train_recognizer()
        except Exception as e:
            messagebox.showerror("Training Error", str(e))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def train_recognizer(self) -> None:
        train_images, train_labels, self.id_to_name = prepare_training_data(self.images_dir)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        self.recognizer.train(train_images, np.array(train_labels))
        self.known_names = sorted(set(self.id_to_name.values()))
        self.remaining_to_log = set(self.known_names)
        self.confirmed_present.clear()
        self.seen_counts.clear()

    def start_camera(self) -> None:
        if self.running:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera")
            return
        # CSV for this session
        now = datetime.now()
        self.csv_path = f"{now.strftime('%d-%m-%y')}.csv"
        self.csv_file = open(self.csv_path, "w+", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["Name", "Time"])

        self.running = True
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        threading.Thread(target=self._loop, daemon=True).start()

    def stop_camera(self) -> None:
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if hasattr(self, "csv_file") and self.csv_file:
            self.csv_file.close()
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)

    def reload_faces(self) -> None:
        try:
            self.train_recognizer()
            messagebox.showinfo("Reloaded", f"Loaded: {', '.join(self.known_names) if self.known_names else '<none>'}")
            self.present_list.delete(0, tk.END)
        except Exception as e:
            messagebox.showerror("Reload Failed", str(e))

    def _loop(self) -> None:
        import time
        last_update = 0
        update_interval = 1.0 / 30.0  # Limit to 30 FPS
        
        while self.running and self.cap is not None:
            current_time = time.time()
            if current_time - last_update < update_interval:
                time.sleep(0.01)  # Small sleep to prevent busy waiting
                continue
            last_update = current_time
            
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Resize frame for better performance
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            threshold = float(self.threshold_var.get())

            for (x, y, w, h) in faces:
                face_gray = gray[y : y + h, x : x + w]
                face_gray = cv2.resize(face_gray, (200, 200))

                label_id, confidence = self.recognizer.predict(face_gray)
                name = self.id_to_name.get(label_id, "Unknown")
                is_known = confidence < threshold
                display_name = name if is_known else "Unknown"

                color = (0, 255, 0) if is_known else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.rectangle(frame, (x, y - 30), (x + w, y), color, cv2.FILLED)
                cv2.putText(frame, f"{display_name} ({confidence:.0f})", (x + 6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                if is_known and name in self.remaining_to_log:
                    self.seen_counts[name] = self.seen_counts.get(name, 0) + 1
                    if self.seen_counts[name] >= self.min_confirmations:
                        self.remaining_to_log.remove(name)
                        self.confirmed_present.add(name)
                        self.csv_writer.writerow([name, datetime.now().strftime("%H-%M-%S")])
                        self.csv_file.flush()
                        # Update GUI in main thread
                        self.root.after(0, lambda n=name: self.present_list.insert(tk.END, n))

            banner = ", ".join(sorted(self.confirmed_present)) + (" PRESENT" if self.confirmed_present else "")
            if banner:
                cv2.putText(frame, banner, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3, 2)

            # Render to Tkinter with proper sizing
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            # Resize for display if too large
            display_width = 480
            if img.width > display_width:
                ratio = display_width / img.width
                new_height = int(img.height * ratio)
                img = img.resize((display_width, new_height), Image.Resampling.LANCZOS)
            
            imgtk = ImageTk.PhotoImage(image=img)
            # Update GUI in main thread to prevent flickering
            self.root.after(0, lambda: self._update_video(imgtk))

        # cleanup last frame
        self.root.after(0, lambda: self.video_label.configure(image=""))

    def _update_video(self, imgtk) -> None:
        """Update video display in main thread"""
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

    def on_close(self) -> None:
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = LBPHApp(root)
    root.mainloop()


