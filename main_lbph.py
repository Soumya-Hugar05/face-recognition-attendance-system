#:::::::::::::::::::::::::::::: FACE RECOGNITION ATTENDANCE (LBPH) ::::::::::::::::::::::::::::::;
# Runs without dlib/face_recognition, uses OpenCV's LBPH recognizer

# pip install opencv-contrib-python numpy pillow

import os
import csv
from datetime import datetime
from typing import Dict, List, Tuple

import cv2
import numpy as np


def list_face_images(images_dir: str) -> List[str]:
    supported_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths: List[str] = []
    for root, _, files in os.walk(images_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_ext:
                image_paths.append(os.path.join(root, fname))
    return image_paths


def name_from_filename(path: str) -> str:
    # Prefer immediate parent directory name under faces/ as the label, else filename
    parts = os.path.normpath(path).split(os.sep)
    try:
        idx = parts.index("faces")
        if idx + 1 < len(parts) - 1:  # faces/<person>/<file>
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


def detect_largest_face(gray_img: np.ndarray, face_detector: cv2.CascadeClassifier) -> Tuple[int, int, int, int]:
    faces = face_detector.detectMultiScale(gray_img, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return (0, 0, 0, 0)
    # choose largest by area
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return (x, y, w, h)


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
        label_name = name_from_filename(img_path)
        if label_name not in id_by_label:
            id_by_label[label_name] = current_id
            label_by_id[current_id] = label_name
            current_id += 1

        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        x, y, w, h = detect_largest_face(gray, face_detector)
        if w == 0 or h == 0:
            # fallback: use whole image (not ideal, but prevents losing samples)
            face_roi = cv2.resize(gray, (200, 200))
        else:
            face_roi = gray[y : y + h, x : x + w]
            face_roi = cv2.resize(face_roi, (200, 200))

        label_id = id_by_label[label_name]
        # Add original
        train_images.append(face_roi)
        train_labels.append(label_id)
        # Simple augmentation: horizontal flip
        train_images.append(cv2.flip(face_roi, 1))
        train_labels.append(label_id)

    if not train_images:
        raise RuntimeError("No valid training faces prepared. Check your images.")

    return train_images, train_labels, label_by_id


def main() -> None:
    images_dir = "faces"

    # Train LBPH recognizer
    train_images, train_labels, id_to_name = prepare_training_data(images_dir)
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(train_images, np.array(train_labels))

    # Expected students set from training labels
    known_names = sorted(set(id_to_name.values()))
    remaining_to_log = set(known_names)
    confirmed_present = set()  # names actually confirmed and logged
    print("Loaded people:", ", ".join(known_names) if known_names else "<none>")

    # CSV setup
    now = datetime.now()
    current_date = now.strftime("%d-%m-%y")
    csv_path = f"{current_date}.csv"
    csv_file = open(csv_path, "w+", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["Name", "Time"])  # header

    # Video capture
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        csv_file.close()
        raise SystemExit("Error: Cannot open camera")

    face_detector = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    if face_detector.empty():
        cap.release()
        csv_file.close()
        raise SystemExit("Error: Failed to load Haar cascade")

    # Recognition threshold and debounce settings
    threshold = 85.0  # Lower is stricter
    min_confirmations = 5  # times a name must be seen before logging
    seen_counts: Dict[str, int] = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from camera")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Normalize contrast to improve robustness
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                face_gray = gray[y : y + h, x : x + w]
                face_gray = cv2.resize(face_gray, (200, 200))

                label_id, confidence = recognizer.predict(face_gray)
                name = id_to_name.get(label_id, "Unknown")

                # Lower confidence means better match in LBPH
                is_known = confidence < threshold
                display_name = name if is_known else "Unknown"

                # Draw bounding box and label
                color = (0, 255, 0) if is_known else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.rectangle(frame, (x, y - 30), (x + w, y), color, cv2.FILLED)
                cv2.putText(frame, f"{display_name} ({confidence:.0f})", (x + 6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # Debounce logging to reduce mislabels
                if is_known and name in remaining_to_log:
                    seen_counts[name] = seen_counts.get(name, 0) + 1
                    if seen_counts[name] >= min_confirmations:
                        remaining_to_log.remove(name)
                        writer.writerow([name, datetime.now().strftime("%H-%M-%S")])
                        csv_file.flush()
                        confirmed_present.add(name)

            # Banner showing only names actually confirmed/logged this run
            if confirmed_present:
                banner = ", ".join(sorted(confirmed_present)) + " PRESENT"
                cv2.putText(frame, banner, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3, 2)

            window_name = "Attendance (LBPH)"
            cv2.imshow(window_name, frame)
            # On-screen helper text and parameters
            help_text = f"Press r: reload  +/-: threshold({threshold:.0f})  q/ESC: quit"
            cv2.putText(frame, help_text, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            key = cv2.waitKey(1) & 0xFF
            # Quit on 'q' or ESC
            if key == ord("q") or key == 27:
                break
            # Hot-reload training if new images were added
            if key == ord("r"):
                try:
                    new_images, new_labels, new_id_to_name = prepare_training_data(images_dir)
                    recognizer.train(new_images, np.array(new_labels))
                    id_to_name = new_id_to_name
                    known_names = sorted(set(id_to_name.values()))
                    remaining_to_log = set(known_names)
                    seen_counts.clear()
                    confirmed_present.clear()
                    print("Training reloaded from faces/ (press q to quit)")
                except Exception as e:
                    print(f"Reload failed: {e}")
            # Adjust threshold on the fly
            if key == ord("+") or key == ord("="):
                threshold = min(120.0, threshold + 5.0)
            if key == ord("-") or key == ord("_"):
                threshold = max(40.0, threshold - 5.0)
            # Also quit if the window is closed
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        # Graceful exit on Ctrl+C without traceback
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        csv_file.close()


if __name__ == "__main__":
    main()


