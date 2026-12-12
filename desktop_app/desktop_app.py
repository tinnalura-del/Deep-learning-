"""Live Recycling Sorter - standalone laptop webcam application.
Uses the trained ResNet-18 checkpoint exported by the project notebook.
"""
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageTk
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "recycling_sorter_resnet18_best.pth"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class WasteClassifier:
    def __init__(self, checkpoint_path: Path):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "Trained model not found. Copy recycling_sorter_resnet18_best.pth "
                "into the desktop_app/model folder."
            )
        self.device = torch.device("cpu")
        # weights_only=False is explicit because this is the project's own checkpoint.
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:  # compatibility with older PyTorch
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.class_names = checkpoint["class_names"]
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    @torch.inference_mode()
    def predict_bgr(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        probabilities = F.softmax(self.model(tensor), dim=1)[0]
        index = int(torch.argmax(probabilities))
        return self.class_names[index], float(probabilities[index])


class LiveWasteApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Live Waste Detection | ResNet-18")
        self.root.geometry("1050x720")
        self.root.minsize(800, 600)
        self.root.configure(bg="#f3f6f8")
        self.camera = None
        self.running = False
        self.photo = None
        self.classifier = None
        self.last_prediction_time = 0.0
        self.last_prediction = None
        self.busy = False

        self._build_ui()
        self._load_model()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TButton", font=("Segoe UI", 11), padding=9)
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), background="#f3f6f8", foreground="#15324b")
        style.configure("Info.TLabel", font=("Segoe UI", 11), background="#f3f6f8", foreground="#405466")

        header = tk.Frame(self.root, bg="#f3f6f8")
        header.pack(fill="x", padx=24, pady=(18, 10))
        ttk.Label(header, text="LIVE WASTE DETECTION", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="ResNet-18 household waste classifier • Laptop camera", style="Info.TLabel").pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, bg="#f3f6f8")
        body.pack(fill="both", expand=True, padx=24, pady=10)
        camera_panel = tk.Frame(body, bg="#101820", highlightthickness=1, highlightbackground="#cbd5df")
        camera_panel.pack(side="left", fill="both", expand=True)
        self.video_label = tk.Label(camera_panel, text="Camera is stopped\n\nPress  START CAMERA  to begin", bg="#101820", fg="white", font=("Segoe UI", 17), justify="center")
        self.video_label.pack(fill="both", expand=True, padx=4, pady=4)

        side = tk.Frame(body, bg="white", width=270, highlightthickness=1, highlightbackground="#d9e1e8")
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)
        tk.Label(side, text="DETECTION RESULT", bg="white", fg="#607080", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18, pady=(22, 8))
        self.result_label = tk.Label(side, text="Waiting for camera", bg="white", fg="#15324b", font=("Segoe UI", 21, "bold"), wraplength=225, justify="left")
        self.result_label.pack(anchor="w", padx=18, pady=(0, 8))
        self.confidence_label = tk.Label(side, text="Confidence: --", bg="white", fg="#2e7d5b", font=("Segoe UI", 13, "bold"))
        self.confidence_label.pack(anchor="w", padx=18, pady=4)
        ttk.Separator(side).pack(fill="x", padx=18, pady=18)
        tk.Label(side, text="SUPPORTED CLASSES", bg="white", fg="#607080", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18, pady=(0, 8))
        for name in ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]:
            tk.Label(side, text="•  " + name, bg="white", fg="#263746", font=("Segoe UI", 11)).pack(anchor="w", padx=20, pady=3)
        self.status_label = tk.Label(side, text="Model: checking...", bg="white", fg="#a05b00", font=("Segoe UI", 9), wraplength=230, justify="left")
        self.status_label.pack(side="bottom", anchor="w", padx=18, pady=18)

        controls = tk.Frame(self.root, bg="#f3f6f8")
        controls.pack(fill="x", padx=24, pady=(0, 18))
        self.start_button = ttk.Button(controls, text="▶  START CAMERA", command=self.start_camera)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="■  STOP CAMERA", command=self.stop_camera, state="disabled")
        self.stop_button.pack(side="left", padx=10)
        ttk.Button(controls, text="Exit", command=self.close).pack(side="right")

    def _load_model(self):
        try:
            self.classifier = WasteClassifier(MODEL_PATH)
            self.status_label.config(text="Model: loaded successfully", fg="#21804b")
            self.start_button.config(state="normal")
        except Exception as exc:
            self.status_label.config(text="Model: not ready — add trained checkpoint", fg="#b42318")
            self.start_button.config(state="disabled")
            messagebox.showwarning(
                "Trained model required",
                f"The desktop app is ready, but the trained model file is missing.\n\n{exc}\n\n"
                "After training in Colab, copy the exported .pth file into:\n" + str(MODEL_PATH)
            )

    def start_camera(self):
        if self.classifier is None:
            messagebox.showerror("Model unavailable", "Add the trained ResNet-18 checkpoint first.")
            return
        # Try common camera indices in order; index 0 is the default laptop webcam.
        for index in (0, 1, 2):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY)
            if cap.isOpened():
                self.camera = cap
                break
            cap.release()
        if self.camera is None or not self.camera.isOpened():
            messagebox.showerror("Camera unavailable", "Could not open a camera. Check camera permissions and close other apps using it.")
            return
        self.running = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.status_label.config(text="Camera: live", fg="#21804b")
        self._update_frame()

    def _update_frame(self):
        if not self.running or self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.stop_camera()
            messagebox.showerror("Camera error", "The camera stopped providing frames.")
            return
        now = time.monotonic()
        # Inference every 0.35 s keeps the preview responsive on a CPU laptop.
        if self.classifier and (now - self.last_prediction_time >= 0.35) and not self.busy:
            self.busy = True
            try:
                label, confidence = self.classifier.predict_bgr(frame)
                self.last_prediction = (label, confidence)
                self.last_prediction_time = now
                self.result_label.config(text=label.title())
                self.confidence_label.config(text=f"Confidence: {confidence * 100:.1f}%")
            except Exception as exc:
                self.result_label.config(text="Prediction error")
                self.confidence_label.config(text=str(exc)[:60])
            finally:
                self.busy = False

        if self.last_prediction:
            label, confidence = self.last_prediction
            overlay = f"{label.upper()}  |  {confidence * 100:.1f}%"
            cv2.rectangle(frame, (10, 10), (min(frame.shape[1] - 10, 440), 55), (20, 90, 55), -1)
            cv2.putText(frame, overlay, (22, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((720, 560))
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.config(image=self.photo, text="")
        self.root.after(30, self._update_frame)

    def stop_camera(self):
        self.running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.video_label.config(image="", text="Camera is stopped\n\nPress  START CAMERA  to begin")
        self.photo = None
        self.start_button.config(state="normal" if self.classifier else "disabled")
        self.stop_button.config(state="disabled")
        self.status_label.config(text="Camera: stopped", fg="#607080")

    def close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    # CPU inference is intentional for portability during a classroom demonstration.
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    root = tk.Tk()
    app = LiveWasteApp(root)
    root.mainloop()
