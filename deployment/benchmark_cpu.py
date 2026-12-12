import argparse
import platform
import statistics
import time
from pathlib import Path
import torch
from inference import RecyclingSorter

parser = argparse.ArgumentParser()
parser.add_argument("image", help="Path to a valid JPG/JPEG/PNG test image")
parser.add_argument("--runs", type=int, default=30)
args = parser.parse_args()

sorter = RecyclingSorter(Path("model") / "recycling_sorter_resnet18_best.pth")
# Warm-up to reduce one-off initialisation effects.
for _ in range(5):
    sorter.predict(args.image)

times = []
for _ in range(args.runs):
    result = sorter.predict(args.image)
    times.append(result["inference_ms"])

print("CPU device:", platform.processor() or platform.machine())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Runs:", args.runs)
print(f"Mean inference time: {statistics.mean(times):.2f} ms")
print(f"Median inference time: {statistics.median(times):.2f} ms")
print(f"Minimum / maximum: {min(times):.2f} / {max(times):.2f} ms")
print("Prediction:", result["prediction"])
print("Confidence:", result["confidence_percent"], "%")
