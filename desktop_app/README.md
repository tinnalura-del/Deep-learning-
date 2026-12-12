# Live Waste Detection — Windows Desktop App

This is a standalone laptop application. It opens the laptop webcam directly with OpenCV and runs the project's trained ResNet-18 model locally on the CPU. It does not use a browser, Flask, a website, or an internet connection for inference after dependencies and the model are installed.

## 1. Requirements
- Windows 10/11, 64-bit
- Python 3.10 or 3.11 (recommended)
- Laptop webcam and permission for desktop apps to use it
- The trained checkpoint exported by `Recycling_Sorter_ResNet18_Updated.ipynb`

## 2. Add the trained model
After running the updated notebook in Google Colab, download `recycling_sorter_export.zip` and extract `recycling_sorter_resnet18_best.pth` into this folder:

`desktop_app/model/recycling_sorter_resnet18_best.pth`

The `.pth` file is not included because the model has not yet been trained/exported. Do not use a random or untrained checkpoint for the tutor demonstration.

## 3. Install and run
1. Install Python 3.10 or 3.11 and select **Add Python to PATH**.
2. Put the checkpoint in the `model` folder as described above.
3. Double-click `START_WINDOWS.bat`.
4. Click **START CAMERA** and show a waste item to the webcam.
5. Click **STOP CAMERA** when finished.

If PyTorch installation fails, install the CPU versions using the official PyTorch installation selector, then run `python -m pip install opencv-python==4.10.0.84 Pillow==10.4.0` and launch `python desktop_app.py`.

## 4. Camera troubleshooting
- Close Teams, Zoom, Camera, or any other application currently using the webcam.
- In Windows Settings → Privacy & security → Camera, enable camera access and desktop-app access.
- If you have an external webcam, connect it before launching the app.

## Important evaluation note
This application performs **image classification**: it classifies the main content of each camera frame into one of the six trained classes (cardboard, glass, metal, paper, plastic, trash). It is not a bounding-box object detector and does not separately locate multiple objects in one frame. Confidence is the model's softmax score, not a calibrated probability. Report measured latency and test results only after running the app with the trained checkpoint on the demonstration laptop.
