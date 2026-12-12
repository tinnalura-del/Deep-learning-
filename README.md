# Recycling Sorter — ResNet-18

A six-class household waste image-classification coursework project using TrashNet,
PyTorch/torchvision ResNet-18 transfer learning, and a Flask CPU inference application.

## Repository structure

```text
.
├── Recycling_Sorter_ResNet18_Updated.ipynb
├── report/
│   └── main.tex
├── deployment/
│   ├── app.py
│   ├── inference.py
│   ├── benchmark_cpu.py
│   ├── requirements.txt
│   ├── README.md
│   ├── templates/
│   └── model/
├── VIDEO_SCRIPT.md
└── FINAL_CHECKLIST.md
```

TrashNet images are downloaded by the notebook and are not committed to Git.
The trained `.pth` checkpoint is also excluded from Git. Export it from Colab and
copy it into `deployment/model/recycling_sorter_resnet18_best.pth`.

## Train in Google Colab

1. Upload/open the notebook in Google Colab.
2. Select a GPU runtime if available.
3. Run all cells from top to bottom and retain the outputs.
4. Download `recycling_sorter_export.zip` from the export cell.
5. Copy the `.pth` checkpoint into `deployment/model/`.

## Run locally

Follow `deployment/README.md`. Create a virtual environment, install the pinned
requirements and run:

```bash
cd deployment
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The app loads the model on CPU and does not need
Colab or internet after dependencies and the checkpoint are installed.

## Evidence

Do not claim parity, unseen-input performance, invalid-input handling or CPU
latency until these tests have been performed and recorded. Replace every
placeholder in `report/main.tex` with actual results. Use `VIDEO_SCRIPT.md`
for the 10–15-minute demonstration and `FINAL_CHECKLIST.md` before submission.

## Standalone live webcam desktop application

A Windows desktop application is included in `desktop_app/`. It uses Tkinter + OpenCV to access the laptop camera directly and runs the trained ResNet-18 checkpoint locally; it is not a website. See `desktop_app/README.md` for setup. The trained `.pth` checkpoint must first be exported from the updated Colab notebook and copied into `desktop_app/model/`.
