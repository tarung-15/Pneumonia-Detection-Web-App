# PneumoAI | Chest X-ray research workstation

PneumoAI is a local, end-to-end machine learning demo. Upload a de-identified chest radiograph to see a **Normal** or **Pneumonia** model prediction, both class scores, and an interactive Grad-CAM overlay. The same interface shows how the model was built and how it performed on held-out images.

**For academic and research purposes only. Clinical diagnosis is outside the scope of this project.**

![PneumoAI upload workspace with an empty assessment panel](docs/screenshots/workspace.png)

## Tech stack

| Area | Technologies | Role |
|---|---|---|
| Languages and runtimes | Python 3.11, JavaScript (JSX), Node.js, HTML, CSS | Training, API, browser UI, and build scripts |
| Machine learning | PyTorch 2.9.1, Torchvision 0.24.1, ImageNet-pretrained DenseNet121 | Transfer learning and two-class inference |
| Data and evaluation | NumPy, Pillow, scikit-learn | Image decoding and resizing, array processing, grouped splitting, and evaluation metrics |
| Explainability and charts | Grad-CAM, Pillow, Base64, native SVG | Image overlays, browser display, and ROC visualization |
| Backend | Django 5.2, Django REST Framework, django-cors-headers | Multipart prediction API and local cross-origin configuration |
| Frontend | React 19, React DOM, Vite 7, Tailwind CSS 4, Lucide React | Interactive workstation, styling, and icons |
| Verification | pytest, Django system checks, Python HTTP smoke test, headless Microsoft Edge via Chrome DevTools Protocol | Model, API, and browser workflow tests |
| Reproducibility and delivery | pip, Python venv, npm lockfile, PowerShell, Git, GitHub | Dependency management, local startup, and source publishing |
| Training data | Kaggle Chest X-Ray Images (Pneumonia) | Labeled radiographs for training, validation, and testing |

## What the app does

- **React, Vite and Tailwind CSS** provide drag-and-drop upload, a side-by-side image viewer, an opacity slider, and a printable research summary.
- **Django REST Framework** validates a single PNG or JPEG, runs the loaded checkpoint, and returns the prediction and Grad-CAM image. Local uploads are processed in memory.
- **PyTorch and Torchvision** implement ImageNet-initialized DenseNet121, trained with class-weighted cross-entropy and AdamW. The project fine-tunes the final dense block and a two-class head.
- **Model Metrics** presents a measured ROC curve, confusion matrix, and an architecture walkthrough.

### Example predictions

| Normal sample | Pneumonia sample |
|---|---|
| ![Normal prediction with original X-ray and Grad-CAM](docs/screenshots/normal.png) | ![Pneumonia prediction with original X-ray and Grad-CAM](docs/screenshots/pneumonia.png) |

### Model metrics and architecture

| Test-set performance | Model architecture and pipeline |
|---|---|
| ![Held-out metrics, confusion matrix and ROC curve](docs/screenshots/model-performance.png) | ![DenseNet121 pipeline and architecture cards](docs/screenshots/model-architecture.png) |

## Measured results

| Metric | Held-out result |
|---|---:|
| Accuracy | 96.91% |
| Precision | 97.33% |
| Recall / sensitivity | 98.47% |
| Specificity | 92.72% |
| F1 | 97.89% |
| ROC-AUC | 0.9933 |

The checkpoint caught **837 of 850** pneumonia-labeled images and flagged **23 of 316** normal-labeled images. The held-out test included 1,166 images. Validation average precision selected epoch 4 of a five-epoch Windows CPU run. [Full evaluation](RESULTS.md)

## Dataset and limitations

The Kaggle archive contains chest X-rays. We removed 32 extra exact copies from 5,856 images and kept matching filename groups together across training, validation, calibration reserve, and test splits. Filename grouping reduces known leakage risks. Verified patient linkage and performance at other hospitals or on adults are unavailable. The confidence shown is an uncalibrated model score. Grad-CAM highlights regions that influenced a prediction.

- Dataset and screenshots: D. S. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, distributed as Chest X-Ray Images (Pneumonia). The screenshots include resized grayscale example images and generated heatmap overlays. [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) · [Original data](https://data.mendeley.com/datasets/rscbjbr9sj/2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- DenseNet and chest X-ray research background. [DenseNet paper](https://arxiv.org/abs/1608.06993) · [CheXNet paper](https://arxiv.org/abs/1711.05225)

## Run locally

Use **Python 3.11** and **Node.js 22.12 or later**. From the cloned repository root in PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
npm.cmd --prefix frontend ci
~~~

Place the downloaded Kaggle ZIP at `ml_pipeline/data/chest-xray-v2.zip`. Use the path to your downloaded file if the name differs.

~~~powershell
.\.venv\Scripts\python -m ml_pipeline.prepare .\ml_pipeline\data\chest-xray-v2.zip
.\.venv\Scripts\python -m ml_pipeline.train --epochs 5 --batch 8 --cache-frozen
.\scripts\start-local.ps1
~~~

Open [http://127.0.0.1:5173/](http://127.0.0.1:5173/). The launcher starts Django on port 8000 and Vite on port 5173. Upload a de-identified PNG or JPEG up to 10 MiB. The optional quick-select buttons use local research PNGs named `demo-normal.png` and `demo.png` under `ml_pipeline/data/`.

The dataset archive, standalone sample images, and trained checkpoint stay local. Training writes `ml_pipeline/models/densenet121_pneumonia.pth` and a JSON report. Restart Django after replacing its checkpoint. For CUDA training, install the corresponding [official PyTorch wheels](https://pytorch.org/get-started/previous-versions/) and omit `--cache-frozen` if you want a fresh random rotation each epoch.

## Repository guide

| Path | Role |
|---|---|
| [ml_pipeline/](ml_pipeline/) | Data preparation, DenseNet transfer learning, evaluation and Grad-CAM |
| [backend/](backend/) | Django startup and prediction service |
| [frontend/](frontend/) | React workstation and model metrics modal |
| [scripts/](scripts/) | Local launcher, smoke check and verified ROC export |

~~~powershell
.\.venv\Scripts\python backend\manage.py check
.\.venv\Scripts\python -m pytest -q
npm.cmd --prefix frontend run build
~~~

With the trained local stack running and both optional sample PNGs present, run `node frontend/tests/browser.mjs` to exercise upload, sample inference, overlay opacity, printing, and the metrics modal.
