# SmartTile AI

**An explainable deep-learning prototype for ceramic tile defect screening.**

SmartTile is designed around the public Mendeley dataset **“ceramics-defects-detection”** (DOI: [10.17632/47x6jdbr5j.1](https://doi.org/10.17632/47x6jdbr5j.1)). The dataset description reports 1,600 RGB images (800 normal, 800 defective) at 4096 × 3072 pixels. The authors note that the images come from a limited number of physical samples, so the effective sample diversity may be lower than the image count suggests.

This repository contains the project code. **It does not include the Mendeley images or a trained model.** Download the dataset yourself and follow the steps below.

## What is included

- Stratified train/validation/test folder preparation.
- Transfer-learning classifiers: EfficientNet-B0 (default) and MobileNetV3-Small.
- Early stopping and training-history export.
- Held-out test-set classification report and confusion matrix.
- Grad-CAM visual explanation for uploaded images.
- A single-page Streamlit dashboard for tile image upload, binary screening, estimated class probabilities and optional Grad-CAM.

## 1. Download and locate the dataset

The original images are in `D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra`. This dataset already includes the original training and held-out test sets:

```text
database\amostra\
├── Treino\
│   ├── defeituosas\
│   └── normais\
└── Teste\
    ├── defeituosas\
    └── normais\
```

Use these original `Treino` and `Teste` folders; do not use the augmented `amostra_processada` data. The preparation command below creates a validation set from `Treino` and preserves `Teste` unchanged for final evaluation. If you extracted the dataset somewhere else, replace the two paths with your own `database\amostra\Treino` and `database\amostra\Teste` paths.

## 2. Create an environment

Python 3.10–3.12 is recommended.

```bash
# Windows PowerShell
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
# python3 -m venv .venv
# source .venv/bin/activate

python -m pip install --upgrade pip
```

Install PyTorch and torchvision using the command appropriate for your machine from https://pytorch.org/get-started/locally/ . Then install the remaining packages:

```bash
pip install -r requirements.txt
```

For a CPU-only laptop, use the CPU PyTorch build. GPU training is faster but not mandatory at this dataset size and image resolution after resizing.

## 3. Prepare the splits

From the project root in PowerShell:

```powershell
python scripts\prepare_data.py --source "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Treino" --test-source "D:\ceramics-defects-detection\ceramics-defects-detection\database\amostra\Teste" --clean
```

The default 70:15 training-to-validation ratio is applied within `Treino`; `Teste` stays untouched. The output is `data\split\{train,val,test}\{class_name}\...`. For other datasets that do not provide a separate test folder, omit `--test-source` to make all three splits from `--source`.

**Important research caveat:** the dataset publisher says images were collected from a limited number of physical samples. The script performs image-level stratification because the public description does not provide a verified physical-tile group ID. If multiple photos/crops depict the same physical tile, an image-level split can put related views in train and test and inflate performance. For a stronger study, identify physical-sample IDs and create a group-wise split before reporting final results. Do not describe image-level results as proof of factory-wide generalization.

## 4. Train

```bash
python scripts/train.py
```

By default, this fine-tunes ImageNet-pretrained EfficientNet-B0 for up to 15 epochs, with early stopping. The first run may download pretrained weights from torchvision. To use MobileNetV3-Small:

```bash
python scripts/train.py --model mobilenet_v3_small --epochs 15
```

To avoid downloading pretrained weights (usually not recommended for a small dataset):

```bash
python scripts/train.py --no-pretrained
```

Useful options:

```bash
python scripts/train.py --help
```

Outputs:

- `models/best_model.pth`
- `reports/training_history_<model>.csv`
- `reports/training_summary_<model>.json`

## 5. Evaluate on the held-out test split

Do this after model selection is finished:

```bash
python scripts/evaluate.py
```

Outputs:

- `reports/classification_report.json`
- `reports/classification_report.csv`
- `reports/confusion_matrix.png`

Report accuracy alongside per-class precision, recall and F1-score. For an inspection application, pay particular attention to **defective-class recall** (missed defective tiles are false negatives) and the confusion matrix; accuracy alone can hide an unsafe error profile.

## 6. Launch the dashboard

```bash
streamlit run app.py
```

The dashboard reports **defect detected** or **no defect detected**, along with model confidence and estimated defect probability. It can optionally show a Grad-CAM overlay. Evaluation reports and confusion matrices are generated separately by `python scripts/evaluate.py`.

The dataset only has normal/defective labels, so the dashboard cannot identify defect subtypes such as cracks or deformations. Probabilities are model outputs and have not been calibrated. Grad-CAM is a coarse explanation of which regions influenced the classifier; it is not a pixel-accurate defect mask or proof that the model has learned the physical defect mechanism.

## Suggested EPICS research questions

1. How do EfficientNet-B0 and MobileNetV3-Small compare on the same ceramic image split?
2. Does the model maintain defective-class recall, or does it miss a meaningful share of faulty tiles?
3. Do Grad-CAM regions visually overlap with the apparent tile defect? This should be assessed qualitatively and not treated as segmentation accuracy without ground-truth masks.

## Limitations to state in the report

- The dataset is binary (normal/defective); it does not provide separate labels for cracks, pinholes, glaze defects, etc. Do not claim multi-class defect-type detection.
- The dataset publisher warns that the images come from a limited number of physical samples.
- A successful test result on this dataset is not evidence of performance on every tile type, camera, lighting setup or factory line.
- This is an academic prototype, not a certified factory quality-control device.

## Citation

Nascimento, L. A. do, Paulo, O., Paz, G. M. da, & Silva, M. R. M. da (2025). *ceramics-defects-detection* (Version 1). Mendeley Data. https://doi.org/10.17632/47x6jdbr5j.1

Dataset licence: CC BY 4.0 (confirm attribution requirements on the Mendeley page before redistributing images).

## Project structure

```text
SmartTile/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── data.py
│   ├── model.py
│   ├── gradcam.py
│   └── impact.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   └── evaluate.py
├── data/
│   ├── raw/       # downloaded data goes here; ignored by git
│   └── split/     # generated split; ignored by git
├── models/        # trained weights; ignored by git
└── reports/       # generated metrics/plots; ignored by git
```
