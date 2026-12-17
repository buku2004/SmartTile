# SmartTile – EPICS project notes

## Problem statement
Manual visual quality checks in ceramic tile production can be repetitive and inconsistent. A computer-vision screening aid could help flag visibly defective tiles for closer inspection and potential rework or recycling.

## Aim
Develop and evaluate an explainable image-classification prototype with a simple dashboard for binary normal/defective ceramic tile screening.

## Objectives
1. Prepare a reproducible train/validation/test dataset from original images.
2. Train and compare EfficientNet-B0 and MobileNetV3-Small.
3. Evaluate precision, recall, F1-score and confusion matrix, emphasizing defective-tile recall.
4. Visualize model attention with Grad-CAM.
5. Build a simple Streamlit dashboard for image upload, binary screening and an optional Grad-CAM explanation.

## What the current dataset supports
It supports binary normal-versus-defective classification. It does not support supervised classification of cracks, pinholes and glaze defects as separate classes unless additional class-labelled data are acquired.

## Evaluation discipline
- Use only original images for splitting; do not mix augmented copies across splits.
- If physical sample IDs are recoverable, group all views/crops from the same sample into one split.
- Keep the test split untouched during model selection.
- Report per-class metrics and discuss the source dataset's limited physical-sample diversity.
- Treat Grad-CAM as a coarse explanatory visualization, not a defect mask.
- Display model confidence as an uncalibrated probability estimate and never claim defect subtypes because the dataset has only binary labels.
