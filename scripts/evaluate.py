from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_imagefolder_splits  # noqa: E402
from src.model import create_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained SmartTile model on the held-out test set.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "split")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "best_model.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Model not found: {args.checkpoint}. Train first with scripts/train.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _, _, test_ds = load_imagefolder_splits(args.data_dir, checkpoint["image_size"])
    if test_ds.classes != checkpoint["class_names"]:
        raise ValueError("Test-set class names do not match the trained model.")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = create_model(checkpoint["model_name"], len(checkpoint["class_names"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())

    names = checkpoint["class_names"]
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    pd.DataFrame(report).transpose().to_csv(ROOT / "reports" / "classification_report.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("SmartTile – Test-set confusion matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(classification_report(y_true, y_pred, target_names=names, zero_division=0))
    print("Saved reports to", ROOT / "reports")


if __name__ == "__main__":
    main()
