from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_imagefolder_splits  # noqa: E402
from src.model import SUPPORTED_MODELS, create_model  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    losses, predictions, labels_all = [], [], []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            labels_all.extend(labels.detach().cpu().tolist())
    return float(np.mean(losses)), float(accuracy_score(labels_all, predictions))


def main():
    parser = argparse.ArgumentParser(description="Train a SmartTile image classifier.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "split")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download/use ImageNet weights")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "best_model.pth")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_ds, val_ds, test_ds = load_imagefolder_splits(args.data_dir, args.image_size)
    class_names = train_ds.classes
    workers = 0 if sys.platform.startswith("win") else 2
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")

    model = create_model(args.model, len(class_names), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        scheduler.step(val_loss)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "val_loss": val_loss, "val_accuracy": val_acc, "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "state_dict": model.state_dict(),
                "model_name": args.model,
                "class_names": class_names,
                "image_size": args.image_size,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "seed": args.seed,
            }, args.output)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    pd.DataFrame(history).to_csv(ROOT / "reports" / f"training_history_{args.model}.csv", index=False)
    checkpoint = torch.load(args.output, map_location=device, weights_only=False)
    model = create_model(checkpoint["model_name"], len(checkpoint["class_names"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, None, device, False)
    result = {
        "model": args.model,
        "classes": class_names,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "note": "Evaluate only once on the held-out test split; image-level splitting may not separate repeated views of the same physical tile.",
    }
    with open(ROOT / "reports" / f"training_summary_{args.model}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Saved model: {args.output}")


if __name__ == "__main__":
    main()
