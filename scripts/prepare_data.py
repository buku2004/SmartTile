from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import IMAGE_EXTENSIONS, image_files  # noqa: E402


def find_class_directories(source: Path) -> dict[str, list[Path]]:
    """Find a directory whose immediate subfolders each contain images.

    Expected layout: source/<class_name>/*.(jpg|png|...). The search also
    supports an extracted archive with one or more parent directories.
    """
    candidates: list[tuple[int, int, Path, dict[str, list[Path]]]] = []
    for parent in [source, *[p for p in source.rglob("*") if p.is_dir()]]:
        class_dirs = [p for p in parent.iterdir() if p.is_dir()]
        mapping = {}
        for class_dir in class_dirs:
            files = image_files(class_dir)
            if files:
                mapping[class_dir.name] = files
        if len(mapping) >= 2:
            total = sum(len(v) for v in mapping.values())
            # Prefer known binary labels, then the directory with most images.
            names = {k.lower().replace("-", "_").replace(" ", "_") for k in mapping}
            known = bool(names & {
                "normal", "normais", "good", "defective", "defect", "bad", "damaged",
                "defeituosa", "defeituosas",
            })
            candidates.append((int(known), total, parent, mapping))
    if not candidates:
        raise ValueError(
            "Could not find at least two class subfolders containing images. "
            "Arrange the originals in class folders such as SOURCE/normal/ and SOURCE/defective/."
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, selected_parent, selected = candidates[-1]
    print(f"Detected class folders under: {selected_parent}")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Create stratified train/validation/test folders.")
    parser.add_argument("--source", required=True, type=Path, help="Training images folder with one subfolder per class")
    parser.add_argument(
        "--test-source",
        type=Path,
        help="Optional held-out test images folder with the same class subfolders as --source",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "split")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete existing output split before writing")
    args = parser.parse_args()

    if not args.source.exists():
        raise FileNotFoundError(args.source)
    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise ValueError("--train + --val + --test must equal 1.0")
    if min(args.train, args.val, args.test) <= 0:
        raise ValueError("All split fractions must be greater than zero")
    if args.test_source is not None and not args.test_source.exists():
        raise FileNotFoundError(args.test_source)

    source_text = f"{args.source} {args.test_source or ''}".lower()
    if any(token in source_text for token in ("amostra_processada", "augmented", "processed")):
        print("WARNING: source path appears to contain augmented/processed data. Prefer the original images only.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    classes = find_class_directories(args.source)
    test_classes = find_class_directories(args.test_source) if args.test_source else None
    if test_classes is not None and set(test_classes) != set(classes):
        raise ValueError(
            "Training and test folders must contain the same class subfolders. "
            f"Training: {sorted(classes)}; test: {sorted(test_classes)}"
        )
    if args.clean and args.output.exists():
        shutil.rmtree(args.output)

    for split in ("train", "val", "test"):
        for class_name in classes:
            (args.output / split / class_name).mkdir(parents=True, exist_ok=True)

    summary = {}
    for class_name, files in classes.items():
        if len(files) < 10:
            raise ValueError(
                f"Class '{class_name}' has only {len(files)} training images; "
                "too few for a reliable train/validation split."
            )
        if test_classes is not None:
            train_files, val_files = train_test_split(
                files,
                test_size=args.val / (args.train + args.val),
                random_state=args.seed,
                shuffle=True,
            )
            test_files = test_classes[class_name]
            if not test_files:
                raise ValueError(f"Test class '{class_name}' contains no images.")
        else:
            train_files, holdout = train_test_split(
                files, test_size=(args.val + args.test), random_state=args.seed, shuffle=True
            )
            relative_test_fraction = args.test / (args.val + args.test)
            val_files, test_files = train_test_split(
                holdout, test_size=relative_test_fraction, random_state=args.seed, shuffle=True
            )
        for split, selected_files in (("train", train_files), ("val", val_files), ("test", test_files)):
            destination = args.output / split / class_name
            for index, file_path in enumerate(selected_files):
                # Prefix index to avoid collisions when source subdirectories reuse filenames.
                target = destination / f"{index:05d}_{file_path.name}"
                shutil.copy2(file_path, target)
            summary[f"{split}/{class_name}"] = len(selected_files)

    print("\nSplit summary:")
    for key, count in summary.items():
        print(f"  {key:24s} {count:5d}")
    print(f"\nDone. Output: {args.output.resolve()}")
    if test_classes is not None:
        print("Used the supplied test folder unchanged; validation was split from the training folder.")
    print("Caution: this is image-level stratification. If several images come from the same physical tile/sample,")
    print("group them by physical sample before splitting to avoid near-duplicate leakage.")


if __name__ == "__main__":
    main()
