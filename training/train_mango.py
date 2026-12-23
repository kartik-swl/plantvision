"""Train MobileNetV3-Small on the MLD24 mango-leaf dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_imagefolder_root(search_dir: Path) -> Path | None:
    """Find a directory whose immediate subdirectories contain images."""
    if not search_dir.exists():
        return None

    for candidate in (search_dir, *search_dir.rglob("*")):
        if not candidate.is_dir():
            continue
        class_dirs = [path for path in candidate.iterdir() if path.is_dir()]
        populated_classes = [
            path
            for path in class_dirs
            if any(file.suffix.lower() in IMAGE_EXTENSIONS for file in path.iterdir() if file.is_file())
        ]
        if len(populated_classes) >= 2:
            return candidate
    return None


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    """Extract a ZIP after rejecting paths that escape the destination."""
    destination_resolved = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != destination_resolved and destination_resolved not in target.parents:
            raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
    archive.extractall(destination)


def get_dataset_root(data_dir: Path, archive_path: Path) -> Path:
    """Locate extracted MLD24 images or unpack the supplied nested ZIP archive."""
    root = find_imagefolder_root(data_dir)
    if root is not None:
        return root
    if not archive_path.exists():
        raise FileNotFoundError(
            f"Could not find class folders in {data_dir}, and archive was not found: {archive_path}"
        )

    extraction_dir = data_dir / ".mld24_extracted"
    if extraction_dir.exists():
        shutil.rmtree(extraction_dir)
    extraction_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as outer_archive:
        nested_archives = [
            entry for entry in outer_archive.infolist() if entry.filename.lower().endswith(".zip")
        ]
        if nested_archives:
            nested_path = extraction_dir / "inner_dataset.zip"
            with outer_archive.open(nested_archives[0]) as source, nested_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            with zipfile.ZipFile(nested_path) as inner_archive:
                safe_extract(inner_archive, extraction_dir)
            nested_path.unlink()
        else:
            safe_extract(outer_archive, extraction_dir)

    root = find_imagefolder_root(extraction_dir)
    if root is None:
        raise RuntimeError(f"No ImageFolder-style class directories found after extracting {archive_path}")
    print(f"Dataset extracted to: {root}")
    return root


def make_stratified_split(targets: list[int], seed: int) -> tuple[list[int], list[int], list[int]]:
    """Create deterministic 60/20/20 indices independently for every class."""
    indices_by_class: dict[int, list[int]] = defaultdict(list)
    for index, target in enumerate(targets):
        indices_by_class[target].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []
    for indices in indices_by_class.values():
        rng.shuffle(indices)
        train_end = int(len(indices) * 0.60)
        val_end = train_end + int(len(indices) * 0.20)
        train_indices.extend(indices[:train_end])
        val_indices.extend(indices[train_end:val_end])
        test_indices.extend(indices[val_end:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    return train_indices, val_indices, test_indices


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise RuntimeError("An XPU device was requested, but torch.xpu is not available.")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested, but CUDA is not available.")
        return device

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def evaluate_per_class(
    model: nn.Module, loader: DataLoader, device: torch.device, class_names: list[str]
) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for actual, predicted in zip(labels, predictions):
                confusion[int(actual), int(predicted)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    total = int(confusion.sum())
    accuracy = int(confusion.diag().sum()) / total if total else 0.0
    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "class_order": class_names,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset/extraction directory")
    parser.add_argument("--archive", type=Path, default=Path("MLD24.zip"), help="MLD24 ZIP archive")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or xpu")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (use 0 if multiprocessing is unavailable)")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet pretrained weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset_root = get_dataset_root(args.data_dir, args.archive)
    class_names = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
    if len(class_names) < 2:
        raise RuntimeError(f"Expected at least two class folders in {dataset_root}")

    split_dataset = datasets.ImageFolder(dataset_root)
    train_indices, val_indices, test_indices = make_stratified_split(split_dataset.targets, args.seed)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_base = datasets.ImageFolder(dataset_root, transform=train_transform)
    eval_base = datasets.ImageFolder(dataset_root, transform=eval_transform)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": False,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(Subset(train_base, train_indices), shuffle=True, **loader_options)
    val_loader = DataLoader(Subset(eval_base, val_indices), shuffle=False, **loader_options)
    test_loader = DataLoader(Subset(eval_base, test_indices), shuffle=False, **loader_options)

    device = select_device(args.device)
    print(f"Dataset: {dataset_root}")
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"Split sizes: train={len(train_indices)}, validation={len(val_indices)}, test={len(test_indices)}")
    print(f"Device: {device}")

    weights = None if args.no_pretrained else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    final_layer = model.classifier[-1]
    if not isinstance(final_layer, nn.Linear):
        raise TypeError("Unexpected MobileNetV3-Small classifier layout")
    model.classifier[-1] = nn.Linear(final_layer.in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "mobilenetv3_small_mld24_best.pth"
    best_val_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_accuracy)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            checkpoint = {
                "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "class_to_idx": train_base.class_to_idx,
                "architecture": "mobilenet_v3_small",
                "input_size": 224,
                "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                "validation_accuracy": best_val_accuracy,
                "seed": args.seed,
            }
            torch.save(checkpoint, checkpoint_path)

    best_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = evaluate_per_class(model, test_loader, device, class_names)
    test_metrics["best_validation_accuracy"] = best_val_accuracy
    test_metrics["split_sizes"] = {
        "train": len(train_indices),
        "validation": len(val_indices),
        "test": len(test_indices),
    }
    metrics_path = args.output_dir / "mld24_test_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    for name, scores in test_metrics["per_class"].items():
        print(f"  {name}: precision={scores['precision']:.3f}, recall={scores['recall']:.3f}, f1={scores['f1']:.3f}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Test metrics: {metrics_path}")


if __name__ == "__main__":
    main()