"""CLI script for training and evaluating 7-channel U-Net mask segmentation model."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from ng.config import load_config
from ng.vision import (
    build_unet,
    train_unet,
    ForgeDataset,
    mask_metrics,
)
from ng.utils import get_device


def evaluate_on_dataset(model: torch.nn.Module, csv_path: Path, device: torch.device, name: str) -> dict:
    """Evaluate U-Net on a given dataset CSV and return IoU/F1 metrics.

    Args:
        model: Trained U-Net model.
        csv_path: Path to dataset contract CSV with mask_path.
        device: PyTorch device.
        name: Dataset identifier.

    Returns:
        dict: Mean IoU and F1 score.
    """
    if not csv_path.exists():
        print(f"{name}: not run")
        return {"iou": "not run", "f1": "not run"}

    ds = ForgeDataset(csv_path, split="test", size=384)
    if len(ds) == 0:
        ds = ForgeDataset(csv_path, size=384)

    if len(ds) == 0:
        print(f"{name}: not run (empty dataset)")
        return {"iou": "not run", "f1": "not run"}

    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
    ious, f1s = [], []

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            gts = y.cpu().numpy()
            for b in range(len(probs)):
                iou, f1 = mask_metrics(probs[b, 0], gts[b, 0], thr=0.5)
                ious.append(iou)
                f1s.append(f1)

    mean_iou = float(np.mean(ious))
    mean_f1 = float(np.mean(f1s))
    print(f"{name} Evaluation: Mean IoU = {mean_iou:.4f}, Mean F1 = {mean_f1:.4f} ({len(ious)} samples)")
    return {"iou": mean_iou, "f1": mean_f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate U-Net mask segmentation")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--smoke", action="store_true", help="Run lightweight smoke training on CPU")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--augment", type=str, default="none", choices=["none", "jpeg_resize_crop"], help="Augmentation policy")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dev = get_device("auto")

    # Run U-Net training
    forgery_csv = Path("data/demo/forgery/forgery_contract.csv")
    metrics = train_unet(
        cfg=cfg,
        contract_csv=forgery_csv,
        smoke=args.smoke,
        epochs=args.epochs,
        augment=args.augment,
    )

    # Load best checkpoint for test evaluation
    weights_path = Path(cfg["paths"]["weights_dir"]) / "unet_best.pt"
    model = build_unet(in_channels=7, encoder="resnet34", weights=None)
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=dev, weights_only=True))
    model.to(dev)

    # 1. Synthetic test evaluation
    synthetic_eval = evaluate_on_dataset(model, forgery_csv, dev, name="Synthetic Test Split")

    # 2. CASIA test evaluation (if present)
    casia_csv = Path("data/casia/casia_test.csv")
    casia_eval = evaluate_on_dataset(model, casia_csv, dev, name="CASIA")

    # Update metrics file with test numbers
    metrics_file = Path("runs/unet_smoke/metrics.json") if args.smoke else Path("runs/unet/metrics.json")
    metrics["synthetic_test"] = synthetic_eval
    metrics["casia_test"] = casia_eval

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Final U-Net run metrics updated at {metrics_file}")


if __name__ == "__main__":
    main()
