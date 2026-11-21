"""Vision models for NewsGuard: 7-channel U-Net manipulation mask segmentation.

Inputs: 7-channel tensors (RGB + ELA + 3 SRM) of shape (7, 384, 384)
Outputs: pixel-level manipulation heatmaps of shape (1, 384, 384) and image-level forgery scores
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ng.config import load_config
from ng.forensics import seven_channel
from ng.utils import get_device, seed_everything


def build_unet(
    in_channels: int = 7,
    encoder: str = "resnet34",
    weights: Optional[str] = "imagenet",
) -> nn.Module:
    """Build U-Net manipulation mask segmentation model.

    Args:
        in_channels: Number of input channels (7: RGB + ELA + 3 SRM).
        encoder: Backbone encoder name (default 'resnet34').
        weights: Pretrained encoder weights ('imagenet' or None). When NG_OFFLINE=1, forced to None.

    Returns:
        nn.Module: PyTorch U-Net model instance.
    """
    if os.environ.get("NG_OFFLINE", "0") == "1":
        weights = None

    try:
        model = smp.Unet(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=in_channels,
            classes=1,
            activation=None,  # Output raw logits
        )
    except Exception:
        # Fallback to random weights if offline or weights cannot be fetched
        model = smp.Unet(
            encoder_name=encoder,
            encoder_weights=None,
            in_channels=in_channels,
            classes=1,
            activation=None,
        )
    return model


class DiceBCELoss(nn.Module):
    """Hybrid loss function combining Binary Cross Entropy and soft Dice loss."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice + BCE loss.

        Args:
            logits: Predicted logits of shape (B, 1, H, W).
            targets: Binary ground-truth masks of shape (B, 1, H, W).

        Returns:
            torch.Tensor: Scalar loss value.
        """
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_loss = 1.0 - (
            (2.0 * intersection + self.smooth)
            / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        )
        return bce_loss + dice_loss


class ForgeDataset(Dataset):
    """PyTorch Dataset loading 7-channel tensors and corresponding ground-truth binary masks."""

    def __init__(
        self,
        contract_csv: str | Path,
        split: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
        augment: str = "none",
        size: int = 384,
    ) -> None:
        """Initialize ForgeDataset.

        Args:
            contract_csv: Path to contract CSV (with image_path and optional mask_path).
            split: Filter to 'train', 'val', or 'test'.
            cache_dir: Directory containing precomputed forensic npz caches.
            augment: Augmentation policy ('none' or 'jpeg_resize_crop').
            size: Image height and width (default 384).
        """
        self.df = pd.read_csv(contract_csv)
        if split is not None and "split" in self.df.columns:
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.augment = augment
        self.size = size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        p_id = str(row["id"])
        img_p = Path(row["image_path"])
        mask_p = Path(row.get("mask_path", "")) if pd.notna(row.get("mask_path")) else None

        # Check if precomputed forensic npz exists
        ch7 = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{p_id}_forensics.npz"
            if cache_file.exists():
                try:
                    data = np.load(cache_file)
                    ch7 = data["seven_channel"]
                except Exception:
                    ch7 = None

        if ch7 is None:
            with Image.open(img_p) as im:
                img_arr = np.array(im.convert("RGB"))

            # Optional raw RGB image augmentation before forensic computation
            if self.augment == "jpeg_resize_crop":
                rng = np.random.default_rng()
                # Random JPEG re-save (50-95)
                q = int(rng.integers(50, 96))
                bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
                _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                img_arr = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

            ch7 = seven_channel(img_arr, size=self.size)

        # Load or generate mask
        if mask_p is not None and mask_p.exists():
            with Image.open(mask_p) as m_im:
                mask_arr = np.array(m_im.convert("L"))
                # Resize mask to (size, size)
                mask_resized = cv2.resize(mask_arr, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
                mask_bin = (mask_resized > 127).astype(np.float32)
        else:
            mask_bin = np.zeros((self.size, self.size), dtype=np.float32)

        tensor_ch7 = torch.from_numpy(ch7.copy()).to(torch.float32)
        tensor_mask = torch.from_numpy(mask_bin[None, :, :].copy()).to(torch.float32)

        # Tensor-level random horizontal flip for training
        if self.augment in ("jpeg_resize_crop", "flip") and torch.rand(1).item() > 0.5:
            tensor_ch7 = torch.flip(tensor_ch7, dims=[-1])
            tensor_mask = torch.flip(tensor_mask, dims=[-1])

        return tensor_ch7, tensor_mask


def predict_mask(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Predict pixel manipulation probabilities from 7-channel input.

    Args:
        model: Trained U-Net model.
        x: Input tensor of shape (B, 7, 384, 384) or (7, 384, 384).

    Returns:
        np.ndarray: Probability array of shape (B, 1, 384, 384) or (384, 384).
    """
    model.eval()
    squeeze_needed = False
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze_needed = True

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)

    arr = probs.cpu().numpy()
    if squeeze_needed:
        return arr[0, 0]
    return arr


def mask_metrics(
    prob: np.ndarray,
    gt: np.ndarray,
    thr: float = 0.5,
) -> Tuple[float, float]:
    """Compute pixel-level Intersection-over-Union (IoU) and F1 score.

    Args:
        prob: Predicted tampering probabilities in [0, 1].
        gt: Ground-truth binary mask (0 or 1).
        thr: Binarization threshold (default 0.5).

    Returns:
        tuple: (iou, f1)
    """
    pred_bin = (prob >= thr).astype(np.uint8)
    gt_bin = (gt > 0).astype(np.uint8)

    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    union = int(np.logical_or(pred_bin, gt_bin).sum())
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())

    if union == 0:
        # Both ground truth and prediction are completely empty
        return 1.0, 1.0

    iou = float(intersection) / float(union) if union > 0 else 0.0
    f1 = float(2 * intersection) / float(pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 0.0
    return iou, f1


def image_level_score(prob: np.ndarray) -> float:
    """Compute image-level manipulation score as maximum pixel tampering probability.

    Args:
        prob: Predicted tampering probability heatmap.

    Returns:
        float: Maximum probability in [0, 1].
    """
    return float(np.max(prob))


def train_unet(
    cfg: Dict[str, Any],
    contract_csv: Optional[str | Path] = None,
    smoke: bool = False,
    epochs: Optional[int] = None,
    augment: str = "none",
) -> Dict[str, Any]:
    """Train 7-channel U-Net segmentation model.

    Args:
        cfg: Configuration dictionary.
        contract_csv: Path to contract CSV with forgeries.
        smoke: If True, run lightweight smoke training.
        epochs: Number of training epochs (defaults to cfg).
        augment: Augmentation policy.

    Returns:
        dict: Training summary and validation metrics.
    """
    dev = get_device("auto")
    seed_everything(cfg["seeds"]["global_seed"])

    csv_path = Path(contract_csv) if contract_csv is not None else Path("data/demo/forgery/forgery_contract.csv")
    if not csv_path.exists():
        from ng.forge import build_forgery_set
        demo_csv = cfg["paths"]["demo_csv"]
        csv_path = build_forgery_set(demo_csv, "data/demo/forgery", n_edit=30, n_clean=30)
        csv_path = Path("data/demo/forgery/forgery_contract.csv")

    n_epochs = 1 if smoke else (epochs if epochs is not None else cfg["training"]["epochs"])
    batch_size = 4 if smoke else cfg["training"]["batch_size"]

    train_ds = ForgeDataset(csv_path, split="train", augment=augment, size=cfg["image"]["unet_size"])
    val_ds = ForgeDataset(csv_path, split="val", augment="none", size=cfg["image"]["unet_size"])

    # Fallback to train dataset if val is empty
    if len(val_ds) == 0:
        val_ds = train_ds

    if smoke:
        # Limit to 8 samples in smoke mode
        train_ds.df = train_ds.df.head(8).reset_index(drop=True)
        val_ds.df = val_ds.df.head(4).reset_index(drop=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    unet_weights = None if (smoke or os.environ.get("NG_OFFLINE", "0") == "1") else None
    model = build_unet(in_channels=7, encoder="resnet34", weights=unet_weights)
    model.to(dev)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))

    best_val_iou = -1.0
    weights_dir = Path(cfg["paths"]["weights_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_weight_path = weights_dir / "unet_best.pt"

    history = []

    print(f"Training U-Net for {n_epochs} epochs on {len(train_ds)} samples (device={dev})...")
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(1, len(train_loader))

        # Validation
        model.eval()
        val_ious = []
        val_f1s = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(dev), y.to(dev)
                probs = torch.sigmoid(model(x)).cpu().numpy()
                gts = y.cpu().numpy()
                for b in range(len(probs)):
                    iou, f1 = mask_metrics(probs[b, 0], gts[b, 0], thr=0.5)
                    val_ious.append(iou)
                    val_f1s.append(f1)

        mean_iou = float(np.mean(val_ious)) if val_ious else 0.0
        mean_f1 = float(np.mean(val_f1s)) if val_f1s else 0.0

        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            torch.save(model.state_dict(), best_weight_path)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_iou": mean_iou,
            "val_f1": mean_f1,
        })
        print(f"Epoch {epoch}/{n_epochs} - Loss: {train_loss:.4f} - Val IoU: {mean_iou:.4f} - Val F1: {mean_f1:.4f}")

    metrics_dir = Path("runs/unet_smoke") if smoke else Path("runs/unet")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = metrics_dir / "metrics.json"

    result = {
        "smoke": smoke,
        "epochs": n_epochs,
        "best_val_iou": best_val_iou,
        "history": history,
    }
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Training metrics written to {metrics_file}")
    return result
