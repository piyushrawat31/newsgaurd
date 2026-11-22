"""5-Fold Stratified Cross-Validation and Ensembling for NewsGuard Multimodal Heads."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ng.config import load_config
from ng.fusion import MLPHead, ConsistencyHead
from ng.utils import get_device, seed_everything


def compute_class_weights(labels: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Compute balanced class weights for imbalanced label distributions."""
    counts = np.bincount(labels, minlength=n_classes)
    total = len(labels)
    weights = np.ones(n_classes, dtype=np.float32)
    for c in range(n_classes):
        if counts[c] > 0:
            weights[c] = total / (n_classes * counts[c])
    weights /= np.mean(weights)
    return weights


def run_kfold_training(
    n_splits: int = 5,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict[str, float]:
    """Execute Stratified 5-Fold Cross-Validation on cached 262-D multimodal features."""
    seed_everything(seed)
    device = get_device("auto")
    print(f"--> Running {n_splits}-Fold Cross-Validation on device: {device}")

    cache_path = Path("data/cache/cached_features.npz")
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cache: {cache_path}")

    with np.load(cache_path, allow_pickle=True) as data:
        img_pca = data["image_pca"].astype(np.float32)       # (N, 128)
        txt_tfidf = data["text_tfidf"].astype(np.float32)    # (N, 128)
        f_stats = data["forensic_stats"].astype(np.float32)  # (N, 6)
        label6 = data["label6"].astype(np.int64)             # (N,)
        label2 = data["label2"].astype(np.int64)             # (N,)
        splits = data["splits"]                              # (N,)
        resnet_vecs = data["vecs"].astype(np.float32)        # (N, 2048)
        text_cls = data["text_cls"].astype(np.float32)       # (N, 768)

    # Construct the canonical 262-D multimodal feature vector
    X = np.concatenate([img_pca, txt_tfidf, f_stats], axis=1)  # (N, 262)
    n_samples = len(X)
    print(f"Loaded dataset: X={X.shape}, label6={label6.shape}, label2={label2.shape}")

    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_logits6 = np.zeros((n_samples, 6), dtype=np.float32)
    oof_logits2 = np.zeros((n_samples, 2), dtype=np.float32)
    fold_f1_scores: List[float] = []

    best_single_f1 = -1.0
    best_single_fold_ckpt = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, label6)):
        print(f"\n--- Training Fold {fold + 1}/{n_splits} (Train: {len(train_idx)}, Val: {len(val_idx)}) ---", flush=True)
        
        # Prepare tensors
        x_tr, y6_tr, y2_tr = torch.from_numpy(X[train_idx]), torch.from_numpy(label6[train_idx]), torch.from_numpy(label2[train_idx])
        x_va, y6_va, y2_va = torch.from_numpy(X[val_idx]), torch.from_numpy(label6[val_idx]), torch.from_numpy(label2[val_idx])

        # Initialize MLPHead with mild dropout for regularization
        model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.35).to(device)
        
        # Class weights for loss
        w6 = torch.tensor(compute_class_weights(label6[train_idx], n_classes=6), dtype=torch.float32, device=device)
        w2 = torch.tensor(compute_class_weights(label2[train_idx], n_classes=2), dtype=torch.float32, device=device)
        crit6 = nn.CrossEntropyLoss(weight=w6)
        crit2 = nn.CrossEntropyLoss(weight=w2)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        train_ds = TensorDataset(x_tr, y6_tr, y2_tr)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        best_val_f1 = -1.0
        best_fold_state = None

        for ep in range(epochs):
            model.train()
            for xb, y6b, y2b in train_loader:
                # Add light feature jittering during training for robustness against memorization
                noise = torch.randn_like(xb) * 0.015
                xb_jittered = (xb + noise).to(device)
                y6b, y2b = y6b.to(device), y2b.to(device)

                optimizer.zero_grad()
                out6, out2 = model(xb_jittered)
                loss = crit6(out6, y6b) + 0.5 * crit2(out2, y2b)
                loss.backward()
                optimizer.step()

            scheduler.step()

            # Validation step
            model.eval()
            with torch.no_grad():
                val_out6, val_out2 = model(x_va.to(device))
                preds6 = val_out6.argmax(dim=-1).cpu().numpy()
                val_f1 = float(f1_score(label6[val_idx], preds6, average="macro", zero_division=0))

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_fold_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    oof_logits6[val_idx] = val_out6.cpu().numpy()
                    oof_logits2[val_idx] = val_out2.cpu().numpy()

        fold_f1_scores.append(best_val_f1)
        print(f"Fold {fold + 1} Best Macro-F1: {best_val_f1 * 100:.2f}%", flush=True)

        # Save fold checkpoint
        fold_ckpt_path = weights_dir / f"head_mlp_fold{fold}.pt"
        torch.save(best_fold_state, fold_ckpt_path)
        print(f"Saved: {fold_ckpt_path}", flush=True)

        if best_val_f1 > best_single_f1:
            best_single_f1 = best_val_f1
            best_single_fold_ckpt = best_fold_state

    # Save best single fold as canonical head_mlp.pt for backwards compatibility
    if best_single_fold_ckpt is not None:
        torch.save(best_single_fold_ckpt, weights_dir / "head_mlp.pt")
        print(f"\n--> Updated canonical weights/head_mlp.pt with best fold weights ({best_single_f1 * 100:.2f}%)", flush=True)

    # Compute overall Out-Of-Fold (OOF) Metrics
    oof_preds6 = np.argmax(oof_logits6, axis=-1)
    overall_oof_f1 = float(f1_score(label6, oof_preds6, average="macro", zero_division=0))
    overall_oof_acc = float(accuracy_score(label6, oof_preds6))
    
    # OOF 2-way AUROC
    oof_probs2 = np.exp(oof_logits2) / np.sum(np.exp(oof_logits2), axis=1, keepdims=True)
    overall_oof_auroc = float(roc_auc_score(label2, oof_probs2[:, 1]))

    print("\n" + "=" * 65)
    print("      STRATIFIED 5-FOLD CROSS-VALIDATION SUMMARY (OOF)")
    print("=" * 65)
    for i, s in enumerate(fold_f1_scores):
        print(f"  Fold {i + 1} Val Macro-F1: {s * 100:.2f}%")
    print(f"  Mean Fold Macro-F1:   {np.mean(fold_f1_scores) * 100:.2f}% (+/- {np.std(fold_f1_scores) * 100:.2f}%)")
    print(f"  Overall OOF Macro-F1: {overall_oof_f1 * 100:.2f}%")
    print(f"  Overall OOF Accuracy: {overall_oof_acc * 100:.2f}%")
    print(f"  Overall OOF AUROC:    {overall_oof_auroc * 100:.2f}%")
    print("=" * 65)

    return {
        "mean_fold_f1": float(np.mean(fold_f1_scores)),
        "oof_macro_f1": overall_oof_f1,
        "oof_accuracy": overall_oof_acc,
        "oof_auroc": overall_oof_auroc,
    }


if __name__ == "__main__":
    run_kfold_training()
