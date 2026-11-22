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

    # Strictly separate Development set (70% Train + 15% Val = 10,200) from Held-Out Test Set (15% = 1,800)
    dev_mask = (splits != "test")
    test_mask = (splits == "test")

    X_dev = X[dev_mask]
    label6_dev = label6[dev_mask]
    label2_dev = label2[dev_mask]

    X_test = X[test_mask]
    label6_test = label6[test_mask]
    label2_test = label2[test_mask]

    n_dev = len(X_dev)
    n_test = len(X_test)
    print(f"Loaded dataset: Total={len(X)}, Dev={n_dev} (8,400 Train + 1,800 Val), Held-Out Test={n_test}")

    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_logits6 = np.zeros((n_dev, 6), dtype=np.float32)
    oof_logits2 = np.zeros((n_dev, 2), dtype=np.float32)
    fold_f1_scores: List[float] = []

    best_single_f1 = -1.0
    best_single_fold_ckpt = None
    all_fold_models: List[MLPHead] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_dev, label6_dev)):
        print(f"\n--- Training Fold {fold + 1}/{n_splits} on Dev Set (Train: {len(train_idx)}, Val: {len(val_idx)}) ---", flush=True)
        
        # Prepare tensors strictly from development split
        x_tr, y6_tr, y2_tr = torch.from_numpy(X_dev[train_idx]), torch.from_numpy(label6_dev[train_idx]), torch.from_numpy(label2_dev[train_idx])
        x_va, y6_va, y2_va = torch.from_numpy(X_dev[val_idx]), torch.from_numpy(label6_dev[val_idx]), torch.from_numpy(label2_dev[val_idx])

        # Initialize MLPHead with mild dropout for regularization
        model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.35).to(device)
        
        # Class weights for loss
        w6 = torch.tensor(compute_class_weights(label6_dev[train_idx], n_classes=6), dtype=torch.float32, device=device)
        w2 = torch.tensor(compute_class_weights(label2_dev[train_idx], n_classes=2), dtype=torch.float32, device=device)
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

            # Validation step on fold validation slice
            model.eval()
            with torch.no_grad():
                val_out6, val_out2 = model(x_va.to(device))
                preds6 = val_out6.argmax(dim=-1).cpu().numpy()
                val_f1 = float(f1_score(label6_dev[val_idx], preds6, average="macro", zero_division=0))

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

        # Load best weights into model for ensembling
        fold_eval_model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.35).to(device)
        fold_eval_model.load_state_dict(best_fold_state)
        fold_eval_model.eval()
        all_fold_models.append(fold_eval_model)

        if best_val_f1 > best_single_f1:
            best_single_f1 = best_val_f1
            best_single_fold_ckpt = best_fold_state

    # Save best single fold as canonical head_mlp.pt for backwards compatibility
    if best_single_fold_ckpt is not None:
        torch.save(best_single_fold_ckpt, weights_dir / "head_mlp.pt")
        print(f"\n--> Updated canonical weights/head_mlp.pt with best fold weights ({best_single_f1 * 100:.2f}%)", flush=True)

    # Compute overall Out-Of-Fold (OOF) Metrics across the 10,200 development set
    oof_preds6 = np.argmax(oof_logits6, axis=-1)
    overall_oof_f1 = float(f1_score(label6_dev, oof_preds6, average="macro", zero_division=0))
    overall_oof_acc = float(accuracy_score(label6_dev, oof_preds6))
    
    # OOF 2-way AUROC on dev set
    oof_probs2 = np.exp(oof_logits2) / np.sum(np.exp(oof_logits2), axis=1, keepdims=True)
    overall_oof_auroc = float(roc_auc_score(label2_dev, oof_probs2[:, 1]))

    # Now evaluate on the STRICTLY UNTOUCHED 1,800 Held-Out Test Set
    x_test_t = torch.from_numpy(X_test).to(device)
    
    # 1. Best single fold model on test set
    best_model = MLPHead(in_dim=262, hidden=(512, 256, 128), n6=6, n2=2, dropout=0.35).to(device)
    best_model.load_state_dict(best_single_fold_ckpt)
    best_model.eval()
    with torch.no_grad():
        test_out6, test_out2 = best_model(x_test_t)
        single_test_preds6 = test_out6.argmax(dim=-1).cpu().numpy()
        single_test_f1 = float(f1_score(label6_test, single_test_preds6, average="macro", zero_division=0))
        single_test_acc = float(accuracy_score(label6_test, single_test_preds6))

    # 2. 5-Fold Soft-Voting Ensemble on test set
    ensemble_probs6_list = []
    ensemble_probs2_list = []
    with torch.no_grad():
        for m in all_fold_models:
            o6, o2 = m(x_test_t)
            ensemble_probs6_list.append(F.softmax(o6, dim=-1).cpu().numpy())
            ensemble_probs2_list.append(F.softmax(o2, dim=-1).cpu().numpy())

    avg_probs6 = np.mean(ensemble_probs6_list, axis=0)
    avg_probs2 = np.mean(ensemble_probs2_list, axis=0)
    ensem_test_preds6 = np.argmax(avg_probs6, axis=-1)
    ensem_test_f1 = float(f1_score(label6_test, ensem_test_preds6, average="macro", zero_division=0))
    ensem_test_acc = float(accuracy_score(label6_test, ensem_test_preds6))
    ensem_test_auroc = float(roc_auc_score(label2_test, avg_probs2[:, 1]))
    ensem_test_preds2 = np.argmax(avg_probs2, axis=-1)
    ensem_test_2way_f1 = float(f1_score(label2_test, ensem_test_preds2, average="macro", zero_division=0))

    print("\n" + "=" * 70)
    print("      STRATIFIED 5-FOLD CV ON DEV SET (10,200 SAMPLES: 8,160 / 2,040)")
    print("=" * 70)
    for i, s in enumerate(fold_f1_scores):
        print(f"  Fold {i + 1} Val Macro-F1: {s * 100:.2f}%")
    print(f"  Mean Fold Macro-F1:   {np.mean(fold_f1_scores) * 100:.2f}% (+/- {np.std(fold_f1_scores) * 100:.2f}%)")
    print(f"  Dev Set OOF Macro-F1: {overall_oof_f1 * 100:.2f}%")
    print(f"  Dev Set OOF Accuracy: {overall_oof_acc * 100:.2f}%")
    print(f"  Dev Set OOF AUROC:    {overall_oof_auroc * 100:.2f}%")
    print("=" * 70)
    print("      HELD-OUT UNSEEN TEST EVALUATION (1,800 STRICTLY LOCKED SAMPLES)")
    print("=" * 70)
    print(f"  Best Single Fold Test Macro-F1:   {single_test_f1 * 100:.2f}% (Accuracy: {single_test_acc * 100:.2f}%)")
    print(f"  5-Fold Ensemble Test Macro-F1:    {ensem_test_f1 * 100:.2f}% (Accuracy: {ensem_test_acc * 100:.2f}%)")
    print(f"  5-Fold Ensemble Test 2-Way F1:    {ensem_test_2way_f1 * 100:.2f}%")
    print(f"  5-Fold Ensemble Test 2-Way AUROC: {ensem_test_auroc * 100:.2f}%")
    print("=" * 70)

    return {
        "mean_fold_f1": float(np.mean(fold_f1_scores)),
        "oof_macro_f1": overall_oof_f1,
        "oof_accuracy": overall_oof_acc,
        "oof_auroc": overall_oof_auroc,
        "test_ensemble_6way_f1": ensem_test_f1,
        "test_ensemble_2way_f1": ensem_test_2way_f1,
        "test_ensemble_auroc": ensem_test_auroc,
    }


if __name__ == "__main__":
    run_kfold_training()
