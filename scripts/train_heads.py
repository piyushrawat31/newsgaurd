"""Train credibility head, consistency head, and cross-attention transformer."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ng.config import load_config
from ng.fusion import ConsistencyHead, CrossFusion, MLPHead
from ng.nnfund import (
    Linear as NPLinear,
    ReLU as NPReLU,
    Dropout as NPDropout,
    SoftmaxCrossEntropy as NPSoftmaxCrossEntropy,
    Sequential as NPSequential,
    MomentumSGD as NPMomentumSGD,
    build_numpy_baseline,
)
from ng.utils import get_device, seed_everything


def load_cached_data(cache_file: Path | str) -> Dict[str, np.ndarray]:
    """Load cached features dictionary with allow_pickle=True."""
    with np.load(cache_file, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def compute_class_weights(labels: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Compute balanced class weights for imbalanced label distributions."""
    counts = np.bincount(labels, minlength=n_classes)
    total = len(labels)
    weights = np.ones(n_classes, dtype=np.float32)
    for c in range(n_classes):
        if counts[c] > 0:
            weights[c] = total / (n_classes * counts[c])
    # Normalize weights so mean is 1.0
    weights /= np.mean(weights)
    return weights


def train_numpy_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 0.01,
    seed: int = 42,
) -> Tuple[NPSequential, float, float]:
    """Train from-scratch NumPy MLP baseline on 262-D features."""
    rng = np.random.RandomState(seed)
    model = build_numpy_baseline(in_dim=x_train.shape[1], hidden=(256, 128, 64), n_classes=6, dropout=0.3, rng=rng)
    criterion = NPSoftmaxCrossEntropy()
    optimizer = NPMomentumSGD(model.params, lr=lr, momentum=0.9, weight_decay=1e-4)

    weights = compute_class_weights(y_train, n_classes=6)
    n_samples = x_train.shape[0]

    best_f1 = 0.0
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        indices = rng.permutation(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i : i + batch_size]
            xb, yb = x_train[batch_idx], y_train[batch_idx]

            logits = model.forward(xb)
            loss = criterion.forward(logits, yb, class_weights=weights)
            grad_logits = criterion.backward()
            model.backward(grad_logits)
            optimizer.step(model.grads)
            model.zero_grad()

        # Validation evaluation
        model.eval()
        val_logits = model.forward(x_val)
        val_preds = np.argmax(val_logits, axis=-1)
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        if val_f1 > best_f1:
            best_f1 = val_f1

    # Measure latency on 100 forward passes of single sample
    model.eval()
    sample = x_val[:1]
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model.forward(sample)
    latency_ms = (time.perf_counter() - t0) * 10.0  # ms per sample

    return model, best_f1, latency_ms


def train_pytorch_mlp(
    x_train: torch.Tensor,
    y6_train: torch.Tensor,
    y2_train: torch.Tensor,
    x_val: torch.Tensor,
    y6_val: torch.Tensor,
    y2_val: torch.Tensor,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> Tuple[MLPHead, float, float]:
    """Train PyTorch MLPHead with dual 6-way and 2-way outputs."""
    dev = device or torch.device("cpu")
    model = MLPHead(in_dim=x_train.shape[1], hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3).to(dev)

    w6 = torch.tensor(compute_class_weights(y6_train.numpy(), n_classes=6), dtype=torch.float32, device=dev)
    w2 = torch.tensor(compute_class_weights(y2_train.numpy(), n_classes=2), dtype=torch.float32, device=dev)
    crit6 = nn.CrossEntropyLoss(weight=w6)
    crit2 = nn.CrossEntropyLoss(weight=w2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    train_dataset = TensorDataset(x_train, y6_train, y2_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    best_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        for xb, y6b, y2b in train_loader:
            xb, y6b, y2b = xb.to(dev), y6b.to(dev), y2b.to(dev)
            optimizer.zero_grad()
            out6, out2 = model(xb)
            loss = crit6(out6, y6b) + 0.5 * crit2(out2, y2b)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out6, _ = model(x_val.to(dev))
            val_preds = val_out6.argmax(dim=-1).cpu().numpy()
            val_f1 = float(f1_score(y6_val.numpy(), val_preds, average="macro", zero_division=0))
            if val_f1 > best_f1:
                best_f1 = val_f1

    # Measure per-sample latency
    model.eval()
    sample = x_val[:1].to(dev)
    with torch.no_grad():
        for _ in range(10):  # warmup
            _ = model(sample)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(sample)
        latency_ms = (time.perf_counter() - t0) * 10.0

    return model, best_f1, latency_ms


def train_consistency_head(
    img_train: torch.Tensor,
    txt_train: torch.Tensor,
    y_ooc_train: torch.Tensor,
    img_val: torch.Tensor,
    txt_val: torch.Tensor,
    y_ooc_val: torch.Tensor,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> Tuple[ConsistencyHead, float, float]:
    """Train out-of-context ConsistencyHead on matched (0) vs swapped (1) pairs."""
    dev = device or torch.device("cpu")
    model = ConsistencyHead(d_in_img=img_train.shape[1], d_in_txt=txt_train.shape[1], d=256).to(dev)

    w_ooc = torch.tensor(compute_class_weights(y_ooc_train.numpy(), n_classes=2), dtype=torch.float32, device=dev)
    criterion = nn.CrossEntropyLoss(weight=w_ooc)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dataset = TensorDataset(img_train, txt_train, y_ooc_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        for ib, tb, yb in loader:
            ib, tb, yb = ib.to(dev), tb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits_ooc, _ = model(ib, tb)
            loss = criterion(logits_ooc, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(img_val.to(dev), txt_val.to(dev))
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
            val_f1 = float(f1_score(y_ooc_val.numpy(), val_preds, average="macro", zero_division=0))
            if val_f1 > best_f1:
                best_f1 = val_f1

    # Measure latency
    model.eval()
    s_img, s_txt = img_val[:1].to(dev), txt_val[:1].to(dev)
    with torch.no_grad():
        for _ in range(10):
            _ = model(s_img, s_txt)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(s_img, s_txt)
        latency_ms = (time.perf_counter() - t0) * 10.0

    return model, best_f1, latency_ms


def train_cross_fusion(
    txt_train: torch.Tensor,
    patches_train: torch.Tensor,
    y6_train: torch.Tensor,
    y2_train: torch.Tensor,
    txt_val: torch.Tensor,
    patches_val: torch.Tensor,
    y6_val: torch.Tensor,
    y2_val: torch.Tensor,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Tuple[CrossFusion, float, float]:
    """Train CrossFusion transformer block."""
    dev = device or torch.device("cpu")
    model = CrossFusion(d=256, heads=4, layers=2, n6=6, d_txt=txt_train.shape[1], d_img=patches_train.shape[2]).to(dev)

    w6 = torch.tensor(compute_class_weights(y6_train.numpy(), n_classes=6), dtype=torch.float32, device=dev)
    w2 = torch.tensor(compute_class_weights(y2_train.numpy(), n_classes=2), dtype=torch.float32, device=dev)
    crit6 = nn.CrossEntropyLoss(weight=w6)
    crit2 = nn.CrossEntropyLoss(weight=w2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    dataset = TensorDataset(txt_train, patches_train, y6_train, y2_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_f1 = 0.0

    for epoch in range(epochs):
        model.train()
        for tb, pb, y6b, y2b in loader:
            tb, pb, y6b, y2b = tb.to(dev), pb.to(dev), y6b.to(dev), y2b.to(dev)
            optimizer.zero_grad()
            out6, out_ooc, _ = model(tb, pb)
            loss = crit6(out6, y6b) + 0.5 * crit2(out_ooc, y2b)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out6, _, _ = model(txt_val.to(dev), patches_val.to(dev))
            val_preds = val_out6.argmax(dim=-1).cpu().numpy()
            val_f1 = float(f1_score(y6_val.numpy(), val_preds, average="macro", zero_division=0))
            if val_f1 > best_f1:
                best_f1 = val_f1

    # Measure latency
    model.eval()
    s_txt = txt_val[:1].to(dev)
    s_patch = patches_val[:1].to(dev)
    with torch.no_grad():
        for _ in range(10):
            _ = model(s_txt, s_patch)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(s_txt, s_patch)
        latency_ms = (time.perf_counter() - t0) * 10.0

    return model, best_f1, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train credibility, consistency, and cross-attention heads")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--head", type=str, default="mlp", choices=["mlp", "consistency", "cross", "numpy_mlp", "all"], help="Head type")
    parser.add_argument("--cache", type=str, default="data/cache/cached_features.npz", help="Path to cached_features.npz")
    parser.add_argument("--smoke", action="store_true", help="Run quick lightweight smoke training")
    parser.add_argument("--compare", action="store_true", help="Compare all four heads and save fusion_comparison.csv")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seeds"]["global_seed"]
    seed_everything(seed)
    device = get_device(cfg["model"]["device"])

    cache_path = Path(args.cache)
    if not cache_path.exists():
        print(f"Cache file {cache_path} not found. Generating demo feature cache...")
        from scripts.cache_features import cache_all_features
        cache_all_features(
            contract_csv=cfg["paths"]["demo_csv"],
            out_dir=cache_path.parent,
            smoke=args.smoke,
            smoke_samples=cfg["training"]["smoke_samples"],
            seed=seed,
        )

    data = load_cached_data(cache_path)
    splits = data["splits"]

    # In smoke mode or tiny cache, partition indices if split is all train
    train_idx = np.where(splits == "train")[0]
    val_idx = np.where(splits == "val")[0]
    test_idx = np.where(splits == "test")[0]

    if len(val_idx) == 0:
        # If no explicit val split in small sample, partition 70/30
        n_tot = len(splits)
        n_train = max(1, int(0.7 * n_tot))
        train_idx = np.arange(n_train)
        val_idx = np.arange(n_train, n_tot) if n_tot > n_train else train_idx

    # Assemble feature sets
    # 262-D: image_pca (128) + text_tfidf (128) + forensic_stats (6)
    feat_262 = np.hstack([data["image_pca"], data["text_tfidf"], data["forensic_stats"]]).astype(np.float32)
    # 2822-D: vecs (2048) + text_cls (768) + forensic_stats (6)
    feat_2822 = np.hstack([data["vecs"].astype(np.float32), data["text_cls"], data["forensic_stats"]]).astype(np.float32)

    y6 = data["label6"].astype(np.int64)
    y2 = data["label2"].astype(np.int64)

    weights_dir = Path(cfg["paths"]["weights_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)

    epochs = args.epochs or (cfg["training"]["smoke_epochs"] if args.smoke else cfg["training"]["epochs"])

    if args.compare:
        print("=== Running Fusion Head Benchmark Comparison ===")
        results = []

        # 1. NumPy baseline MLP on TF-IDF features
        print("\n[1/4] Training NumPy MLP baseline (262-D)...")
        np_model, np_f1, np_lat = train_numpy_mlp(
            feat_262[train_idx], y6[train_idx], feat_262[val_idx], y6[val_idx], epochs=max(epochs, 10), seed=seed
        )
        results.append({"model": "NumPy MLP (TF-IDF)", "macro_f1": np_f1, "latency_ms": np_lat})

        # 2. PyTorch MLP on TF-IDF features
        print("\n[2/4] Training PyTorch MLP on TF-IDF features (262-D)...")
        pt_tfidf_model, pt_tfidf_f1, pt_tfidf_lat = train_pytorch_mlp(
            torch.from_numpy(feat_262[train_idx]),
            torch.from_numpy(y6[train_idx]),
            torch.from_numpy(y2[train_idx]),
            torch.from_numpy(feat_262[val_idx]),
            torch.from_numpy(y6[val_idx]),
            torch.from_numpy(y2[val_idx]),
            epochs=epochs,
            device=device,
        )
        results.append({"model": "PyTorch MLP (TF-IDF)", "macro_f1": pt_tfidf_f1, "latency_ms": pt_tfidf_lat})

        # 3. PyTorch MLP on DistilBERT features
        print("\n[3/4] Training PyTorch MLP on DistilBERT features (2822-D)...")
        pt_dbert_model, pt_dbert_f1, pt_dbert_lat = train_pytorch_mlp(
            torch.from_numpy(feat_2822[train_idx]),
            torch.from_numpy(y6[train_idx]),
            torch.from_numpy(y2[train_idx]),
            torch.from_numpy(feat_2822[val_idx]),
            torch.from_numpy(y6[val_idx]),
            torch.from_numpy(y2[val_idx]),
            epochs=epochs,
            device=device,
        )
        results.append({"model": "PyTorch MLP (DistilBERT)", "macro_f1": pt_dbert_f1, "latency_ms": pt_dbert_lat})

        # 4. CrossFusion
        print("\n[4/4] Training CrossFusion transformer...")
        cross_model, cross_f1, cross_lat = train_cross_fusion(
            torch.from_numpy(data["text_cls"][train_idx]),
            torch.from_numpy(data["patches"][train_idx].astype(np.float32)),
            torch.from_numpy(y6[train_idx]),
            torch.from_numpy(y2[train_idx]),
            torch.from_numpy(data["text_cls"][val_idx]),
            torch.from_numpy(data["patches"][val_idx].astype(np.float32)),
            torch.from_numpy(y6[val_idx]),
            torch.from_numpy(y2[val_idx]),
            epochs=epochs,
            device=device,
        )
        results.append({"model": "CrossFusion", "macro_f1": cross_f1, "latency_ms": cross_lat})

        df_res = pd.DataFrame(results)
        csv_path = runs_dir / "fusion_comparison.csv"
        df_res.to_csv(csv_path, index=False)
        print(f"\nSaved comparison to {csv_path}:\n{df_res.to_string(index=False)}")
        return

    # Single head training mode
    # Build contrastive image-text pairs for ConsistencyHead from swapped_pairs.csv
    swapped_path = Path("data/demo/swapped_pairs.csv")
    if swapped_path.exists():
        swap_df = pd.read_csv(swapped_path)
        id_map = {str(pid): i for i, pid in enumerate(data["ids"])}

        def build_pair_tensors(df_subset):
            imgs, txts, oocs = [], [], []
            for _, r in df_subset.iterrows():
                ipid = str(r["image_post_id"])
                tpid = str(r["title_post_id"])
                if ipid in id_map and tpid in id_map:
                    imgs.append(data["vecs"][id_map[ipid]])
                    txts.append(data["text_cls"][id_map[tpid]])
                    oocs.append(1 - int(r["match"]))  # 0 for match, 1 for swapped/ooc
            if not imgs:
                return torch.empty(0, 2048), torch.empty(0, 768), torch.empty(0, dtype=torch.int64)
            return (
                torch.from_numpy(np.stack(imgs).astype(np.float32)),
                torch.from_numpy(np.stack(txts).astype(np.float32)),
                torch.tensor(oocs, dtype=torch.int64),
            )

        c_img_train, c_txt_train, c_y_train = build_pair_tensors(swap_df[swap_df["split"] == "train"])
        c_img_val, c_txt_val, c_y_val = build_pair_tensors(swap_df[swap_df["split"] == "val"])
        if len(c_y_val) == 0:
            c_img_val, c_txt_val, c_y_val = build_pair_tensors(swap_df[swap_df["split"] == "test"])
    else:
        c_img_train = torch.from_numpy(data["vecs"][train_idx].astype(np.float32))
        c_txt_train = torch.from_numpy(data["text_cls"][train_idx])
        c_y_train = torch.from_numpy(y2[train_idx])
        c_img_val = torch.from_numpy(data["vecs"][val_idx].astype(np.float32))
        c_txt_val = torch.from_numpy(data["text_cls"][val_idx])
        c_y_val = torch.from_numpy(y2[val_idx])

    # Single or full head training mode
    if args.head in ("numpy_mlp", "all"):
        print(f"\n--- Training NumPy baseline MLP on {len(train_idx)} samples ---")
        np_model, f1_val, lat = train_numpy_mlp(
            feat_262[train_idx], y6[train_idx], feat_262[val_idx], y6[val_idx], epochs=epochs, seed=seed
        )
        out_ckpt = weights_dir / "baseline_numpy.npz"
        np_model.save(out_ckpt)
        print(f"NumPy MLP trained: Validation Macro-F1 = {f1_val:.4f}, Latency = {lat:.2f} ms")
        print(f"Checkpoint saved to {out_ckpt}")

    if args.head in ("mlp", "all"):
        print(f"\n--- Training PyTorch MLPHead on {len(train_idx)} samples ---")
        lr = args.lr or 1e-3
        model, f1_val, lat = train_pytorch_mlp(
            torch.from_numpy(feat_262[train_idx]),
            torch.from_numpy(y6[train_idx]),
            torch.from_numpy(y2[train_idx]),
            torch.from_numpy(feat_262[val_idx]),
            torch.from_numpy(y6[val_idx]),
            torch.from_numpy(y2[val_idx]),
            epochs=epochs,
            lr=lr,
            device=device,
        )
        out_ckpt = weights_dir / "head_mlp.pt"
        torch.save(model.state_dict(), out_ckpt)
        print(f"PyTorch MLP trained: Validation Macro-F1 = {f1_val:.4f}, Latency = {lat:.2f} ms")
        print(f"Checkpoint saved to {out_ckpt}")

    if args.head in ("consistency", "all"):
        print(f"\n--- Training ConsistencyHead on {len(c_y_train)} contrastive pairs ---")
        lr = args.lr or 1e-3
        model, f1_val, lat = train_consistency_head(
            c_img_train,
            c_txt_train,
            c_y_train,
            c_img_val,
            c_txt_val,
            c_y_val,
            epochs=epochs,
            lr=lr,
            device=device,
        )
        out_ckpt = weights_dir / "head_consistency.pt"
        torch.save(model.state_dict(), out_ckpt)
        print(f"ConsistencyHead trained: Validation Out-of-Context Macro-F1 = {f1_val:.4f}, Latency = {lat:.2f} ms")
        print(f"Checkpoint saved to {out_ckpt}")

    if args.head in ("cross", "all"):
        print(f"\n--- Training CrossFusion on {len(train_idx)} samples ---")
        lr = args.lr or 1e-4
        model, f1_val, lat = train_cross_fusion(
            torch.from_numpy(data["text_cls"][train_idx]),
            torch.from_numpy(data["patches"][train_idx].astype(np.float32)),
            torch.from_numpy(y6[train_idx]),
            torch.from_numpy(y2[train_idx]),
            torch.from_numpy(data["text_cls"][val_idx]),
            torch.from_numpy(data["patches"][val_idx].astype(np.float32)),
            torch.from_numpy(y6[val_idx]),
            torch.from_numpy(y2[val_idx]),
            epochs=epochs,
            lr=lr,
            device=device,
        )
        out_ckpt = weights_dir / "head_cross.pt"
        torch.save(model.state_dict(), out_ckpt)
        print(f"CrossFusion trained: Validation Macro-F1 = {f1_val:.4f}, Latency = {lat:.2f} ms")
        print(f"Checkpoint saved to {out_ckpt}")


if __name__ == "__main__":
    main()
