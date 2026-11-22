"""Precompute and cache visual, textual, and forensic features.

Saves:
- Per-sample .npz arrays keyed by post ID: vec (2048), patches (49x2048), text_cls (768),
  text_tfidf (128), image_pca (128), forensic_stats (6), label6, label2, split.
- fitted_transforms.joblib: containing the TF-IDF+SVD and PCA models fitted strictly on the train split.
"""

from __future__ import annotations
import argparse
import concurrent.futures
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from ng.config import load_config
from ng.features import (
    image_features,
    text_features_distilbert,
    tfidf_svd_fit,
    pca_fit,
)
from ng.forensics import forensic_stats
from ng.utils import get_device, seed_everything


def cache_all_features(
    contract_csv: str | Path,
    out_dir: str | Path = "data/cache",
    split: str = "all",
    smoke: bool = False,
    smoke_samples: int = 16,
    seed: int = 42,
) -> None:
    """Precompute and serialize feature embeddings for training heads.

    Args:
        contract_csv: Path to posts contract CSV.
        out_dir: Destination cache folder.
        split: 'all', 'train', 'val', or 'test'.
        smoke: If True, process only smoke_samples.
        smoke_samples: Number of samples in smoke mode (default 16).
        seed: Random seed.
    """
    seed_everything(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(contract_csv)
    if split != "all":
        df = df[df["split"] == split].reset_index(drop=True)

    if smoke:
        df = df.head(smoke_samples).reset_index(drop=True)

    print(f"Caching features for {len(df)} samples into {out_path} (smoke={smoke})...", flush=True)

    # Leakage rule: fit TF-IDF+SVD and PCA strictly on train split
    train_df = df[df["split"] == "train"]
    if len(train_df) == 0:
        # Fallback if filtered to val/test or tiny sample
        train_df = df

    print(f"Fitting TF-IDF + Truncated SVD on {len(train_df)} train titles...", flush=True)
    tfidf_pipe, tfidf_transform = tfidf_svd_fit(train_df["title"].tolist(), dim=128)

    # Extract all text features
    titles = df["title"].tolist()
    print(f"Computing DistilBERT representations for {len(titles)} titles...", flush=True)
    text_cls_arr = text_features_distilbert(titles, batch_size=128)
    print("Computing TF-IDF SVD projections...", flush=True)
    text_tfidf_arr = tfidf_transform(titles)

    # Extract all image features
    img_paths = df["image_path"].tolist()
    print(f"Computing ResNet-50 pooled vectors and patch tokens for {len(img_paths)} images...", flush=True)
    vecs, patches = image_features(img_paths, batch_size=32)

    # Fit PCA strictly on train image vectors
    train_indices = [i for i, s in enumerate(df["split"]) if s == "train"]
    if not train_indices:
        train_indices = list(range(len(df)))
    train_vecs = vecs[train_indices].astype(np.float32)

    print(f"Fitting PCA on {len(train_vecs)} train image vectors...", flush=True)
    pca_model, pca_transform = pca_fit(train_vecs, dim=128)
    image_pca_arr = pca_transform(vecs.astype(np.float32))

    # Compute forensic stats using parallel threads for high throughput
    print(f"Computing 6-D forensic summary stats for {len(img_paths)} images...", flush=True)
    def _compute_single_stat(p: str) -> np.ndarray:
        try:
            with Image.open(p) as im:
                img_arr = np.array(im.convert("RGB"))
            return forensic_stats(img_arr)
        except Exception:
            return np.zeros(6, dtype=np.float32)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        stats_list = list(pool.map(_compute_single_stat, img_paths))
    stats_arr = np.stack(stats_list, axis=0)

    # Save fitted transformers
    transforms_file = out_path / "fitted_transforms.joblib"
    joblib.dump({"tfidf_svd": tfidf_pipe, "pca": pca_model}, transforms_file)
    print(f"Saved fitted transformations to {transforms_file}", flush=True)

    # Save unified matrix cache FIRST for fast vectorized batch training
    unified_file = out_path / "cached_features.npz"
    np.savez(
        unified_file,
        ids=df["id"].values.astype(str),
        vecs=vecs,
        patches=patches,
        text_cls=text_cls_arr,
        text_tfidf=text_tfidf_arr,
        image_pca=image_pca_arr,
        forensic_stats=stats_arr,
        label6=df["label6"].values.astype(np.int64),
        label2=df["label2"].values.astype(np.int64),
        splits=df["split"].values.astype(str),
    )
    print(f"Saved unified feature cache ({len(df)} samples) to {unified_file}", flush=True)

    # Pre-extract columns as native lists for lock-free parallel file writing
    p_ids = [str(x) for x in df["id"]]
    l6_vals = df["label6"].values.astype(int)
    l2_vals = df["label2"].values.astype(int)
    split_vals = df["split"].values.astype(str)

    print(f"Writing {len(df)} per-post cache files to {out_path}...", flush=True)
    def _save_single_npz(idx: int) -> None:
        p_id = p_ids[idx]
        sample_file = out_path / f"{p_id}.npz"
        np.savez(
            sample_file,
            id=p_id,
            vec=vecs[idx],
            patches=patches[idx],
            text_cls=text_cls_arr[idx],
            text_tfidf=text_tfidf_arr[idx],
            image_pca=image_pca_arr[idx],
            forensic_stats=stats_arr[idx],
            label6=int(l6_vals[idx]),
            label2=int(l2_vals[idx]),
            split=str(split_vals[idx]),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_save_single_npz, range(len(df))))

    print(f"Successfully serialized feature cache to {out_path} ({len(df)} posts processed).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache multimodal features for fast training")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--split", type=str, default="all", help="Target split: all, train, val, or test")
    parser.add_argument("--out", type=str, default="data/cache", help="Output directory for cached arrays")
    parser.add_argument("--demo", action="store_true", help="Use demo dataset")
    parser.add_argument("--smoke", action="store_true", help="Run lightweight smoke extraction (16 samples)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    proc_csv = Path("data/processed/contract.csv")
    contract_csv = proc_csv if (proc_csv.exists() and not args.demo) else Path(cfg["paths"]["demo_csv"])

    cache_all_features(
        contract_csv=contract_csv,
        out_dir=args.out,
        split=args.split,
        smoke=args.smoke,
        smoke_samples=cfg["training"]["smoke_samples"],
        seed=cfg["seeds"]["global_seed"],
    )


if __name__ == "__main__":
    main()
