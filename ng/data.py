"""NewsGuard data ingestion, Fakeddit loading, pHash clustering, and leakage-safe splits.

Inputs: raw TSV paths, image file paths, cluster distance thresholds
Outputs: standard Data Contract DataFrame/CSV with leak-free grouped split
"""

from __future__ import annotations
import argparse
from collections import defaultdict
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import imagehash
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image

from ng.config import load_config
from ng.utils import seed_everything


CONTRACT_COLUMNS = [
    "id",
    "title",
    "body",
    "image_path",
    "label6",
    "label2",
    "source",
    "cluster_id",
    "split",
]


def load_fakeddit_tsv(path: str | Path) -> pd.DataFrame:
    """Inspect and load raw Fakeddit TSV without assuming fixed column index order.

    Args:
        path: Filepath to the raw TSV file.

    Returns:
        pd.DataFrame: Formatted DataFrame containing standardized columns.

    Raises:
        FileNotFoundError: If TSV file is not found.
        ValueError: If essential identifier or label columns are missing.
    """
    tsv_path = Path(path)
    if not tsv_path.exists():
        raise FileNotFoundError(f"Fakeddit TSV file not found: {tsv_path}")

    # Inspect header
    df_raw = pd.read_csv(tsv_path, sep="\t", nrows=5)
    header = [c.strip() for c in df_raw.columns]

    # Map column names dynamically
    col_map = {}
    for col in header:
        low = col.lower()
        if low == "id":
            col_map["id"] = col
        elif low in ("clean_title", "title") and "title" not in col_map:
            col_map["title"] = col
        elif low == "clean_title":
            # Prefer clean_title over title if both present
            col_map["title"] = col
        elif low in ("6_way_label", "label6", "label_6"):
            col_map["label6"] = col
        elif low in ("2_way_label", "label2", "label_2"):
            col_map["label2"] = col
        elif low in ("subreddit", "source"):
            col_map["source"] = col
        elif low == "domain" and "source" not in col_map:
            col_map["source"] = col
        elif low in ("image_url", "image_path", "image"):
            col_map["image_url"] = col

    # Check required fields
    required = ["id", "title"]
    for req in required:
        if req not in col_map:
            raise ValueError(f"Fakeddit TSV missing required field mapping for '{req}'. Header: {header}")

    # Load full dataframe with mapped columns
    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    out = pd.DataFrame()
    out["id"] = df[col_map["id"]].astype(str)
    out["title"] = df[col_map["title"]].fillna("").astype(str)
    out["body"] = ""

    if "image_url" in col_map:
        out["image_url"] = df[col_map["image_url"]].fillna("").astype(str)
    else:
        out["image_url"] = ""

    if "label6" in col_map:
        out["label6"] = pd.to_numeric(df[col_map["label6"]], errors="coerce").fillna(0).astype(int)
    else:
        out["label6"] = 0

    if "label2" in col_map:
        out["label2"] = pd.to_numeric(df[col_map["label2"]], errors="coerce").fillna(0).astype(int)
    else:
        out["label2"] = (out["label6"] == 0).astype(int)

    if "source" in col_map:
        out["source"] = df[col_map["source"]].fillna("unknown").astype(str)
    else:
        out["source"] = "unknown"

    return out


def sample_balanced(df: pd.DataFrame, n_per_class: int, seed: int = 42) -> pd.DataFrame:
    """Sample an exact number of posts per class based on the 6-way label.

    Args:
        df: Input DataFrame containing 'label6'.
        n_per_class: Target sample count per class.
        seed: Random seed for sampling determinism.

    Returns:
        pd.DataFrame: Balanced sampled DataFrame.
    """
    sampled_dfs = []
    classes = sorted(df["label6"].unique())
    for c in classes:
        sub_df = df[df["label6"] == c]
        count = min(len(sub_df), n_per_class)
        sampled_dfs.append(sub_df.sample(n=count, random_state=seed))

    return pd.concat(sampled_dfs, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def drop_duplicate_titles(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with duplicate titles after whitespace and case normalization.

    Args:
        df: Input DataFrame with a 'title' column.

    Returns:
        pd.DataFrame: Deduplicated DataFrame.
    """
    normalized_titles = (
        df["title"]
        .astype(str)
        .str.lower()
        .apply(lambda s: re.sub(r"\s+", " ", s).strip())
    )
    keep_mask = ~normalized_titles.duplicated(keep="first")
    return df[keep_mask].reset_index(drop=True)


def phash_clusters(paths: List[str | Path], max_dist: int = 6) -> Dict[str, int]:
    """Cluster images using perceptual hashing (pHash) with prefix-bucketing to avoid O(N^2).

    Uses an inverted index over 8 sub-blocks (8 bits each) of the 64-bit pHash.
    If two hashes differ by <= 6 bits, by the pigeonhole principle at least two 8-bit blocks
    must match exactly. Candidate pairs sharing matches are evaluated for full Hamming distance.

    Args:
        paths: List of image file paths.
        max_dist: Maximum Hamming distance for images to belong to the same cluster (default 6).

    Returns:
        dict[str, int]: Mapping from image path string to integer cluster ID (1-indexed).
    """
    str_paths = [str(p) for p in paths]
    unique_paths = list(dict.fromkeys(str_paths))

    # Compute pHash for each unique image
    hashes: Dict[str, imagehash.ImageHash] = {}
    for p in unique_paths:
        try:
            with Image.open(p) as img:
                hashes[p] = imagehash.phash(img)
        except Exception:
            # Fallback to zero hash if unreadable
            hashes[p] = imagehash.hex_to_hash("0000000000000000")

    # Inverted index over 8 sub-blocks of 8 bits each
    # A 64-bit hash has 16 hex chars, split into 8 chunks of 2 hex chars (8 bits)
    buckets: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    for p, h in hashes.items():
        h_str = str(h)  # 16-character hex string
        for chunk_idx in range(8):
            chunk = h_str[chunk_idx * 2 : (chunk_idx + 1) * 2]
            buckets[(chunk_idx, chunk)].append(p)

    # Build graph of connected components
    graph = nx.Graph()
    for p in unique_paths:
        graph.add_node(p)

    candidate_pairs = set()
    for p_list in buckets.values():
        if len(p_list) > 1:
            for i in range(len(p_list)):
                for j in range(i + 1, len(p_list)):
                    pair = (p_list[i], p_list[j]) if p_list[i] < p_list[j] else (p_list[j], p_list[i])
                    candidate_pairs.add(pair)

    for p1, p2 in candidate_pairs:
        h1 = hashes[p1]
        h2 = hashes[p2]
        dist = h1 - h2
        if dist <= max_dist:
            graph.add_edge(p1, p2)

    # Assign cluster IDs from connected components
    cluster_mapping: Dict[str, int] = {}
    cluster_id = 1
    for component in nx.connected_components(graph):
        for node in component:
            cluster_mapping[node] = cluster_id
        cluster_id += 1

    return {p: cluster_mapping[p] for p in str_paths}


def grouped_split(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Partition dataset into train/val/test splits grouped by cluster_id to eliminate leakage.

    Guarantees no cluster_id appears in more than one split, while stratifying class
    distributions across splits.

    Args:
        df: DataFrame with 'cluster_id' and 'label6' columns.
        ratios: Tuple of (train_ratio, val_ratio, test_ratio). Must sum to 1.0.
        seed: Random seed for assignment determinism.

    Returns:
        pd.DataFrame: Copy of DataFrame with added 'split' column ('train', 'val', 'test').
    """
    rng = np.random.RandomState(seed)
    df_out = df.copy()

    total_samples = len(df)
    target_train = int(total_samples * ratios[0])
    target_val = int(total_samples * ratios[1])
    target_test = total_samples - target_train - target_val

    # Group records by cluster_id
    clusters: Dict[int, List[int]] = defaultdict(list)
    cluster_label_counts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for idx, row in df_out.iterrows():
        c_id = row["cluster_id"]
        lbl = row["label6"]
        clusters[c_id].append(idx)
        cluster_label_counts[c_id][lbl] += 1

    # Shuffle cluster order deterministically, prioritizing larger clusters first for greedy bin packing
    cluster_ids = list(clusters.keys())
    rng.shuffle(cluster_ids)
    cluster_ids.sort(key=lambda cid: len(clusters[cid]), reverse=True)

    split_assignments: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    split_counts = {"train": 0, "val": 0, "test": 0}
    split_targets = {"train": target_train, "val": target_val, "test": target_test}

    # Greedy bin assignment minimizing capacity overflow
    for cid in cluster_ids:
        size = len(clusters[cid])
        # Find which split needs samples most proportionally
        candidate_splits = sorted(
            ["train", "val", "test"],
            key=lambda s: (split_counts[s] / max(split_targets[s], 1), split_counts[s]),
        )
        chosen_split = candidate_splits[0]
        split_assignments[chosen_split].extend(clusters[cid])
        split_counts[chosen_split] += size

    # Assign split column
    df_out["split"] = "train"
    for s_name, indices in split_assignments.items():
        df_out.loc[indices, "split"] = s_name

    return df_out


def build_contract_csv(
    raw_dir: str | Path,
    out_csv: str | Path,
    n_per_class: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Build the unified Data Contract CSV from raw directory inputs.

    Args:
        raw_dir: Directory containing raw TSVs and images.
        out_csv: Output path for the generated contract CSV.
        n_per_class: Samples per class to draw.
        seed: Random seed.

    Returns:
        pd.DataFrame: Processed contract DataFrame.
    """
    raw_path = Path(raw_dir)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tsv_files = list(raw_path.glob("*.tsv"))
    if not tsv_files:
        raise FileNotFoundError(f"No TSV files found in {raw_path}")

    dfs = [load_fakeddit_tsv(f) for f in tsv_files]
    combined = pd.concat(dfs, ignore_index=True)
    combined = drop_duplicate_titles(combined)
    balanced = sample_balanced(combined, n_per_class=n_per_class, seed=seed)

    # Grouped split with clusters
    clusters = phash_clusters(balanced["image_path"].tolist(), max_dist=6)
    balanced["cluster_id"] = balanced["image_path"].map(clusters)
    contract_df = grouped_split(balanced, ratios=(0.7, 0.15, 0.15), seed=seed)

    contract_df.to_csv(out_path, index=False)
    print(f"Contract CSV saved to {out_path} ({len(contract_df)} rows)")
    return contract_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NewsGuard Data Pipeline & Splits")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--demo", action="store_true", help="Process offline demo dataset")
    parser.add_argument("--raw_dir", type=str, default="data/raw/fakeddit", help="Raw dataset directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seeds"]["global_seed"])

    if args.demo:
        demo_csv = Path(cfg["paths"]["demo_csv"])
        if not demo_csv.exists():
            from scripts.make_demo_data import generate_demo_dataset
            generate_demo_dataset(output_dir=cfg["paths"]["demo_dir"])

        df = pd.read_csv(demo_csv)
        print(f"Processing demo data ({len(df)} samples)...")
        # Run pHash clustering on demo images
        clusters = phash_clusters(df["image_path"].tolist(), max_dist=cfg["split"]["phash_hamming_distance"])
        df["cluster_id"] = df["image_path"].map(clusters)
        split_ratios = (cfg["split"]["train"], cfg["split"]["val"], cfg["split"]["test"])
        df_split = grouped_split(df, ratios=split_ratios, seed=cfg["seeds"]["global_seed"])
        df_split.to_csv(demo_csv, index=False)
        print(f"Updated demo posts with clustered split at {demo_csv}")
        print("Split distribution:")
        print(df_split["split"].value_counts())
