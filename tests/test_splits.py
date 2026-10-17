from pathlib import Path
import pandas as pd
import pytest

from ng.data import grouped_split, phash_clusters


def test_no_cluster_leakage_and_planted_duplicates():
    # Load demo posts generated in Phase 0
    csv_path = Path("data/demo/demo_posts.csv")
    assert csv_path.exists(), "data/demo/demo_posts.csv does not exist"
    df = pd.read_csv(csv_path)

    # Re-run phash clustering or use cluster_id in df
    # Check that identical images share clusters
    clusters = phash_clusters(df["image_path"].tolist(), max_dist=6)
    df["cluster_id"] = df["image_path"].map(clusters)

    # Perform grouped split
    split_df = grouped_split(df, ratios=(0.7, 0.15, 0.15), seed=42)

    # 1. Assert no cluster id appears in two splits
    train_clusters = set(split_df[split_df["split"] == "train"]["cluster_id"])
    val_clusters = set(split_df[split_df["split"] == "val"]["cluster_id"])
    test_clusters = set(split_df[split_df["split"] == "test"]["cluster_id"])

    assert len(train_clusters.intersection(val_clusters)) == 0, "Cluster leakage between train and val"
    assert len(train_clusters.intersection(test_clusters)) == 0, "Cluster leakage between train and test"
    assert len(val_clusters.intersection(test_clusters)) == 0, "Cluster leakage between val and test"

    # 2. Assert planted duplicates share a cluster
    # Find images that appear more than once
    path_counts = df["image_path"].value_counts()
    duplicate_paths = path_counts[path_counts > 1].index.tolist()
    assert len(duplicate_paths) >= 10, f"Expected at least 10 duplicate images, found {len(duplicate_paths)}"
    for p in duplicate_paths:
        cluster_set = set(df[df["image_path"] == p]["cluster_id"])
        assert len(cluster_set) == 1, f"Duplicate image {p} mapped to multiple clusters {cluster_set}"

    # 3. Assert class balance per split is within 10 percent (or close stratification)
    # Compare 6-way class distribution in train vs full dataset
    overall_dist = split_df["label6"].value_counts(normalize=True).sort_index()
    train_dist = split_df[split_df["split"] == "train"]["label6"].value_counts(normalize=True).sort_index()
    for c in overall_dist.index:
        expected = overall_dist[c]
        actual = train_dist.get(c, 0.0)
        # Class balance difference should be within 0.10 (10 percentage points)
        assert abs(actual - expected) <= 0.10, (
            f"Class {c} distribution deviation too large: expected {expected:.3f}, got {actual:.3f}"
        )
