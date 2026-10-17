from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ng.forge import (
    random_blob_mask,
    make_edit,
    build_forgery_set,
    build_swapped_pairs,
)


def test_random_blob_mask():
    h, w = 256, 256
    rng = np.random.default_rng(42)

    for frac in [0.03, 0.08, 0.15, 0.19]:
        mask = random_blob_mask(h, w, area_frac=frac, rng=rng)
        assert mask.shape == (h, w)
        assert mask.dtype == np.uint8
        unique_vals = set(np.unique(mask))
        assert unique_vals.issubset({0, 255})
        actual_frac = np.count_nonzero(mask) / (h * w)
        assert 0.015 <= actual_frac <= 0.25


def test_make_edit_kinds():
    h, w = 128, 128
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    other = np.full((h, w, 3), 200, dtype=np.uint8)

    # 1. Kind: none
    rng = np.random.default_rng(101)
    img_out, mask, bbox = make_edit(img, other, kind="none", rng=rng)
    assert img_out.shape == (h, w, 3)
    assert mask.shape == (h, w)
    assert np.count_nonzero(mask) == 0
    assert bbox == [0, 0, 0, 0]

    # 2. Kinds: splice, copymove, erase
    for kind in ["splice", "copymove", "erase"]:
        rng = np.random.default_rng(202)
        img_out, mask, bbox = make_edit(img, other, kind=kind, rng=rng)
        assert img_out.shape == (h, w, 3)
        assert mask.shape == (h, w)
        assert np.count_nonzero(mask) > 0
        x1, y1, x2, y2 = bbox
        assert 0 <= x1 < x2 <= w
        assert 0 <= y1 < y2 <= h

        # Check bbox matches positive mask coordinates
        y_indices, x_indices = np.where(mask > 0)
        assert x1 == int(np.min(x_indices))
        assert y1 == int(np.min(y_indices))
        assert x2 == int(np.max(x_indices))
        assert y2 == int(np.max(y_indices))


def test_determinism():
    h, w = 100, 100
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    other = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    rng1 = np.random.default_rng(999)
    out1, mask1, bbox1 = make_edit(img, other, kind="splice", rng=rng1)

    rng2 = np.random.default_rng(999)
    out2, mask2, bbox2 = make_edit(img, other, kind="splice", rng=rng2)

    np.testing.assert_array_equal(out1, out2)
    np.testing.assert_array_equal(mask1, mask2)
    assert bbox1 == bbox2


def test_twins_share_split(tmp_path: Path):
    # Create mini demo dataset with known splits
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True)
    rows = []
    for i in range(12):
        img_p = images_dir / f"test_{i}.png"
        Image.fromarray(np.full((64, 64, 3), i * 15, dtype=np.uint8)).save(img_p)
        rows.append({
            "id": f"p_{i}",
            "title": f"Headline {i}",
            "body": "",
            "image_path": str(img_p),
            "label6": i % 6,
            "label2": 1 if (i % 6) == 0 else 0,
            "source": "r/news",
            "cluster_id": i + 1,
            "split": "train" if i < 6 else ("val" if i < 9 else "test"),
        })
    csv_file = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    forgery_df = build_forgery_set(
        contract_csv=csv_file,
        out_dir=tmp_path / "forgery",
        n_edit=6,
        n_clean=6,
        seed=42,
    )

    # Verify each source post produces twin records sharing the source split
    src_splits = dict(zip([r["id"] for r in rows], [r["split"] for r in rows]))
    for _, row in forgery_df.iterrows():
        src_id = row["source_post_id"]
        assert row["split"] == src_splits[src_id]


def test_swapped_pairs_cluster_isolation(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True)
    rows = []
    for i in range(16):
        img_p = images_dir / f"test_{i}.png"
        Image.fromarray(np.full((64, 64, 3), i * 10, dtype=np.uint8)).save(img_p)
        rows.append({
            "id": f"p_{i}",
            "title": f"Title {i}",
            "body": "",
            "image_path": str(img_p),
            "label6": i % 6,
            "label2": 1 if (i % 6) == 0 else 0,
            "source": "r/news" if i % 2 == 0 else "r/theonion",
            "cluster_id": i + 1,
            "split": "train" if i < 8 else ("val" if i < 12 else "test"),
        })
    csv_file = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    swapped_df = build_swapped_pairs(
        contract_csv=csv_file,
        out_csv=tmp_path / "swapped.csv",
        n=16,
        seed=42,
    )

    assert "match" in swapped_df.columns
    assert "split" in swapped_df.columns

    # Verify match=0 pairs have different IDs and different clusters
    clusters_map = dict(zip([r["id"] for r in rows], [r["cluster_id"] for r in rows]))
    splits_map = dict(zip([r["id"] for r in rows], [r["split"] for r in rows]))

    train_clusters = {r["cluster_id"] for r in rows if r["split"] == "train"}

    for _, row in swapped_df[swapped_df["match"] == 0].iterrows():
        t_id = row["title_post_id"]
        i_id = row["image_post_id"]
        assert t_id != i_id
        assert clusters_map[t_id] != clusters_map[i_id]

        # No train cluster should be used in test swapped pair
        if row["split"] == "test":
            assert clusters_map[i_id] not in train_clusters
