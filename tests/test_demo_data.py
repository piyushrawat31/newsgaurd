from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import pytest

from scripts.make_demo_data import generate_demo_dataset


def test_generate_demo_dataset(tmp_path: Path):
    out_dir = tmp_path / "demo"
    df = generate_demo_dataset(output_dir=out_dir, num_posts=120, num_duplicates=10, seed=42)

    # 1. Row count
    assert len(df) == 120

    # 2. Columns match Data Contract
    expected_cols = [
        "id", "title", "body", "image_path", "label6", "label2", "source", "cluster_id", "split"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing contract column: {col}"

    # 3. Split distribution
    splits = df["split"].value_counts(normalize=True)
    assert "train" in splits
    assert "val" in splits
    assert "test" in splits
    assert 0.60 <= splits["train"] <= 0.80
    assert 0.08 <= splits["val"] <= 0.22
    assert 0.08 <= splits["test"] <= 0.22

    # 4. Check image files exist and valid dimensions
    for _, row in df.head(10).iterrows():
        img_p = Path(row["image_path"])
        assert img_p.exists(), f"Image file not found: {img_p}"
        with Image.open(img_p) as img:
            assert img.size == (256, 256)
            assert img.mode == "RGB"

    # 5. Check exact duplicates exist
    # Calculate md5 or bytes equality to verify at least 10 pairs of identical images
    img_hashes = {}
    duplicates_found = 0
    for _, row in df.iterrows():
        img_bytes = Path(row["image_path"]).read_bytes()
        if img_bytes in img_hashes:
            duplicates_found += 1
        else:
            img_hashes[img_bytes] = row["id"]
    assert duplicates_found >= 10, f"Expected at least 10 duplicate images, found {duplicates_found}"
