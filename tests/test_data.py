from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import pytest

from ng.data import (
    load_fakeddit_tsv,
    sample_balanced,
    drop_duplicate_titles,
    phash_clusters,
)


def test_load_fakeddit_tsv(tmp_path: Path):
    tsv_content = (
        "author\tclean_title\tcreated_utc\tdomain\thasImage\tid\timage_url\tlinked_submission_id\t"
        "num_comments\tscore\tsubreddit\ttitle\tupvote_ratio\t2_way_label\t3_way_label\t6_way_label\n"
        "user1\tsample clean title\t1567435668.0\ti.redd.it\tTrue\tpost01\thttp://img.com/1.jpg\t\t"
        "4.0\t25\tmildlyinteresting\tSample Clean Title\t0.72\t1\t0\t0\n"
        "user2\tanother story\t1567435670.0\ti.redd.it\tTrue\tpost02\thttp://img.com/2.jpg\t\t"
        "10.0\t50\ttheonion\tAnother Story\t0.85\t0\t1\t1\n"
    )
    tsv_file = tmp_path / "test.tsv"
    tsv_file.write_text(tsv_content, encoding="utf-8")

    df = load_fakeddit_tsv(tsv_file)
    assert len(df) == 2
    assert "id" in df.columns
    assert "title" in df.columns
    assert "label6" in df.columns
    assert "label2" in df.columns
    assert "source" in df.columns
    assert df.loc[0, "title"] == "sample clean title"
    assert df.loc[1, "source"] == "theonion"
    assert df.loc[0, "label6"] == 0
    assert df.loc[1, "label6"] == 1


def test_sample_balanced():
    data = []
    for label in range(6):
        for i in range(20):
            data.append({"id": f"p_{label}_{i}", "label6": label})
    df = pd.DataFrame(data)

    balanced = sample_balanced(df, n_per_class=5, seed=42)
    assert len(balanced) == 30
    counts = balanced["label6"].value_counts()
    for label in range(6):
        assert counts[label] == 5


def test_drop_duplicate_titles():
    df = pd.DataFrame([
        {"id": "1", "title": "Breaking News: Major Discovery"},
        {"id": "2", "title": "breaking news: major discovery   "},
        {"id": "3", "title": "Unique headline about science"},
    ])
    deduped = drop_duplicate_titles(df)
    assert len(deduped) == 2
    assert "3" in deduped["id"].values


def test_phash_clusters_bucketing(tmp_path: Path):
    # Create two identical images and one different image
    img1_path = tmp_path / "img1.png"
    img2_path = tmp_path / "img2.png"
    img3_path = tmp_path / "img3.png"

    img_a = Image.new("RGB", (64, 64), color=(255, 0, 0))
    img_a.save(img1_path)
    img_a.save(img2_path)

    # Different pattern
    img_b = Image.new("RGB", (64, 64), color=(0, 255, 255))
    for x in range(32):
        for y in range(32):
            img_b.putpixel((x, y), (0, 0, 0))
    img_b.save(img3_path)

    clusters = phash_clusters([str(img1_path), str(img2_path), str(img3_path)], max_dist=6)
    assert clusters[str(img1_path)] == clusters[str(img2_path)]
    assert clusters[str(img1_path)] != clusters[str(img3_path)]
