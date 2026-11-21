"""Tests for NewsGuard web dashboard and UI components."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest

from ng.app import HTML_TEMPLATE, arr_to_base64_png


def test_arr_to_base64_png():
    img_arr = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    data_url = arr_to_base64_png(img_arr)

    assert isinstance(data_url, str)
    assert data_url.startswith("data:image/png;base64,")
    assert len(data_url) > 100


def test_html_template_has_all_components():
    # Verify core sections are present in dashboard HTML
    assert "NewsGuard Triage Assistant" in HTML_TEMPLATE
    assert "Analyze Claim" in HTML_TEMPLATE
    assert "Canonical Demo Examples" in HTML_TEMPLATE
    assert "Batch Triage Queue" in HTML_TEMPLATE
    assert "Benchmarks & Report" in HTML_TEMPLATE
    assert "Foundation Experiments" in HTML_TEMPLATE
    assert "Methodology & Ethics" in HTML_TEMPLATE
    assert "Manipulation Mask" in HTML_TEMPLATE
    assert "Cross-Attention Heatmap" in HTML_TEMPLATE
    assert "Error Level Analysis" in HTML_TEMPLATE


def test_demo_examples_directory():
    ex_dir = Path("demo_examples")
    assert ex_dir.exists() and ex_dir.is_dir()

    meta_file = ex_dir / "examples.json"
    assert meta_file.exists()

    with open(meta_file, "r", encoding="utf-8") as f:
        examples = json.load(f)

    assert len(examples) == 6
    # Verify all referenced image files exist on disk
    for ex in examples:
        img_path = ex_dir / ex["image"]
        assert img_path.exists(), f"Missing example image {img_path}"

