import json
from pathlib import Path
from PIL import Image
import pytest

from ng.eval import (
    apply_jpeg70,
    apply_resize50,
    apply_crop10,
    apply_border,
    apply_typos5,
    compute_verdict_band,
    run_evaluation,
)
from ng.config import load_config


def test_missing_modality_gives_review():
    cfg = load_config()
    # 1. Blank image
    v1 = compute_verdict_band(0.95, None, 0.9, cfg, is_blank_image=True)
    assert v1 == "Review"

    # 2. Empty headline
    v2 = compute_verdict_band(0.95, None, 0.9, cfg, is_empty_headline=True)
    assert v2 == "Review"


def test_verdict_bands():
    cfg = load_config()

    # Low Risk case: high p_true (0.85), 0 edit area, high consistency (0.8)
    v_low = compute_verdict_band(0.85, None, 0.80, cfg)
    assert v_low == "Low Risk"

    # High Risk case: low p_true (0.2)
    v_high1 = compute_verdict_band(0.20, None, 0.80, cfg)
    assert v_high1 == "High Risk"

    # High Risk case: low consistency (0.10)
    v_high2 = compute_verdict_band(0.85, None, 0.10, cfg)
    assert v_high2 == "High Risk"


def test_robustness_transforms():
    img = Image.new("RGB", (100, 100), color=(120, 150, 180))

    j_img = apply_jpeg70(img)
    assert j_img.size == (100, 100)

    r_img = apply_resize50(img)
    assert r_img.size == (100, 100)

    c_img = apply_crop10(img)
    assert c_img.size == (100, 100)

    b_img = apply_border(img)
    assert b_img.size == (100, 100)

    text = "Breaking news from the city center"
    perturbed = apply_typos5(text)
    assert len(perturbed) == len(text)


def test_report_json_has_all_required_keys(tmp_path: Path):
    smoke_report_file = tmp_path / "smoke_report.json"
    report = run_evaluation(smoke=True, n_samples=16, out_path=str(smoke_report_file))
    assert smoke_report_file.exists()

    with open(smoke_report_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    expected_keys = [
        "git_commit",
        "config_hash",
        "split_hash",
        "seeds",
        "package_versions",
        "cpu_model",
        "peak_rss_mb",
        "metrics",
    ]
    for k in expected_keys:
        assert k in data, f"Missing required report.json key: {k}"

    metrics = data["metrics"]
    expected_metric_keys = [
        "macro_f1_2way",
        "macro_f1_6way",
        "auroc",
        "synthetic_mask_iou",
        "casia_mask_iou",
        "out_of_context_macro_f1",
        "ece_before_calibration",
        "ece_after_calibration",
        "p50_latency_ms",
        "p95_latency_ms",
        "robustness_drop",
    ]
    for mk in expected_metric_keys:
        assert mk in metrics, f"Missing required metric key: {mk}"
