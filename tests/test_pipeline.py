"""Tests for NewsGuard end-to-end inference pipeline, rules, and CLI."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from ng.config import load_config
from ng.pipeline import Analyzer, Result
from ng.rules import evaluate_verdict, is_image_blank


def test_is_image_blank():
    # Solid black image
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert is_image_blank(black) is True

    # Solid white image
    white = np.ones((100, 100, 3), dtype=np.uint8) * 255
    assert is_image_blank(white) is True

    # Image with variance
    noisy = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    assert is_image_blank(noisy) is False


def test_verdict_rules_and_reasons():
    cfg = load_config()

    # 1. Blank image or empty headline -> Review
    res_blank = evaluate_verdict(p_true=0.9, edit_area=0.0, edit_prob=0.0, consistency=0.9,
                                 is_blank=True, is_empty_text=False, cfg=cfg)
    assert res_blank.band == "Review"
    assert any("blank" in r.lower() for r in res_blank.reasons)

    res_empty = evaluate_verdict(p_true=0.9, edit_area=0.0, edit_prob=0.0, consistency=0.9,
                                 is_blank=False, is_empty_text=True, cfg=cfg)
    assert res_empty.band == "Review"
    assert any("empty" in r.lower() for r in res_empty.reasons)

    # 2. Low Risk
    res_low = evaluate_verdict(p_true=0.85, edit_area=0.01, edit_prob=0.1, consistency=0.75,
                               is_blank=False, is_empty_text=False, cfg=cfg)
    assert res_low.band == "Low Risk"
    assert len(res_low.reasons) > 0

    # 3. High Risk (Low p_true)
    res_high1 = evaluate_verdict(p_true=0.20, edit_area=0.0, edit_prob=0.0, consistency=0.70,
                                 is_blank=False, is_empty_text=False, cfg=cfg)
    assert res_high1.band == "High Risk"
    assert any("p(true)" in r.lower() for r in res_high1.reasons)

    # 4. High Risk (High edit mean prob)
    res_high2 = evaluate_verdict(p_true=0.60, edit_area=0.05, edit_prob=0.85, consistency=0.60,
                                 is_blank=False, is_empty_text=False, cfg=cfg)
    assert res_high2.band == "High Risk"
    assert any("edit" in r.lower() for r in res_high2.reasons)

    # 5. High Risk (Low consistency)
    res_high3 = evaluate_verdict(p_true=0.60, edit_area=0.01, edit_prob=0.1, consistency=0.15,
                                 is_blank=False, is_empty_text=False, cfg=cfg)
    assert res_high3.band == "High Risk"
    assert any("consistency" in r.lower() for r in res_high3.reasons)

    # 6. Ambiguous / Middle -> Review
    res_mid = evaluate_verdict(p_true=0.55, edit_area=0.01, edit_prob=0.3, consistency=0.45,
                               is_blank=False, is_empty_text=False, cfg=cfg)
    assert res_mid.band == "Review"


def test_analyzer_offline_demo_run():
    analyzer = Analyzer()
    demo_img_path = Path("data/demo/images/demo_img_0000.png")
    if not demo_img_path.exists():
        # Fallback to creating a test image
        demo_img_path = Path("data/demo/test_temp.png")
        Image.new("RGB", (256, 256), color=(50, 100, 150)).save(demo_img_path)

    result = analyzer.run(
        headline="Scientists discover water on new exoplanet",
        body="Astronomers using space telescopes found signs of water vapor.",
        image=demo_img_path,
    )

    assert isinstance(result, Result)
    assert result.band in ["Low Risk", "Review", "High Risk"]
    assert len(result.label_probs) == 6
    assert abs(sum(result.label_probs.values()) - 1.0) < 1e-3
    assert 0.0 <= result.p_true <= 1.0
    assert 0.0 <= result.consistency <= 1.0
    assert isinstance(result.reasons, list) and len(result.reasons) > 0

    # Overlays
    assert isinstance(result.mask_overlay, np.ndarray)
    assert result.mask_overlay.shape[-1] == 3
    assert isinstance(result.attention_overlay, np.ndarray)
    assert result.attention_overlay.shape[-1] == 3
    assert isinstance(result.ela_image, np.ndarray)

    # Latencies
    assert "total" in result.latencies_ms
    assert result.latencies_ms["total"] >= 0.0


def test_analyzer_blank_image_returns_review():
    analyzer = Analyzer()
    blank_arr = np.zeros((200, 200, 3), dtype=np.uint8)

    result = analyzer.run(
        headline="Valid headline but blank image",
        image=blank_arr,
    )
    assert result.band == "Review"
    assert any("blank" in r.lower() for r in result.reasons)


def test_analyzer_empty_headline_returns_review():
    analyzer = Analyzer()
    demo_img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)

    result = analyzer.run(
        headline="   ",
        image=demo_img,
    )
    assert result.band == "Review"
    assert any("empty" in r.lower() for r in result.reasons)

