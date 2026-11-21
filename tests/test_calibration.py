from pathlib import Path
import numpy as np
import pytest
import torch

from ng.calibration import ece, fit_temperature, reliability_diagram, scale_temperature


def test_ece_zero_for_perfectly_calibrated():
    # Build perfectly calibrated probabilities:
    # E.g. for samples with confidence 1.0, accuracy is 1.0 (prediction is correct)
    probs = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int64)

    val_ece = ece(probs, y, bins=10)
    assert pytest.approx(val_ece, abs=1e-5) == 0.0


def test_temperature_scaling_reduces_ece_on_overconfident_set():
    # Construct an overconfident dataset where model outputs high logits/confidence (e.g. 0.99)
    # but actual ground truth accuracy is lower (e.g. 50%)
    np.random.seed(42)
    n = 200
    # True labels: 0 or 1 uniformly
    y = np.random.randint(0, 2, size=n)

    # Overconfident logits: heavily pushing towards class 0
    logits = np.zeros((n, 2), dtype=np.float32)
    # Give extreme confidence to random predictions
    preds = np.random.randint(0, 2, size=n)
    for i in range(n):
        if preds[i] == 0:
            logits[i] = [6.0, -6.0]
        else:
            logits[i] = [-6.0, 6.0]

    shift = logits - logits.max(axis=-1, keepdims=True)
    probs_uncalib = np.exp(shift) / np.sum(np.exp(shift), axis=-1, keepdims=True)

    ece_before = ece(probs_uncalib, y, bins=10)

    # Fit temperature
    T = fit_temperature(torch.from_numpy(logits), torch.from_numpy(y))
    assert T > 1.0, f"Expected temperature > 1 to soften overconfidence, got {T}"

    probs_calib = scale_temperature(logits, T)
    ece_after = ece(probs_calib, y, bins=10)

    assert ece_after < ece_before, f"Temperature scaling did not reduce ECE: before={ece_before:.4f}, after={ece_after:.4f}"


def test_reliability_diagram_generation(tmp_path: Path):
    probs = np.array([
        [0.8, 0.2],
        [0.7, 0.3],
        [0.3, 0.7],
        [0.1, 0.9],
    ], dtype=np.float32)
    y = np.array([0, 1, 1, 1], dtype=np.int64)

    out_png = tmp_path / "reliability.png"
    fig = reliability_diagram(probs, y, path=out_png)

    assert out_png.exists()
    assert out_png.stat().st_size > 0
