from pathlib import Path
import numpy as np
import torch
import pytest

from ng.vision import (
    build_unet,
    DiceBCELoss,
    predict_mask,
    mask_metrics,
    image_level_score,
)


def test_unet_forward_shape():
    # Input tensor: (B=2, channels=7, H=384, W=384)
    model = build_unet(in_channels=7, encoder="resnet34", weights=None)
    model.eval()

    x = torch.randn(2, 7, 384, 384, dtype=torch.float32)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (2, 1, 384, 384)
    assert out.dtype == torch.float32


def test_loss_decreases_over_twenty_steps():
    # 8 demo samples of size 128x128 for quick convergence test
    torch.manual_seed(42)
    model = build_unet(in_channels=7, encoder="resnet34", weights=None)
    model.train()

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(8, 7, 128, 128, dtype=torch.float32)
    # Binary ground truth with a center box
    gt = torch.zeros(8, 1, 128, 128, dtype=torch.float32)
    gt[:, :, 32:96, 32:96] = 1.0

    losses = []
    for step in range(20):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, gt)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Assert loss decreased substantially
    assert losses[-1] < losses[0], f"Loss did not decrease: initial={losses[0]:.4f}, final={losses[-1]:.4f}"


def test_mask_metrics_iou_and_f1():
    # Positive ground-truth mask
    gt = np.zeros((100, 100), dtype=np.uint8)
    gt[20:60, 20:60] = 1

    # 1. Perfect prediction
    pred_perfect = np.zeros((100, 100), dtype=np.float32)
    pred_perfect[20:60, 20:60] = 0.95

    iou_perf, f1_perf = mask_metrics(pred_perfect, gt, thr=0.5)
    assert pytest.approx(iou_perf, 1e-4) == 1.0
    assert pytest.approx(f1_perf, 1e-4) == 1.0

    # 2. Empty prediction against positive ground truth
    pred_empty = np.zeros((100, 100), dtype=np.float32)
    iou_empty, f1_empty = mask_metrics(pred_empty, gt, thr=0.5)
    assert pytest.approx(iou_empty, 1e-4) == 0.0
    assert pytest.approx(f1_empty, 1e-4) == 0.0


def test_image_level_score():
    prob_map = np.array([
        [0.1, 0.2, 0.15],
        [0.3, 0.88, 0.4],
        [0.2, 0.05, 0.1],
    ], dtype=np.float32)

    score = image_level_score(prob_map)
    assert pytest.approx(score, 1e-4) == 0.88
