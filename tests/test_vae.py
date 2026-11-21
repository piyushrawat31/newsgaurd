from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from ng.config import load_config
from ng.generator import ConvVAE, vae_loss, make_hard_examples
from ng.vision import build_unet


def test_vae_reconstruction_shape_and_kl_non_negative():
    model = ConvVAE(z_dim=16)
    model.eval()

    # Input batch: (B=2, C=3, H=64, W=64)
    x = torch.rand(2, 3, 64, 64, dtype=torch.float32)

    recon, mu, logvar = model(x)

    # 1. Reconstruction shape
    assert recon.shape == (2, 3, 64, 64)
    assert mu.shape == (2, 16)
    assert logvar.shape == (2, 16)

    # 2. Check KL divergence is strictly non-negative
    total_loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar, beta=1.0)
    assert float(kl_l.item()) >= -1e-6, f"KL divergence should be non-negative, got {kl_l.item()}"
    assert float(total_loss.item()) > 0.0


def test_vae_sample_and_interpolation():
    model = ConvVAE(z_dim=16)
    model.eval()

    # 1. Sampling
    samples = model.sample(n=4)
    assert samples.shape == (4, 3, 64, 64)
    assert (samples >= 0.0).all() and (samples <= 1.0).all()

    # 2. Interpolation
    z1 = torch.randn(1, 16)
    z2 = torch.randn(1, 16)
    strip = model.interpolate(z1, z2, steps=6)
    assert strip.shape == (6, 3, 64, 64)


def test_hard_example_filter_and_train_split_only(tmp_path: Path):
    cfg = load_config()
    df = pd.read_csv(cfg["paths"]["demo_csv"])

    # Verify filtering: only train split images should be provided
    train_df = df[df["split"] == "train"]
    clean_train_paths = [Path(p) for p in train_df["image_path"] if Path(p).exists()]
    assert len(clean_train_paths) > 0

    unet = build_unet(in_channels=7, encoder="resnet34", weights=None)
    vae = ConvVAE(z_dim=16)

    # Generate hard examples with threshold 0.5
    iou_thresh = 0.5
    hard_imgs, hard_masks, hard_ious, latents = make_hard_examples(
        unet=unet,
        vae=vae,
        clean_images=clean_train_paths,
        n=2,
        iou_thresh=iou_thresh,
    )

    # Assert returned samples satisfy IoU < threshold
    for iou in hard_ious:
        assert iou < iou_thresh, f"Hard example had IoU {iou} >= threshold {iou_thresh}"

    # Assert images and masks have expected shape
    if hard_imgs:
        assert hard_imgs[0].shape == (384, 384, 3)
        assert hard_masks[0].shape == (384, 384)
