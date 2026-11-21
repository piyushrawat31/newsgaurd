"""Convolutional VAE generator for synthetic hard-forgery patches."""

from __future__ import annotations
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ng.config import load_config
from ng.forensics import seven_channel
from ng.forge import random_jpeg_resave
from ng.utils import get_device, seed_everything
from ng.vision import mask_metrics


class PatchDataset(Dataset):
    """Dataset extracting 64x64 RGB crops from clean train images."""

    def __init__(self, image_paths: List[Union[str, Path]], patch_size: int = 64, patches_per_img: int = 4) -> None:
        self.patch_size = patch_size
        self.patches: List[torch.Tensor] = []

        for p in image_paths:
            try:
                with Image.open(p) as img:
                    im = img.convert("RGB")
                    w, h = im.size
                    if w < patch_size or h < patch_size:
                        im = im.resize((max(w, patch_size), max(h, patch_size)), Image.Resampling.BILINEAR)
                        w, h = im.size
                    for _ in range(patches_per_img):
                        x = np.random.randint(0, w - patch_size + 1)
                        y = np.random.randint(0, h - patch_size + 1)
                        crop = im.crop((x, y, x + patch_size, y + patch_size))
                        arr = np.array(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
                        self.patches.append(torch.from_numpy(arr))
            except Exception:
                continue

        if not self.patches:
            # Fallback dummy patch
            dummy = torch.rand(3, patch_size, patch_size, dtype=torch.float32)
            self.patches.append(dummy)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.patches[idx]


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder for 64x64x3 RGB image patches."""

    def __init__(self, z_dim: int = 16) -> None:
        super().__init__()
        self.z_dim = z_dim

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # (B, 32, 32, 32)
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # (B, 256, 4, 4)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.fc_mu = nn.Linear(256 * 4 * 4, z_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, z_dim)

        # Decoder: Latent z -> 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64
        self.decoder_input = nn.Linear(z_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # (B, 32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # (B, 3, 64, 64)
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        feat_flat = torch.flatten(feat, 1)
        mu = self.fc_mu(feat_flat)
        logvar = self.fc_logvar(feat_flat)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        feat = self.decoder_input(z)
        feat = feat.view(-1, 256, 4, 4)
        return self.decoder(feat)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def sample(self, n: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """Sample n random generated patches from standard Gaussian prior."""
        dev = device or next(self.parameters()).device
        z = torch.randn(n, self.z_dim, device=dev)
        with torch.no_grad():
            samples = self.decode(z)
        return samples

    def interpolate(self, z1: torch.Tensor, z2: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """Linear latent interpolation between z1 and z2."""
        dev = next(self.parameters()).device
        z1 = z1.to(dev).view(1, self.z_dim)
        z2 = z2.to(dev).view(1, self.z_dim)
        alphas = torch.linspace(0.0, 1.0, steps, device=dev)[:, None]
        z_interp = alphas * z2 + (1.0 - alphas) * z1
        with torch.no_grad():
            strip = self.decode(z_interp)
        return strip


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute VAE loss = MSE reconstruction + beta * KL divergence.

    Args:
        recon_x: Reconstructed tensor of shape (B, 3, 64, 64).
        x: Original target tensor of shape (B, 3, 64, 64).
        mu: Mean vector of shape (B, z_dim).
        logvar: Log-variance vector of shape (B, z_dim).
        beta: Weight on KL divergence (default 1.0).

    Returns:
        tuple: (total_loss, recon_loss, kl_divergence)
    """
    recon_loss = F.mse_loss(recon_x, x, reduction="mean")
    # KL divergence per batch sample: D_KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl_div = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    total_loss = recon_loss + beta * kl_div
    return total_loss, recon_loss, kl_div


def train_vae(
    cfg: Dict[str, Any],
    smoke: bool = False,
    epochs: Optional[int] = None,
    lr: float = 1e-3,
) -> Tuple[ConvVAE, Dict[str, float]]:
    """Train ConvVAE on train split image patches and save model + interpolation strip.

    Args:
        cfg: Configuration dictionary.
        smoke: If True, train for fewer steps on demo data.
        epochs: Number of training epochs.
        lr: Learning rate.

    Returns:
        tuple: (trained_model, metrics_dict)
    """
    seed = cfg["seeds"]["global_seed"]
    seed_everything(seed)
    device = get_device("auto")

    # Load clean train images
    contract_csv = Path(cfg["paths"]["demo_csv"])
    df = pd.read_csv(contract_csv)
    train_df = df[df["split"] == "train"]
    if len(train_df) == 0:
        train_df = df

    img_paths = [Path(p) for p in train_df["image_path"] if Path(p).exists()]
    if smoke:
        img_paths = img_paths[:8]

    patch_size = cfg["model"].get("vae_patch_size", 64)
    z_dim = cfg["model"].get("vae_latent_dim", 16)

    dataset = PatchDataset(img_paths, patch_size=patch_size, patches_per_img=4 if smoke else 8)
    loader = DataLoader(dataset, batch_size=8 if smoke else 32, shuffle=True)

    model = ConvVAE(z_dim=z_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_epochs = epochs or (1 if smoke else 5)
    model.train()

    final_recon, final_kl = 0.0, 0.0
    for ep in range(n_epochs):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, recon_l, kl_l = vae_loss(recon, batch, mu, logvar, beta=1.0)
            loss.backward()
            optimizer.step()
            final_recon = float(recon_l.item())
            final_kl = float(kl_l.item())

    # Save model checkpoint
    weights_dir = Path(cfg["paths"]["weights_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "vae.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved trained VAE checkpoint to {ckpt_path}")

    # Generate interpolation strip figure
    model.eval()
    fig_dir = Path("docs/fig")
    fig_dir.mkdir(parents=True, exist_ok=True)

    z1 = torch.randn(1, z_dim, device=device)
    z2 = torch.randn(1, z_dim, device=device)
    strip = model.interpolate(z1, z2, steps=8).cpu().numpy()  # (8, 3, 64, 64)

    fig, axes = plt.subplots(1, 8, figsize=(12, 2))
    for i in range(8):
        patch_rgb = strip[i].transpose(1, 2, 0)
        axes[i].imshow(np.clip(patch_rgb, 0.0, 1.0))
        axes[i].axis("off")
        axes[i].set_title(f"t={i/7:.2f}", fontsize=9)
    plt.suptitle("VAE Latent Space Interpolation Strip", fontsize=11, fontweight="bold")

    interp_path = fig_dir / "vae_interpolation.png"
    fig.savefig(interp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved interpolation strip to {interp_path}")

    return model, {"recon_loss": final_recon, "kl_loss": final_kl}


def make_hard_examples(
    unet: torch.nn.Module,
    vae: ConvVAE,
    clean_images: List[Union[str, Path]],
    n: int = 10,
    iou_thresh: float = 0.5,
    patch_size: int = 64,
    jpeg_quality: int = 80,
    device: Optional[torch.device] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], np.ndarray]:
    """Generate hard-negative forged examples that current U-Net misses (IoU < iou_thresh).

    Args:
        unet: Trained U-Net segmentation model.
        vae: Trained ConvVAE generator.
        clean_images: List of clean TRAIN image paths strictly.
        n: Target number of hard examples to collect.
        iou_thresh: Maximum IoU threshold for hard examples (default 0.5).
        patch_size: Size of forged patch (default 64).
        jpeg_quality: Quality for final anti-forensic resave.
        device: PyTorch compute device.

    Returns:
        tuple: (hard_images, hard_masks, hard_ious, latent_vectors)
    """
    dev = device or next(unet.parameters()).device
    unet.eval()
    vae.eval()

    hard_images: List[np.ndarray] = []
    hard_masks: List[np.ndarray] = []
    hard_ious: List[float] = []
    latents: List[np.ndarray] = []

    attempts = 0
    max_attempts = max(n * 10, 50)

    while len(hard_images) < n and attempts < max_attempts:
        attempts += 1
        # 1. Sample clean train base image
        clean_path = np.random.choice(clean_images)
        try:
            with Image.open(clean_path) as im:
                base_img = im.convert("RGB")
        except Exception:
            continue

        base_img = base_img.resize((384, 384), Image.Resampling.BILINEAR)
        base_arr = np.array(base_img)

        # 2. Sample VAE latent and decode patch
        z_val = torch.randn(1, vae.z_dim, device=dev)
        with torch.no_grad():
            patch_tensor = vae.decode(z_val)[0].cpu().numpy().transpose(1, 2, 0)
        patch_uint8 = np.clip(patch_tensor * 255.0, 0, 255).astype(np.uint8)

        # 3. Paste patch using blending
        h, w = base_arr.shape[:2]
        x_pos = np.random.randint(10, w - patch_size - 10)
        y_pos = np.random.randint(10, h - patch_size - 10)

        mask_gt = np.zeros((h, w), dtype=np.uint8)
        mask_gt[y_pos : y_pos + patch_size, x_pos : x_pos + patch_size] = 1

        forged_arr = base_arr.copy()
        forged_arr[y_pos : y_pos + patch_size, x_pos : x_pos + patch_size] = patch_uint8

        # 4. Final JPEG resave step to prevent compression shortcuts
        forged_arr = random_jpeg_resave(forged_arr, quality_range=(jpeg_quality, jpeg_quality))

        # 5. Compute 7-channel input and query U-Net
        ch7 = seven_channel(forged_arr, size=384)
        inp_7ch = torch.from_numpy(ch7).unsqueeze(0).to(dev)
        with torch.no_grad():
            pred_mask = torch.sigmoid(unet(inp_7ch))[0, 0].cpu().numpy()

        iou, _ = mask_metrics(pred_mask, mask_gt, thr=0.5)

        # 6. Filter by IoU threshold (hard negative condition: U-Net missed it!)
        if iou < iou_thresh:
            hard_images.append(forged_arr)
            hard_masks.append(mask_gt)
            hard_ious.append(iou)
            latents.append(z_val[0].cpu().numpy())

    return hard_images, hard_masks, hard_ious, np.array(latents) if latents else np.zeros((0, vae.z_dim))
