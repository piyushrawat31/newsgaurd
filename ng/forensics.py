"""Forensic image analysis: Error Level Analysis (ELA), Spatial Rich Models (SRM), and JPEG stacks.

Inputs: RGB images
Outputs: ELA maps, 3-channel SRM residuals, 7-channel multi-modal tensors, and 6-D scalar stats
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# SRM High-Pass Filter Kernels
K1 = np.array([
    [0,  0,  0,  0, 0],
    [0, -1,  2, -1, 0],
    [0,  2, -4,  2, 0],
    [0, -1,  2, -1, 0],
    [0,  0,  0,  0, 0]
], dtype=np.float32) / 4.0

K2 = np.array([
    [-1,  2,  -2,  2, -1],
    [ 2, -6,   8, -6,  2],
    [-2,  8, -12,  8, -2],
    [ 2, -6,   8, -6,  2],
    [-1,  2,  -2,  2, -1]
], dtype=np.float32) / 12.0

K3 = np.array([
    [0, 0,  0, 0, 0],
    [0, 0,  0, 0, 0],
    [0, 1, -2, 1, 0],
    [0, 0,  0, 0, 0],
    [0, 0,  0, 0, 0]
], dtype=np.float32) / 2.0


def ela(
    img: np.ndarray,
    quality: int = 90,
    scale: Optional[float] = None,
) -> np.ndarray:
    """Compute Error Level Analysis (ELA) map by comparing with JPEG re-saved version.

    Args:
        img: RGB image array of shape (H, W, 3), uint8.
        quality: JPEG compression quality for re-save (default 90).
        scale: Optional manual scaling factor. If None, scales such that 99.5th percentile maps to 1.0.

    Returns:
        np.ndarray: float32 ELA map of shape (H, W) in range [0, 1].
    """
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img

    bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    success, enc = cv2.imencode(".jpg", bgr, encode_params)
    if not success:
        return np.zeros(img.shape[:2], dtype=np.float32)

    resaved_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    resaved_rgb = cv2.cvtColor(resaved_bgr, cv2.COLOR_BGR2RGB)

    diff = np.abs(img_uint8.astype(np.float32) - resaved_rgb.astype(np.float32))

    if scale is None:
        p995 = float(np.percentile(diff, 99.5))
        if p995 > 1e-4:
            amplified = diff / p995
        else:
            amplified = diff / 255.0
    else:
        amplified = (diff * float(scale)) / 255.0

    ela_map = np.mean(amplified, axis=-1)
    return np.clip(ela_map, 0.0, 1.0).astype(np.float32)


def srm_channels(img: np.ndarray) -> np.ndarray:
    """Extract 3-channel Spatial Rich Model (SRM) high-pass filter residuals.

    Convolves grayscale image with K1, K2, K3 kernels, truncates response to [-2, 2],
    and rescales linearly to [0, 1].

    Args:
        img: RGB image array of shape (H, W, 3), uint8 or float.

    Returns:
        np.ndarray: float32 array of shape (3, H, W) with values in [0, 1].
    """
    if img.dtype == np.uint8:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        if img.ndim == 3 and img.shape[2] == 3:
            gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)
        else:
            gray = img.astype(np.float32)
        if gray.max() > 1.0:
            gray /= 255.0

    kernels = [K1, K2, K3]
    channels = []
    for k in kernels:
        res = cv2.filter2D(gray, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        # Truncate to [-2, 2] and rescale to [0, 1]
        clipped = np.clip(res, -2.0, 2.0)
        norm = (clipped + 2.0) / 4.0
        channels.append(norm.astype(np.float32))

    return np.stack(channels, axis=0)


def seven_channel(img: np.ndarray, size: int = 384) -> np.ndarray:
    """Construct 7-channel input tensor: ImageNet-normalized RGB + ELA + 3 SRM residuals.

    Computes ELA and SRM at native resolution, then resizes all 7 channels together.

    Args:
        img: RGB image array of shape (H, W, 3), uint8.
        size: Target spatial height and width (default 384).

    Returns:
        np.ndarray: float32 array of shape (7, size, size).
    """
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img

    # 1. Native ImageNet normalized RGB
    rgb = img_uint8.astype(np.float32) / 255.0
    rgb_norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD  # (H, W, 3)

    # 2. Native ELA
    ela_map = ela(img_uint8, quality=90)  # (H, W)

    # 3. Native SRM
    srm = srm_channels(img_uint8)  # (3, H, W)
    srm_hwc = np.transpose(srm, (1, 2, 0))  # (H, W, 3)

    # Combine all 7 channels at native resolution: (H, W, 7)
    combined_native = np.concatenate(
        [rgb_norm, ela_map[:, :, None], srm_hwc],
        axis=-1,
    )

    # Resize all 7 channels together with bilinear interpolation
    resized = cv2.resize(combined_native, (size, size), interpolation=cv2.INTER_LINEAR)

    # Transpose to (7, size, size)
    return np.transpose(resized, (2, 0, 1)).astype(np.float32)


def forensic_stats(img: np.ndarray) -> np.ndarray:
    """Compute 6 forensic summary statistics.

    Vector: [ELA_mean, ELA_max, ELA_95th_percentile, SRM1_energy, SRM2_energy, SRM3_energy]

    Args:
        img: RGB image array of shape (H, W, 3), uint8.

    Returns:
        np.ndarray: float32 vector of shape (6,).
    """
    ela_map = ela(img, quality=90)
    ela_mean = float(np.mean(ela_map))
    ela_max = float(np.max(ela_map))
    ela_p95 = float(np.percentile(ela_map, 95.0))

    srm = srm_channels(img)  # (3, H, W)
    # Mean square energy per kernel
    srm_e1 = float(np.mean(srm[0] ** 2))
    srm_e2 = float(np.mean(srm[1] ** 2))
    srm_e3 = float(np.mean(srm[2] ** 2))

    return np.array([ela_mean, ela_max, ela_p95, srm_e1, srm_e2, srm_e3], dtype=np.float32)


def jpeg_stack(
    img: np.ndarray,
    qualities: Sequence[int] = range(50, 100, 5),
) -> np.ndarray:
    """Compute stack of difference maps across multiple JPEG re-save qualities.

    Args:
        img: RGB image array of shape (H, W, 3), uint8.
        qualities: Sequence of JPEG qualities (default: 50, 55, ..., 95 -> 10 levels).

    Returns:
        np.ndarray: float32 array of shape (len(qualities), H, W) in [0, 1].
    """
    if img.dtype != np.uint8:
        img_uint8 = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    else:
        img_uint8 = img

    bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    maps = []

    for q in qualities:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(q)]
        success, enc = cv2.imencode(".jpg", bgr, encode_params)
        if not success:
            maps.append(np.zeros(img.shape[:2], dtype=np.float32))
            continue
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        diff = np.abs(bgr.astype(np.float32) - dec.astype(np.float32)) / 255.0
        maps.append(np.mean(diff, axis=-1).astype(np.float32))

    return np.stack(maps, axis=0)


def cache_forensics(
    contract_csv: str | Path,
    out_dir: str | Path,
) -> None:
    """Precompute and cache 7-channel tensors (at 384x384) and 6-D stats for all dataset images.

    Args:
        contract_csv: Path to input contract CSV file.
        out_dir: Target directory to write .npz feature caches.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(contract_csv)

    print(f"Caching forensic features for {len(df)} images into {out_path}...")
    for _, row in df.iterrows():
        p_id = str(row["id"])
        img_p = Path(row["image_path"])
        cache_file = out_path / f"{p_id}_forensics.npz"

        if cache_file.exists():
            continue

        if not img_p.exists():
            continue

        with Image.open(img_p) as im:
            img = np.array(im.convert("RGB"))

        ch7 = seven_channel(img, size=384)
        stats = forensic_stats(img)

        np.savez_compressed(cache_file, seven_channel=ch7, stats=stats)

    print("Forensics caching complete.")


def generate_forensics_figure(
    img: np.ndarray,
    out_path: str | Path = "docs/fig/forensics_examples.png",
) -> None:
    """Generate and save inspection figure showing RGB, ELA, and 3 SRM residual maps.

    Args:
        img: RGB image array of shape (H, W, 3), uint8.
        out_path: Destination PNG filepath.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ela_map = ela(img, quality=90)
    srm = srm_channels(img)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    axes[0].imshow(img)
    axes[0].set_title("Input RGB")
    axes[0].axis("off")

    axes[1].imshow(ela_map, cmap="inferno")
    axes[1].set_title("Error Level Analysis (ELA)")
    axes[1].axis("off")

    axes[2].imshow(srm[0], cmap="gray")
    axes[2].set_title("SRM Channel 1 (K1)")
    axes[2].axis("off")

    axes[3].imshow(srm[1], cmap="gray")
    axes[3].set_title("SRM Channel 2 (K2)")
    axes[3].axis("off")

    axes[4].imshow(srm[2], cmap="gray")
    axes[4].set_title("SRM Channel 3 (K3)")
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved forensic inspection figure to {out_file}")
