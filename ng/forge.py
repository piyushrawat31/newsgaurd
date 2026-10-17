"""Synthetic forgery generation: splicing, copy-move, inpainting, and caption swaps.

Inputs: authentic images, captions, configuration thresholds
Outputs: edited images with ground-truth masks/bounding boxes, untouched twins, and swapped pairs
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def random_blob_mask(
    h: int,
    w: int,
    area_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a random binary blob mask (ellipse or smooth polygon) with specified area fraction.

    Args:
        h: Image height in pixels.
        w: Image width in pixels.
        area_frac: Target area fraction in [0.02, 0.20].
        rng: Seeded NumPy random generator.

    Returns:
        np.ndarray: uint8 binary mask of shape (h, w) with values in {0, 255}.
    """
    area_frac = float(np.clip(area_frac, 0.02, 0.20))
    target_area = area_frac * h * w
    mask = np.zeros((h, w), dtype=np.uint8)

    # 50% chance ellipse, 50% chance random polygon
    choice = rng.choice(["ellipse", "polygon"])

    # Safe margin for center
    cx = int(rng.integers(int(w * 0.20), int(w * 0.80)))
    cy = int(rng.integers(int(h * 0.20), int(h * 0.80)))

    if choice == "ellipse":
        # Target area = pi * a * b
        aspect_ratio = rng.uniform(0.5, 2.0)
        a = math.sqrt(target_area / (math.pi * aspect_ratio))
        b = a * aspect_ratio
        # Clip axes to keep inside reasonable bounds
        a = max(4.0, min(a, w * 0.45))
        b = max(4.0, min(b, h * 0.45))
        angle = rng.uniform(0.0, 180.0)
        cv2.ellipse(
            mask,
            (cx, cy),
            (int(a), int(b)),
            angle,
            0,
            360,
            255,
            -1,
        )
    else:
        # Polygon with 5 to 8 vertices
        num_vertices = int(rng.integers(5, 9))
        mean_radius = math.sqrt(target_area / math.pi)
        angles = np.linspace(0, 2 * math.pi, num_vertices, endpoint=False)
        angles += rng.uniform(-0.2, 0.2, size=num_vertices)
        angles.sort()

        radii = mean_radius * rng.uniform(0.7, 1.3, size=num_vertices)
        points = []
        for ang, rad in zip(angles, radii):
            px = int(np.clip(cx + rad * math.cos(ang), 0, w - 1))
            py = int(np.clip(cy + rad * math.sin(ang), 0, h - 1))
            points.append([px, py])

        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)

    # Safety check: if polygon degenerated to 0 pixels, draw small circle
    if np.count_nonzero(mask) == 0:
        cv2.circle(mask, (cx, cy), int(math.sqrt(target_area / math.pi)), 255, -1)

    return mask


def random_jpeg_resave(
    img: np.ndarray,
    quality_range: Tuple[int, int] = (70, 95),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Re-save an image in-memory as JPEG at a randomly sampled quality factor.

    Enforces the 'shortcut rule': every image (edited or untouched) undergoes this identical step.

    Args:
        img: RGB image array of shape (h, w, 3), uint8.
        quality_range: Min and max JPEG quality (inclusive).
        rng: Seeded NumPy random generator.

    Returns:
        np.ndarray: Recompressed RGB image array of shape (h, w, 3), uint8.
    """
    if rng is None:
        rng = np.random.default_rng()

    quality = int(rng.integers(quality_range[0], quality_range[1] + 1))
    # Convert RGB to BGR for OpenCV
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, enc = cv2.imencode(".jpg", bgr, encode_params)
    if not success:
        return img.copy()
    dec_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)


def make_edit(
    img: np.ndarray,
    other: Optional[np.ndarray],
    kind: str,
    rng: np.random.Generator,
    quality_range: Tuple[int, int] = (70, 95),
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Synthesize an image manipulation and ground-truth mask.

    Args:
        img: Source RGB image array of shape (h, w, 3), uint8.
        other: Optional donor image for splicing of shape (h, w, 3), uint8.
        kind: Edit type, one of {'none', 'splice', 'copymove', 'erase'}.
        rng: Seeded NumPy random generator.
        quality_range: Range of JPEG quality for final recompression.

    Returns:
        tuple: (edited_image_rgb, uint8_binary_mask, bbox_xyxy)
    """
    h, w, _ = img.shape
    kind = kind.lower().strip()

    if kind == "none":
        mask = np.zeros((h, w), dtype=np.uint8)
        bbox = [0, 0, 0, 0]
        img_out = img.copy()
    elif kind == "splice":
        area_frac = float(rng.uniform(0.03, 0.18))
        mask = random_blob_mask(h, w, area_frac, rng)

        donor = other if other is not None else np.roll(img, shift=(h // 2, w // 2), axis=(0, 1))
        if donor.shape != img.shape:
            donor = cv2.resize(donor, (w, h))

        # Soft edge alpha blending
        soft_mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (11, 11), 3.0)
        soft_mask = np.clip(soft_mask[:, :, None], 0.0, 1.0)
        img_out = ((1.0 - soft_mask) * img + soft_mask * donor).astype(np.uint8)

        y_indices, x_indices = np.where(mask > 0)
        bbox = [
            int(np.min(x_indices)),
            int(np.min(y_indices)),
            int(np.max(x_indices)),
            int(np.max(y_indices)),
        ]
    elif kind == "copymove":
        area_frac = float(rng.uniform(0.03, 0.15))
        source_mask = random_blob_mask(h, w, area_frac, rng)

        # Shift offset
        dx = int(rng.choice([-1, 1]) * rng.integers(int(w * 0.15), int(w * 0.40)))
        dy = int(rng.choice([-1, 1]) * rng.integers(int(h * 0.15), int(h * 0.40)))

        # Translation matrix
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted_mask = cv2.warpAffine(source_mask, M, (w, h), borderValue=0)
        shifted_patch = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Target mask is where the copy is pasted
        mask = shifted_mask
        if np.count_nonzero(mask) == 0:
            mask = source_mask
            shifted_patch = img

        soft_mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 2.5)
        soft_mask = np.clip(soft_mask[:, :, None], 0.0, 1.0)
        img_out = ((1.0 - soft_mask) * img + soft_mask * shifted_patch).astype(np.uint8)

        y_indices, x_indices = np.where(mask > 0)
        bbox = [
            int(np.min(x_indices)),
            int(np.min(y_indices)),
            int(np.max(x_indices)),
            int(np.max(y_indices)),
        ]
    elif kind == "erase":
        area_frac = float(rng.uniform(0.02, 0.12))
        mask = random_blob_mask(h, w, area_frac, rng)
        # OpenCV inpaint with Telea method
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        img_out = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

        y_indices, x_indices = np.where(mask > 0)
        bbox = [
            int(np.min(x_indices)),
            int(np.min(y_indices)),
            int(np.max(x_indices)),
            int(np.max(y_indices)),
        ]
    else:
        raise ValueError(f"Unknown edit kind '{kind}'. Expected one of: none, splice, copymove, erase.")

    # Shortcut rule: final random JPEG re-save for ALL outputs (including untouched 'none')
    img_out = random_jpeg_resave(img_out, quality_range=quality_range, rng=rng)
    return img_out, mask, bbox


def build_forgery_set(
    contract_csv: str | Path,
    out_dir: str | Path,
    n_edit: int = 30,
    n_clean: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Build paired synthetic forgery dataset (edited and untouched twin per source image).

    Edits are partitioned equally (1/3 splice, 1/3 copymove, 1/3 erase).
    Both twins inherit the split of their source post.

    Args:
        contract_csv: Path to input contract CSV.
        out_dir: Output folder for generated images and masks.
        n_edit: Number of edited samples to generate.
        n_clean: Number of untouched twin samples.
        seed: Random seed.

    Returns:
        pd.DataFrame: Forgery dataset DataFrame.
    """
    out_path = Path(out_dir)
    images_dir = out_path / "images"
    masks_dir = out_path / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    df_src = pd.read_csv(contract_csv)
    rng = np.random.default_rng(seed)

    # Edit distribution: 1/3 splice, 1/3 copymove, 1/3 erase
    n_per_kind = n_edit // 3
    kinds = ["splice"] * n_per_kind + ["copymove"] * n_per_kind + ["erase"] * (n_edit - 2 * n_per_kind)
    rng.shuffle(kinds)

    num_samples = min(n_edit, len(df_src))
    sampled_indices = rng.choice(len(df_src), size=num_samples, replace=False)

    forgery_rows = []

    for i, idx in enumerate(sampled_indices):
        src_row = df_src.iloc[idx]
        src_id = str(src_row["id"])
        src_split = str(src_row["split"])
        src_img_p = Path(src_row["image_path"])

        if not src_img_p.exists():
            continue

        with Image.open(src_img_p) as im:
            img = np.array(im.convert("RGB"))

        # Pick donor image for potential splice
        donor_idx = (idx + 1) % len(df_src)
        donor_p = Path(df_src.iloc[donor_idx]["image_path"])
        donor_img = None
        if donor_p.exists():
            with Image.open(donor_p) as dim:
                donor_img = np.array(dim.convert("RGB"))

        # 1. Generate Edited Twin
        edit_kind = kinds[i]
        edited_img, edit_mask, edit_bbox = make_edit(img, donor_img, kind=edit_kind, rng=rng)

        edit_id = f"forge_edit_{i:04d}"
        edit_img_p = images_dir / f"{edit_id}.jpg"
        edit_mask_p = masks_dir / f"{edit_id}_mask.png"

        Image.fromarray(edited_img).save(edit_img_p, "JPEG", quality=95)
        Image.fromarray(edit_mask).save(edit_mask_p, "PNG")

        forgery_rows.append({
            "id": edit_id,
            "source_post_id": src_id,
            "title": src_row["title"],
            "body": src_row.get("body", ""),
            "image_path": str(edit_img_p.resolve()),
            "mask_path": str(edit_mask_p.resolve()),
            "edit_type": edit_kind,
            "bbox": str(edit_bbox),
            "label6": 3,  # Manipulated Content
            "label2": 0,  # Fake / Manipulated
            "source": src_row["source"],
            "cluster_id": src_row["cluster_id"],
            "split": src_split,  # Inherit split
        })

        # 2. Generate Untouched Twin
        if i < n_clean:
            clean_img, clean_mask, clean_bbox = make_edit(img, None, kind="none", rng=rng)
            clean_id = f"forge_clean_{i:04d}"
            clean_img_p = images_dir / f"{clean_id}.jpg"
            clean_mask_p = masks_dir / f"{clean_id}_mask.png"

            Image.fromarray(clean_img).save(clean_img_p, "JPEG", quality=95)
            Image.fromarray(clean_mask).save(clean_mask_p, "PNG")

            forgery_rows.append({
                "id": clean_id,
                "source_post_id": src_id,
                "title": src_row["title"],
                "body": src_row.get("body", ""),
                "image_path": str(clean_img_p.resolve()),
                "mask_path": str(clean_mask_p.resolve()),
                "edit_type": "none",
                "bbox": str(clean_bbox),
                "label6": 0,  # True / Pristine
                "label2": 1,  # Genuine
                "source": src_row["source"],
                "cluster_id": src_row["cluster_id"],
                "split": src_split,  # Inherit split
            })

    forgery_df = pd.DataFrame(forgery_rows)
    csv_out = out_path / "forgery_contract.csv"
    forgery_df.to_csv(csv_out, index=False)
    print(f"Generated forgery dataset: {len(forgery_df)} samples at {csv_out}")
    return forgery_df


def build_swapped_pairs(
    contract_csv: str | Path,
    out_csv: str | Path,
    n: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Synthesize matched and swapped image-caption pairs with cluster leakage protection.

    - 50% match = 1 (original matching post).
    - 50% match = 0 (headline paired with different image, preferring same subreddit, distinct cluster).
    - Never pairs across cluster boundaries into test sets (train image clusters cannot appear in test swapped pairs).
    - Columns: id, title_post_id, image_post_id, match, split.

    Args:
        contract_csv: Input posts DataFrame/CSV path.
        out_csv: Output CSV destination.
        n: Total number of pairs to produce.
        seed: Random seed.

    Returns:
        pd.DataFrame: Swapped pairs DataFrame.
    """
    df = pd.read_csv(contract_csv)
    rng = np.random.default_rng(seed)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_matched = n // 2
    n_swapped = n - n_matched

    pairs = []

    # 1. Matched pairs (match = 1)
    matched_indices = rng.choice(len(df), size=min(n_matched, len(df)), replace=False)
    for idx in matched_indices:
        row = df.iloc[idx]
        pairs.append({
            "id": f"pair_match_{len(pairs):04d}",
            "title_post_id": str(row["id"]),
            "image_post_id": str(row["id"]),
            "match": 1,
            "split": str(row["split"]),
        })

    # Clusters by split
    train_clusters = set(df[df["split"] == "train"]["cluster_id"])

    # 2. Swapped pairs (match = 0)
    # Prefer same subreddit, different cluster ID, strictly respecting split isolation
    for _ in range(n_swapped):
        title_idx = int(rng.integers(0, len(df)))
        title_row = df.iloc[title_idx]
        title_split = str(title_row["split"])
        title_cluster = title_row["cluster_id"]
        title_source = title_row["source"]

        # Filter candidate image posts
        candidates = df[
            (df["cluster_id"] != title_cluster) &
            (df["id"] != title_row["id"])
        ]

        if title_split == "test":
            # Leakage rule: NEVER let an image cluster used in train appear in a test swapped pair
            candidates = candidates[~candidates["cluster_id"].isin(train_clusters)]

        # Prefer same source
        same_source = candidates[candidates["source"] == title_source]
        if len(same_source) > 0:
            chosen_img_row = same_source.sample(n=1, random_state=int(rng.integers(0, 100000))).iloc[0]
        elif len(candidates) > 0:
            chosen_img_row = candidates.sample(n=1, random_state=int(rng.integers(0, 100000))).iloc[0]
        else:
            chosen_img_row = df.iloc[(title_idx + 1) % len(df)]

        pairs.append({
            "id": f"pair_swap_{len(pairs):04d}",
            "title_post_id": str(title_row["id"]),
            "image_post_id": str(chosen_img_row["id"]),
            "match": 0,
            "split": title_split,  # Inherits split of title post
        })

    swapped_df = pd.DataFrame(pairs)
    swapped_df.to_csv(out_path, index=False)
    print(f"Generated {len(swapped_df)} swapped pairs at {out_path}")
    return swapped_df


def generate_forge_grid_figure(
    forgery_df: pd.DataFrame,
    out_path: str | Path = "docs/fig/forge_examples.png",
) -> None:
    """Generate and save a 2x4 visual inspection grid (Original, Edited, Mask, Overlay).

    Args:
        forgery_df: Forgery DataFrame with image_path, mask_path, edit_type.
        out_path: Destination PNG filepath.
    """
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Pick 2 edited samples with distinct edit kinds
    edited_samples = forgery_df[forgery_df["edit_type"] != "none"]
    unique_kinds = edited_samples["edit_type"].unique()

    selected_rows = []
    for k in unique_kinds:
        selected_rows.append(edited_samples[edited_samples["edit_type"] == k].iloc[0])
        if len(selected_rows) == 2:
            break

    if len(selected_rows) < 2:
        selected_rows = [edited_samples.iloc[0], edited_samples.iloc[min(1, len(edited_samples) - 1)]]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    for row_idx, sample in enumerate(selected_rows):
        edit_img = Image.open(sample["image_path"]).convert("RGB")
        mask_img = Image.open(sample["mask_path"]).convert("L")

        edit_arr = np.array(edit_img)
        mask_arr = np.array(mask_img)

        # Approximate original by inpainting or neutral background if untouched twin exists
        overlay = edit_arr.copy()
        # Red highlight on edited pixels
        red_tint = np.zeros_like(edit_arr)
        red_tint[:, :, 0] = 255
        alpha = (mask_arr > 0)[:, :, None] * 0.45
        overlay = ((1.0 - alpha) * overlay + alpha * red_tint).astype(np.uint8)

        # Plot 4 columns
        axes[row_idx, 0].imshow(edit_arr)
        axes[row_idx, 0].set_title(f"Source Sample {row_idx + 1}")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(edit_arr)
        axes[row_idx, 1].set_title(f"Edited ({sample['edit_type']})")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(mask_arr, cmap="gray")
        axes[row_idx, 2].set_title("Ground-Truth Mask")
        axes[row_idx, 2].axis("off")

        axes[row_idx, 3].imshow(overlay)
        axes[row_idx, 3].set_title("Forgery Overlay")
        axes[row_idx, 3].axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved 2x4 visual inspection grid to {out_file}")
