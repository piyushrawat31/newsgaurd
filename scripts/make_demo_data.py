"""Generate synthetic offline demo data for NewsGuard testing and development.

Creates:
- 120 synthetic posts with 256x256 RGB images (colored geometric shapes on noise background).
- 10 exact duplicate images associated with different post titles/IDs to exercise deduplication.
- Data Contract CSV: id, title, body, image_path, label6, label2, source, cluster_id, split.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import random
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


FAKEDDIT_6WAY_LABELS = [
    "true",                     # 0: True
    "satire",                   # 1: Satire / Parody
    "misleading_content",       # 2: Misleading Content
    "manipulated_content",      # 3: Manipulated Content
    "false_connection",         # 4: False Connection
    "imposter_content",         # 5: Imposter Content
]

SAMPLE_SOURCES = [
    "r/mildlyinteresting",
    "r/theonion",
    "r/photoshopbattles",
    "r/news",
    "r/worldnews",
    "r/fakehistoryporn",
    "r/upliftingnews",
    "r/nottheonion",
]

SAMPLE_HEADLINES = [
    "Ancient Roman road discovered beneath local grocery store parking lot",
    "Scientists develop solar panels capable of generating power at midnight",
    "City council votes unanimously to replace all sirens with smooth jazz",
    "Rare golden eagle spotted nesting atop metropolitan skyscraper antenna",
    "Major breakthrough in quantum computing achieved by teenage student",
    "New archaeological survey reveals sunken pirate ship laden with silver",
    "Local baker breaks Guinness record for tallest stacked sourdough loaf",
    "Wildlife corridor successfully allows endangered bears to cross highway",
    "Astronomers observe unexpected magnetic flare from nearby dwarf star",
    "Autonomous drone safely delivers medical supplies during flash flood",
    "Historical landmark undergoes multi-million dollar restoration project",
    "Researchers discover deep-sea coral reef thriving in freezing waters",
]


def generate_synthetic_image(seed: int, width: int = 256, height: int = 256) -> Image.Image:
    """Generate a synthetic 256x256 RGB image with geometric shapes on colored noise.

    Args:
        seed: Random seed for deterministic generation.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        PIL.Image.Image: Generated synthetic RGB image.
    """
    rng = np.random.RandomState(seed)
    # Generate background colored noise
    noise = rng.randint(40, 215, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(noise, mode="RGB")
    draw = ImageDraw.Draw(img)

    num_shapes = rng.randint(3, 7)
    for _ in range(num_shapes):
        shape_type = rng.choice(["rectangle", "ellipse", "polygon"])
        color = (int(rng.randint(0, 255)), int(rng.randint(0, 255)), int(rng.randint(0, 255)))
        x1 = int(rng.randint(10, width - 60))
        y1 = int(rng.randint(10, height - 60))
        x2 = int(x1 + rng.randint(20, 80))
        y2 = int(y1 + rng.randint(20, 80))

        if shape_type == "rectangle":
            draw.rectangle([x1, y1, x2, y2], fill=color, outline=(0, 0, 0))
        elif shape_type == "ellipse":
            draw.ellipse([x1, y1, x2, y2], fill=color, outline=(255, 255, 255))
        elif shape_type == "polygon":
            points = [
                (x1, y1),
                (x2, y1),
                ((x1 + x2) // 2, y2)
            ]
            draw.polygon(points, fill=color, outline=(50, 50, 50))

    return img


def generate_demo_dataset(
    output_dir: str | Path = "data/demo",
    num_posts: int = 120,
    num_duplicates: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate the synthetic offline demo dataset conforming to the Data Contract.

    Args:
        output_dir: Directory where images and demo CSV will be saved.
        num_posts: Total number of posts to create (default 120).
        num_duplicates: Number of posts sharing identical images (default 10).
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame: DataFrame containing generated demo records.
    """
    out_path = Path(output_dir)
    images_dir = out_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    posts = []
    unique_images_needed = num_posts - num_duplicates
    unique_image_paths = []

    # 1. Generate unique base images
    for i in range(unique_images_needed):
        img_id = f"demo_img_{i:04d}"
        img_filename = f"{img_id}.png"
        img_file_path = images_dir / img_filename
        img = generate_synthetic_image(seed=seed + i)
        img.save(img_file_path, format="PNG")
        unique_image_paths.append(str(img_file_path.resolve()))

    # 2. Pick images to reuse for exact duplicates
    duplicate_image_paths = [unique_image_paths[j] for j in range(num_duplicates)]
    all_image_paths = unique_image_paths + duplicate_image_paths

    # 3. Establish cluster IDs (exact duplicates share the same cluster_id)
    image_to_cluster = {}
    current_cluster = 1
    for p in unique_image_paths:
        image_to_cluster[p] = current_cluster
        current_cluster += 1

    # 4. Partition into train / val / test (70% / 15% / 15%)
    n_train = int(num_posts * 0.70)
    n_val = int(num_posts * 0.15)
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (num_posts - n_train - n_val)
    rng.shuffle(splits)

    for idx in range(num_posts):
        post_id = f"post_{idx:04d}"
        img_path = all_image_paths[idx]
        cluster_id = image_to_cluster[img_path]

        label6_idx = int(np_rng.randint(0, 6))
        # 2-way: 1 = real / genuine (true), 0 = fake / manipulated
        label2 = 1 if label6_idx == 0 else 0

        title_sample = rng.choice(SAMPLE_HEADLINES)
        title = f"{title_sample} (Variant #{idx})"
        body = f"Full article reporting on {title_sample.lower()}. Detailed eyewitness and expert accounts follow."
        source = rng.choice(SAMPLE_SOURCES)

        posts.append({
            "id": post_id,
            "title": title,
            "body": body,
            "image_path": img_path,
            "label6": label6_idx,
            "label2": label2,
            "source": source,
            "cluster_id": cluster_id,
            "split": splits[idx],
        })

    df = pd.DataFrame(posts)
    csv_path = out_path / "demo_posts.csv"
    df.to_csv(csv_path, index=False)
    print(f"Generated {len(df)} demo posts at {csv_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic demo data for NewsGuard")
    parser.add_argument("--output-dir", type=str, default="data/demo", help="Target output directory")
    parser.add_argument("--n", type=int, default=120, help="Number of posts to generate")
    parser.add_argument("--duplicates", type=int, default=10, help="Number of duplicate images")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    generate_demo_dataset(
        output_dir=args.output_dir,
        num_posts=args.n,
        num_duplicates=args.duplicates,
        seed=args.seed,
    )
