# Dataset Card: NewsGuard Multimodal Datasets

## Data Contract Schema
All ingested and synthesized datasets must conform to the unified CSV schema:
- `id` (str): Unique post identifier.
- `title` (str): Headline text.
- `body` (str, optional): Article body or submission selftext.
- `image_path` (str): Local path to RGB image file.
- `label6` (int/str): 6-way classification label (0 to 5 in Fakeddit).
- `label2` (int): Binary label (1 = real/genuine, 0 = fake/manipulated).
- `source` (str): Subreddit or publication source.
- `cluster_id` (int): Perceptual hash cluster ID (pHash Hamming distance <= 6).
- `split` (str): `train` (70%), `val` (15%), or `test` (15%).

### Forgery Rows (Augmented)
- `mask_path` (str): Ground-truth binary segmentation mask (1 = forged pixel, 0 = pristine).
- `edit_type` (str): `none`, `splice`, `copymove`, or `erase`.
- `bbox` (str): `[x1, y1, x2, y2]` bounding coordinates.

### Swapped-Pair Rows
- `id` (str): Pair identifier.
- `title_post_id` (str): Source post ID for headline text.
- `image_post_id` (str): Source post ID for image.
- `match` (int): 1 = original context, 0 = out-of-context mismatch.
- `split` (str): Inherited split partition.

## Data Sources
- **Demo Data**: Procedural synthetic shapes and noise generated offline (`data/demo/`).
- **Fakeddit**: Multi-modal dataset scraped from Reddit. Research use only.
- **CASIA v2**: Test-only benchmark for digital image splicing and copy-move forgeries.
