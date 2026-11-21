# Dataset Card: NewsGuard Multimodal Datasets

## Overview
This document tracks datasets utilized in the NewsGuard prototype, class distributions, deduplication metrics, and documented biases. All training and evaluation are conducted strictly on authentic real-world news photos and headlines.

## Sources & Licensing
- **Fakeddit**: Scraped from Reddit communities with 2-way, 3-way, and 6-way credibility labels.
  - *License*: Strictly non-commercial research use only.
  - *Location*: `data/raw/fakeddit/` (TSVs) and `data/demo/images/` (240 authentic photos `fakeddit_*.jpg`).
- **CASIA v2**: Tampered digital image set containing authentic and manipulated images (splicing and copy-move).
  - *License*: Academic research use only.
  - *Role*: **Test-only evaluation set**. Never used during training or threshold tuning.
- **Offline Operational Dataset**:
  - *Location*: `data/demo/`
  - *Images*: 240 authentic news images (`fakeddit_0.jpg` to `fakeddit_239.jpg`) downloaded directly from source URLs, balanced across all 6 classes (40 per class).
  - *Out-of-Context Benchmark*: `data/demo/swapped_pairs.csv` with 168 matched vs. swapped headline-image pairs.
  - *Synthetic Shapes Policy*: All procedural synthetic shapes (`rich_img_*.png`, `demo_img_*.png`) have been completely removed.

## Class Counts per Split (Fakeddit 6-Way Balanced Partition)
| Split | True (0) | Satire (1) | Misleading (2) | Manipulated (3) | False Conn (4) | Imposter (5) | Total |
|---|---|---|---|---|---|---|---|
| Train (70%) | 28 | 28 | 28 | 28 | 28 | 28 | **168** |
| Val (15%) | 6 | 6 | 6 | 6 | 6 | 6 | **36** |
| Test (15%) | 6 | 6 | 6 | 6 | 6 | 6 | **36** |
| **Total** | **40** | **40** | **40** | **40** | **40** | **40** | **240** |

## Deduplication & Leakage Safeguards
- **Perceptual Hash Clustering**: Computed via `imagehash.phash` using inverted prefix bucketing over 8 sub-blocks to achieve sub-quadratic comparison over image collections.
- **Clustering Rule**: Images with Hamming distance $\le 6$ are grouped into connected components.
- **Grouped Split**: Partitions data so that all members of an image cluster reside entirely within a single split (`train`, `val`, or `test`). No cluster ID spans multiple splits.
- **Title Normalization**: Exact duplicate normalized titles are removed prior to splitting.

## Known Gaps & Limitations
1. **Language**: English language content only.
2. **Platform Bias**: Content sourced solely from Reddit; distributions reflect Reddit posting culture and demographic skew.
3. **Label Noise**: Fakeddit labels are derived from subreddit origins rather than individual investigative fact-checks.
4. **Synthetic vs Real Edits**: Synthetic forgeries (splicing, copy-move, erase) exhibit sharper statistical boundaries than skilled real-world retouches.
