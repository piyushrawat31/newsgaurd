# Dataset Card: NewsGuard Multimodal Datasets

## Overview
This document tracks datasets utilized in the NewsGuard prototype, class distributions, deduplication metrics, and documented biases.

## Sources & Licensing
- **Fakeddit**: Scraped from Reddit communities with 2-way, 3-way, and 6-way credibility labels.
  - *License*: Strictly non-commercial research use only.
  - *Download Date*: {{DOWNLOAD_DATE | 2026-10-17}}
  - *Location*: `data/raw/fakeddit/`
- **CASIA v2**: Tampered digital image set containing authentic and manipulated images (splicing and copy-move).
  - *License*: Academic research use only.
  - *Role*: **Test-only evaluation set**. Never used during training or threshold tuning.
- **Offline Synthetic Demo Set**:
  - *Location*: `data/demo/`
  - *Samples*: 120 posts, 10 exact planted duplicate images.

## Class Counts per Split (Fakeddit 6-Way)
| Split | True (0) | Satire (1) | Misleading (2) | Manipulated (3) | False Conn (4) | Imposter (5) | Total |
|---|---|---|---|---|---|---|---|
| Train (70%) | {{TRAIN_0 | 14}} | {{TRAIN_1 | 14}} | {{TRAIN_2 | 14}} | {{TRAIN_3 | 14}} | {{TRAIN_4 | 14}} | {{TRAIN_5 | 14}} | {{TRAIN_TOTAL | 84}} |
| Val (15%) | {{VAL_0 | 3}} | {{VAL_1 | 3}} | {{VAL_2 | 3}} | {{VAL_3 | 3}} | {{VAL_4 | 3}} | {{VAL_5 | 3}} | {{VAL_TOTAL | 18}} |
| Test (15%) | {{TEST_0 | 3}} | {{TEST_1 | 3}} | {{TEST_2 | 3}} | {{TEST_3 | 3}} | {{TEST_4 | 3}} | {{TEST_5 | 3}} | {{TEST_TOTAL | 18}} |

## Deduplication & Leakage Safeguards
- **Perceptual Hash Clustering**: Computed via `imagehash.phash` using inverted prefix bucketing over 8 sub-blocks to achieve sub-quadratic comparison over large image collections.
- **Clustering Rule**: Images with Hamming distance $\le 6$ are grouped into connected components.
- **Grouped Split**: Partitions data so that all members of an image cluster reside entirely within a single split (`train`, `val`, or `test`). No cluster ID spans multiple splits.
- **Title Normalization**: Exact duplicate normalized titles are removed prior to splitting.

## Known Gaps & Limitations
1. **Language**: English language content only.
2. **Platform Bias**: Content sourced solely from Reddit; distributions reflect Reddit posting culture and demographic skew.
3. **Label Noise**: Fakeddit labels are derived from subreddit origins rather than individual investigative fact-checks.
4. **Synthetic vs Real Edits**: Synthetic forgeries (splicing, copy-move, erase) exhibit sharper statistical boundaries than skilled real-world retouches.
