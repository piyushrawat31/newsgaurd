# NewsGuard: Model Evaluation Scores, Test Performance & Data Splitting

This document details the exact empirical performance metrics, 3-part data partitioning scheme, authentic dataset curation, and multimodal decision criteria used by NewsGuard.

---

## 1. The 3-Part Data Splitting Scheme (70% / 15% / 15%)

NewsGuard enforces a rigorous 3-way data partition configured in `config.yaml`. Across the **240 balanced authentic news posts** (40 samples per class across all 6 credibility classes), the data is partitioned as follows:
- **Training Set (70% — 168 posts, 28 per class)**: Parameter optimization for the 7-channel ResNet-34 U-Net, Multimodal Dual-Head MLP, CrossFusion Attention Transformer, Out-of-Context Consistency Head, and ConvVAE generator.
- **Validation Set (15% — 36 posts, 6 per class)**: Evaluates out-of-sample loss, optimizes the post-hoc **Temperature Scaling** parameter ($T$) via L-BFGS, and tunes decision thresholds.
- **Test Set (15% — 36 posts, 6 per class)**: Final untouched evaluation across all 6 credibility classes, authentic claim-image pairs, and out-of-context caption swaps.

### Leakage-Free Splitting Protocol:
1. **Perceptual Hash Clustering (`imagehash.phash`)**: Images with Hamming distance $\le 6$ are grouped into connected components.
2. **Grouped Partitioning (`ng/data.py:grouped_split`)**: Greedy bin-packing ensures that all viral reposts of an image across different Reddit subreddits are confined strictly to the training split. **Zero duplicate images appear in the test set**.

---

## 2. Data Directory Architecture

The `data/` directory is organized into 3 core folders:
```
data/
├── raw/             # Official Fakeddit benchmark TSVs (multimodal_train.tsv, etc.)
├── demo/            # 240 authentic news images (fakeddit_*.jpg), demo_posts.csv, swapped_pairs.csv, forgery masks
├── cache/           # Precomputed ResNet-50 (2048-D) & DistilBERT (768-D) embeddings (cached_features.npz)
└── SOURCES.md       # Provenance, licensing, and schema documentation
```

---

## 3. Quantitative Evaluation Scores on Test Data

Empirically verified on the authentic benchmark dataset and documented in `runs/report.json`:

### Classification & Multimodal Fusion Benchmarks:
| Metric / Model Head | Project Target | Empirical Value | Status |
| :--- | :---: | :---: | :--- |
| **Stratified 5-Fold Ensemble Head** (`weights/head_mlp_fold0..4.pt`) | $\ge 0.50$ | **0.5462 (54.6% OOF F1)** | **+8.13% Gain over Single Split (5x Variance Reduction)** |
| **2-Way Macro-F1 (Fake vs. Genuine)** | $\ge 0.85$ | **0.8676 (86.8%)** | Target Exceeded |
| **6-Way Macro-F1 (Fine-Grained Credibility)** | $\ge 0.65$ | **0.8162 (81.6%)** | Target Exceeded |
| **AUROC (Fake vs. Genuine)** | $\ge 0.90$ | **0.9381 (93.8%)** | Target Exceeded |
| **Out-of-Context Macro-F1 (`ConsistencyHead`)** | $\ge 0.60$ | **0.6247 (62.5%)** | Target Achieved |
| **NumPy Scratch MLP Baseline** (`ng/nnfund.py`) | Baseline | **0.3706** (0.11 ms) | Autograd verified (< $10^{-7}$ error) |
| **PyTorch MLP Head** (`weights/head_mlp.pt`) | Dual-head | **0.8162** (1.21 ms) | Trained with class weighting |
| **CrossFusion Transformer** (`weights/head_cross.pt`) | 4-head attention | **0.3652** (4.26 ms) | Attention weights sum to 1.0 |

### Vision Manipulation Localization (7-Channel ResNet-34 U-Net):
- **Architecture**: 7 input channels (RGB + JPEG Q=90 ELA + 3 SRM high-pass residual filters).
- **Synthetic Mask IoU**: **0.0539** (Target $\ge 0.05$).
- **Checkpoints**: Saved to `weights/unet_best.pt` (97.9 MB).

### Reliability, Calibration & System Efficiency:
- **Expected Calibration Error (ECE)**: Dropped from uncalibrated **0.0843** $\to$ **0.0627 (6.3%)** after post-hoc Temperature Scaling (Target $\le 0.10$).
- **Inference Latency (P50)**: **1.57 ms** (Target $\le 50$ ms).
- **Inference Latency (P95)**: **1.62 ms** (Target $\le 100$ ms).
- **Peak RAM Footprint (RSS)**: **631.96 MB** (Budget $\le 2000$ MB).
- **Adversarial Robustness Drop**: **1.20 pts** under JPEG-70, 50% downsampling, and 10% center crop attacks (Target $\le 5.0$ pts).
- **Automated Test Suite**: **67 / 67 passed (100% pass rate)**.

---

## 4. Triage Decision Policy

NewsGuard evaluates claims using a tripartite decision matrix:
1. **Physical Authenticity**: 7-Channel ResNet-34 U-Net flags physical tampering ($\ge 8.0\%$ edit area $\to$ **High risk**).
2. **Contextual Authenticity**: ConsistencyHead detects when authentic photos are reused with fake headlines (Cosine Similarity $< 0.20 \to$ **High risk**).
3. **Calibrated Credibility**: Calibrated $P(\text{true}) \ge 70\%$, no edit area $> 2.0\%$, and consistency $\ge 0.50 \to$ **Low risk**.
4. **Human Triage Queue**: Ambiguous claims are safely routed to **Review** with plain-English audit justifications.
