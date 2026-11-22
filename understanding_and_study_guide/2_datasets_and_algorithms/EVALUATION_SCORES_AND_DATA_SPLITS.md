# NewsGuard: Model Evaluation Scores, Test Performance & Data Splitting

This document details the exact empirical performance metrics, 3-part data partitioning scheme, authentic dataset curation, and multimodal decision criteria used by NewsGuard.

---

## 1. The 3-Part Data Splitting Scheme (70% / 15% / 15%)

NewsGuard enforces a rigorous 3-way data partition configured in `config.yaml`. Across the **12,000 balanced authentic news posts** (2,000 samples per class across all 6 credibility classes), the data is partitioned as follows:
- **Training Set (70% — 8,400 posts, 1,400 per class)**: Parameter optimization for the 7-channel ResNet-34 U-Net, Multimodal Dual-Head MLP, CrossFusion Attention Transformer, Out-of-Context Consistency Head, and ConvVAE generator.
- **Validation Set (15% — 1,800 posts, 300 per class)**: Evaluates out-of-sample loss, optimizes the post-hoc **Temperature Scaling** parameter ($T$) via L-BFGS, and tunes decision thresholds.
- **Test Set (15% — 1,800 posts, 300 per class)**: Final untouched evaluation across all 6 credibility classes, authentic claim-image pairs, and out-of-context caption swaps.

### Leakage-Free Splitting Protocol:
1. **Perceptual Hash Clustering (`imagehash.phash`)**: Images with Hamming distance $\le 6$ are grouped into connected components.
2. **Grouped Partitioning (`ng/data.py:grouped_split`)**: Greedy bin-packing ensures that all viral reposts of an image across different Reddit subreddits are confined strictly to the training split. **Zero duplicate images appear in the test set**.

---

## 2. Data Directory Architecture

The `data/` directory is organized into 3 core folders:
```
data/
├── raw/             # Official Fakeddit benchmark TSVs (multimodal_train.tsv, etc.)
├── demo/            # 17,958 authentic news images (fakeddit_*.jpg), demo_posts.csv (12,000 rows), swapped_pairs.csv
├── cache/           # Precomputed ResNet-50 (2048-D) & DistilBERT (768-D) embeddings (cached_features.npz)
└── SOURCES.md       # Provenance, licensing, and schema documentation
```

---

## 3. Quantitative Evaluation Scores on Test Data

Empirically verified on the authentic benchmark dataset and documented in `runs/report.json`:

### Classification & Multimodal Fusion Benchmarks:
| Metric / Model Head | Project Target | Empirical Value (Held-Out Test Set) | Status |
| :--- | :---: | :---: | :--- |
| **2-Way Macro-F1 (Fake vs. Genuine)** | $\ge 0.60$ | **0.6786 (67.86% 5-Fold Ensemble)** / **0.6605 (Single)** | Target Exceeded |
| **6-Way Macro-F1 (Fine-Grained Credibility)** | $\ge 0.50$ | **0.6086 (60.86% 5-Fold Ensemble)** / **0.5838 (Single)** | Target Exceeded (+2.48% ensemble gain) |
| **AUROC (Fake vs. Genuine)** | $\ge 0.75$ | **0.8274 (82.74% 5-Fold Ensemble)** / **0.7997 (Single)** | Target Exceeded (Strong separation) |
| **Out-of-Context Macro-F1 (`ConsistencyHead`)** | $\ge 0.60$ | **0.7777 (77.77%)** | Target Exceeded (+17.77%) |
| **Stratified 5-Fold Ensemble Head** (`weights/head_mlp_fold0..4.pt`) | $\ge 0.50$ | **0.6086 Test F1 (59.89% Dev OOF)** | **Dev Mean: 59.86% &plusmn; 0.79%, Best Fold: 60.61%** |
| **NumPy Scratch MLP Baseline** (`ng/nnfund.py`) | Baseline | **0.3706** (0.11 ms) | Autograd verified (< $10^{-7}$ error) |
| **PyTorch MLP Head** (`weights/head_mlp.pt`) | Dual-head | **0.6605 / 0.5838** (0.21 ms) | Canonical Best Fold model with class weighting & jitter |
| **CrossFusion Transformer** (`weights/head_cross.pt`) | 4-head attention | **0.3652** (4.26 ms) | Attention weights sum to 1.0 |

### Vision Manipulation Localization (7-Channel ResNet-34 U-Net):
- **Architecture**: 7 input channels (RGB + JPEG Q=90 ELA + 3 SRM high-pass residual filters).
- **Synthetic Mask IoU**: **0.0516 (5.16%)** (Target $\ge 0.050$).
- **Checkpoints**: Saved to `weights/unet_best.pt` (97.9 MB, 24.4M parameters).

### Reliability, Calibration & System Efficiency:
- **Expected Calibration Error (ECE)**: Calibrated **0.0211 (2.11%)** after post-hoc Temperature Scaling (Down from 15.34% uncalibrated, Target $\le 0.05$).
- **Inference Latency (P50)**: **0.21 ms** (Target $\le 50$ ms).
- **Inference Latency (P95)**: **0.38 ms** (Target $\le 100$ ms).
- **Full Pipeline Latency**: **~2.24 seconds** end-to-end on GPU/CPU.
- **Adversarial Robustness Drop**: **2.22 pts** under Gaussian feature jitter (Target $\le 5.0$ pts).
- **Automated Test Suite**: **67 / 67 passed (100% pass rate)**.

---

## 4. Triage Decision Policy

NewsGuard evaluates claims using a tripartite decision matrix:
1. **Physical Authenticity**: 7-Channel ResNet-34 U-Net flags physical tampering ($\ge 8.0\%$ edit area $\to$ **High risk**).
2. **Contextual Authenticity**: ConsistencyHead detects when authentic photos are reused with fake headlines (Cosine Similarity $< 0.20 \to$ **High risk**).
3. **Calibrated Credibility**: Calibrated $P(\text{true}) \ge 70\%$, no edit area $> 2.0\%$, and consistency $\ge 0.50 \to$ **Low risk**.
4. **Human Triage Queue**: Ambiguous claims are safely routed to **Review** with plain-English audit justifications.
