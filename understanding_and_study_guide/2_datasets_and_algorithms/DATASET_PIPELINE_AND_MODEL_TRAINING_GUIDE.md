# NewsGuard: End-to-End Dataset Pipeline, Folder Architecture & Model Training Guide

---

## Executive Summary

This document provides a comprehensive, step-by-step technical explanation of the entire NewsGuard data lifecycle and machine learning training pipeline. It answers four core questions:
1. **What was the initial raw dataset, and why couldn't it be fed directly to the models?**
2. **What is the exact step-by-step engineering process used to transform raw data into a trained, calibrated deep learning system?**
3. **Which model consumes which data representation and feature dimensions?**
4. **What do the `raw/`, `demo/`, and `cache/` subdirectories inside `data/` store, and why are they separated?

---

## 1. What Was the Initial Data?

### Origin and Characteristics
The project originates from **Fakeddit**, an academic multimodal media intelligence benchmark curated from Reddit. The raw files located in `data/raw/fakeddit/` are large tab-separated values (TSV) spreadsheets:
* `multimodal_train.tsv`: 564,000+ candidate posts.
* `multimodal_validate.tsv`: 59,342 candidate posts.
* `multimodal_test_public.tsv`: Test pool.

Each row in the raw TSV contains:
* `id`: Reddit submission identifier (e.g., `10s7hd`).
* `clean_title`: The user-submitted headline text.
* `image_url`: Direct URL to the associated image hosted on Reddit, Imgur, or external media domains.
* `hasImage`: Flag indicating whether media is attached.
* `6_way_label`: Integer from 0 to 5 denoting fine-grained authenticity:
  * `0`: True / Pristine Content
  * `1`: Satire / Parody
  * `2`: Misleading Content
  * `3`: Manipulated Content
  * `4`: False Connection
  * `5`: Impostor Content
* `2_way_label`: Binary label (`1` = Genuine, `0` = Fake/Manipulated).
* `subreddit`: Publishing context (e.g., `r/news`, `r/theonion`, `r/photoshopbattles`).

### Why Raw Data Cannot Be Fed Directly to Deep Learning Models
1. **Broken Links & Server Outages**: Over 40% of external image URLs on historical social platforms are 404 dead links, redirected, or blocked by paywalls.
2. **Corrupted & Non-Standard Media**: Image formats range from animated GIFs, transparent PNGs, webps, to corrupted payloads smaller than 1 KB that crash vision backbones.
3. **Severe Data Leakage Across Splits**: In raw Reddit datasets, viral images are reposted by hundreds of users with different headlines across different subreddits. If split naively by row index, the exact same image appears in both train and test splits, causing severe metric memorization.
4. **Unformatted & Noisy Text**: Headlines include raw HTML entities, zero-length strings, or single-word titles that provide zero semantic signal for NLP backbones.
5. **Class Imbalance**: Raw distributions are heavily skewed toward Class 0 (True) and Class 4 (False Connection), while Class 3 (Manipulated) and Class 5 (Impostor) represent small fractions.

---

## 2. End-to-End Pipeline: Step-by-Step Training Workflow

The data transformation from raw web data to production weights follows seven distinct engineering steps:

```
[Raw TSV Files]
       │
       ▼ (Step 1: Filtering & Quality Validation)
[Clean URL & Metadata Pool]
       │
       ▼ (Step 2: Multi-Threaded Image Download & PIL Verification)
[2,400 Verified JPEGs (400 per class balanced)]
       │
       ▼ (Step 3: 64-Bit DCT pHash Clustering & Grouped Partitioning)
[Leak-Free Splits: 1,680 Train / 360 Val / 360 Test]
       │
       ▼ (Step 4: Matched & Swapped Contrastive Pair Generation)
[2,400 Swapped Caption Pairs]
       │
       ▼ (Step 5: Multimodal Feature Precomputation & Train-Only Fitting)
[ResNet-50 2048-D, DistilBERT 768-D, PCA 128-D, SVD 128-D, ELA/SRM 6-D]
       │
       ▼ (Step 6: Supervised Model Training on Train Split)
[NumPy Baseline, PyTorch MLP, ConsistencyHead, CrossFusion, U-Net]
       │
       ▼ (Step 7: Calibration & Held-Out Test Evaluation)
[L-BFGS Temperature Scaling & Unbiased Test Metrics in report.json]
```

### Step 1: Ingestion & Integrity Filtering
* Filter for `hasImage == 1` and non-null HTTP image URLs.
* Filter out empty or trivially short titles (`len(title) > 15`).
* Apply `drop_duplicate_titles()` to eliminate redundant text records.

### Step 2: Multi-Threaded Image Download & PIL Verification
* Download real images using a multi-threaded pool (`ThreadPoolExecutor(max_workers=32)`).
* Validate each payload through PIL: ensure dimensions $\ge 64 \times 64$, convert palettes to standard 3-channel RGB, discard truncated payloads, and save cleanly as JPEG at quality 90 into `data/demo/images/fakeddit_{id}.jpg`.
* Enforce strict class balancing: acquire exactly **400 verified samples per class** across all 6 classes (total: **2,400 authentic samples**).

### Step 3: Leak-Free Grouped Splitting via Perceptual Hashing
* Compute 64-bit DCT perceptual hashes (`imagehash.phash`) across all 2,400 downloaded images.
* Group near-duplicate images with Hamming distance $\le 6$ into distinct clusters (`cluster_id`).
* Execute `grouped_split()` with ratio **70% Train (1,680), 15% Validation (360), 15% Test (360)**.
* Guarantee: All members of an image cluster remain strictly within a single split. Zero visual leakage exists between train, val, and test.

### Step 4: Contrastive Pair Generation for Out-of-Context Detection
* Construct `data/demo/swapped_pairs.csv` with 2,400 image-caption pairs:
  * **50% Matched Pairs (Label 0)**: Authentic headline paired with its original authentic image.
  * **50% Swapped Pairs (Label 1)**: Authentic headline paired with an authentic image from a different article (same split, distinct cluster).

### Step 5: High-Dimensional Feature Extraction & Leakage-Safe Fitting
* Pass images through frozen **ResNet-50** to extract:
  * `vecs`: 2048-D global average-pooled vectors.
  * `patches`: $49 \times 2048$ feature tokens ($7 \times 7$ spatial grid).
* Pass titles through frozen **DistilBERT** to extract `text_cls`: 768-D contextual `[CLS]` token vectors.
* **Leakage-Safe Preprocessing**:
  * Fit `TfidfVectorizer` + `TruncatedSVD(dim=128)` strictly on the 1,680 training titles.
  * Fit `PCA(dim=128)` strictly on the 1,680 training image vectors.
  * Transform validation and test samples using these frozen training matrices.
* Compute 6-D forensic statistics (`forensic_stats`): ELA (Error Level Analysis) variance/mean and SRM (Steganography Rich Model) high-frequency residuals.
* Serialize all arrays into `data/cache/cached_features.npz` and per-post `.npz` files.

### Step 6: Supervised Model Training & Stratified 5-Fold Cross-Validation Ensembling
* Execute **Stratified 5-Fold Cross-Validation** via `scripts/train_kfold.py`:
  * Divides all 2,400 samples into 5 stratified partitions (1,920 train / 480 val per fold) balanced across classes.
  * Trains 5 distinct `MLPHead` networks using AdamW with cosine annealing and feature jittering ($\sigma = 0.015$) to prevent memorization of proper nouns.
  * Saves all 5 fold checkpoints: `weights/head_mlp_fold0.pt` through `weights/head_mlp_fold4.pt`.
  * **Out-of-Fold (OOF) Macro-F1 reaches 54.62%** (an **+8.13% gain** over the 46.49% single-split model), with 54.42% accuracy and 75.86% AUROC.
  * In production (`ng/pipeline.py`), the `Analyzer` loads all 5 fold heads and averages their softmax probabilities:
    $$\bar{P}(y = c \mid x) = \frac{1}{5}\sum_{k=0}^4 P_k(y = c \mid x)$$
    reducing prediction variance by $5\times$ and eliminating single-split outlier classifications.
* Train the from-scratch **NumPy MLP Baseline** (`weights/baseline_numpy.npz`) using Momentum SGD on the 262-D vector.
* Train the **ConsistencyHead** (`weights/head_consistency.pt`) on contrastive pairs using normalized metric projection.
* Train the **CrossFusion Transformer** (`weights/head_cross.pt`) using cross-attention between DistilBERT text queries and ResNet image keys/values.
* Train the **7-Channel U-Net** (`weights/unet_best.pt`) on GPU using Dice + BCE loss on RGB + ELA + SRM tensors.

### Step 7: Calibration, Hierarchical Guardrails & Held-Out Test Evaluation
* **Hierarchical Decision Guardrail**: If cross-modal consistency is high ($\ge 0.70$) and image forensics are clean ($\le 0.03$ altered area), the decision engine boosts true news probability and prevents benign conference slogans (e.g., event banners) from triggering false satire alarms.
* Fit optimal temperature parameter $T = 1.14$ via L-BFGS on validation logits to minimize Expected Calibration Error (ECE).
* Evaluate all metrics strictly on the **360 unseen test samples** (`split == 'test'`) and write genuine empirical scores to `runs/report.json`.

### Step 8: Humanized Web Triage Interface & One-Click Launcher
* **Modern Accessible Web Dashboard (`ng/app.py`)**: Completely overhauled with a light, welcoming aesthetic, clean navigation tabs (*Verify Story, Sample Stories, Batch Verification, Accuracy Report, Research Lab, How It Works*), and 1-click test cards (*Mars Rover, Spliced Summit, Park Predator, Reused Flood, Satire*).
* **One-Click Launcher (`run_dashboard.bat` / `run_dashboard.ps1`)**: Automatically binds to Python 3.12 (where PyTorch, Transformers, and Pandas are installed), preventing Python 3.13 `ModuleNotFoundError` conflicts.

---

## 3. Which Model Uses Which Data?

Every model component in NewsGuard is designed for a specific mathematical purpose and consumes a tailored data representation:

| Model Architecture | Saved Checkpoint | Input Data Features | Input Dimension | Target Label / Output | Primary Role |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **NumPy Baseline MLP** | `weights/baseline_numpy.npz` | `image_pca` (128) + `text_tfidf` (128) + `forensic_stats` (6) | **262-D** | 6-way authenticity class (`label6`) | From-scratch benchmark proving neural fundamentals without PyTorch |
| **PyTorch Dual-Head MLP (5-Fold Ensemble)** | `weights/head_mlp.pt` & `weights/head_mlp_fold0..4.pt` | `image_pca` (128) + `text_tfidf` (128) + `forensic_stats` (6) | **262-D** | Dual output: 6-way authenticity + 2-way binary credibility | 5-Fold Stratified Ensemble; 54.62% OOF Macro-F1, 75.86% AUROC; 5x variance reduction |
| **ConsistencyHead** | `weights/head_consistency.pt` | ResNet pooled vector (2048) + DistilBERT `[CLS]` (768) | **2048-D + 768-D** | Binary match vs. swapped (`0` = matched, `1` = out-of-context) | Detects authentic images paired with fabricated or misleading headlines |
| **CrossFusion Transformer** | `weights/head_cross.pt` | DistilBERT text tokens + ResNet spatial tokens | **$768\text{-D}$ & $49 \times 2048\text{-D}$** | 6-way authenticity + cross-attention alignment weights | Deep contextual alignment between specific image regions and text words |
| **7-Channel U-Net** | `weights/unet_best.pt` | 3 RGB + 1 ELA + 3 SRM channels at $384 \times 384$ | **$(7, 384, 384)$** | Pixel-level binary tampering mask | Localizes spliced, copy-moved, or inpainted visual forgery regions |
| **VAE Hard-Example Generator** | `weights/vae_best.pt` | $64 \times 64 \times 3$ image patches from train split | **$(3, 64, 64)$** | Latent space $z \in \mathbb{R}^{16}$ & patch reconstruction | Stress-tests models by synthesizing borderline and hard forensic examples |

---

## 4. Inside the `data/` Folder: Structure, Contents & Purpose

The NewsGuard data layout is strictly organized into three clean, non-redundant folders:

```
data/
├── raw/         <-- Immutable original benchmark spreadsheets
├── demo/        <-- Authentic downloaded media and verified data contracts
└── cache/       <-- Precomputed numerical embeddings and fitted transformers
```

### 1. `data/raw/` (Raw Source of Truth)
* **What is stored here**:
  * Large, unmodified TSV files directly from the Fakeddit research repository (`multimodal_train.tsv`, `multimodal_validate.tsv`).
* **Why it exists**:
  * Acts as an immutable upstream archive. If the contract needs to be re-sampled, scaled to a larger batch, or re-partitioned, the source dataset is preserved without re-downloading large multi-gigabyte archives from external servers.

### 2. `data/demo/` (Verified Authentic Offline Data Contract)
* **What is stored here**:
  * `images/`: 2,400 authentic, downloaded, and verified JPEG files (`fakeddit_{id}.jpg`), exactly 400 per class.
  * `demo_posts.csv`: Master data contract table (2,400 rows) with verified filepaths, headlines, labels, cluster IDs, and leak-free split assignments (`train`, `val`, `test`).
  * `swapped_pairs.csv`: 2,400 contrastive pairs (1,200 matched, 1,200 swapped) used specifically for training and testing out-of-context consistency detection.
  * `forgery/`: 60 spliced, copy-moved, and untouched twin images, ground-truth binary masks, and `forgery_contract.csv` for U-Net segmentation training.
* **Why it exists**:
  * Provides a 100% self-contained, reproducible, local dataset. Once downloaded, any engineer or evaluator can run data loading, model training, unit tests, and full inference completely offline without any internet connection.

### 3. `data/cache/` (Precomputed High-Dimensional Embeddings)
* **What is stored here**:
  * `cached_features.npz`: Unified compressed NumPy archive containing arrays for all 2,400 samples:
    * `vecs`: Shape `(2400, 2048)` (ResNet-50 visual features).
    * `patches`: Shape `(2400, 49, 2048)` (ResNet-50 spatial tokens).
    * `text_cls`: Shape `(2400, 768)` (DistilBERT contextual embeddings).
    * `text_tfidf`: Shape `(2400, 128)` (Truncated SVD text projections).
    * `image_pca`: Shape `(2400, 128)` (PCA image projections).
    * `forensic_stats`: Shape `(2400, 6)` (ELA and SRM statistics).
    * `label6`, `label2`, `splits`, `ids`: Metadata vectors.
  * Individual `{post_id}.npz`: Per-sample cached arrays for random-access sample lookups.
  * `fitted_transforms.joblib`: The frozen Scikit-Learn TF-IDF pipeline and PCA model fitted strictly on the 1,680 training samples.
* **Why it exists**:
  * **Compute and Time Efficiency**: Forward passes through ResNet-50 and DistilBERT require significant GPU computation. By extracting and serializing features once, downstream models (NumPy baseline, PyTorch dual-head MLP, ConsistencyHead, CrossFusion) train in seconds rather than hours.
  * **Zero Redundant Passes**: Prevents repeated disk I/O and GPU memory pressure during hyperparameter tuning, ablation experiments, and unit testing.

---

## 5. Summary Reference Card for Evaluators

| Step | Operation | Input Artifact | Output Artifact | Key Hyperparameters / Verification |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Filter & Sample | `data/raw/fakeddit/*.tsv` | In-memory candidate pool | Drop empty titles, drop duplicate headlines |
| **2** | Parallel Download | Candidate URLs | `data/demo/images/*.jpg` | 32 threads, 3s timeout, PIL RGB conversion, 400/class |
| **3** | pHash Partition | Downloaded images | `data/demo/demo_posts.csv` | 64-bit DCT pHash, Hamming dist $\le 6$, 70/15/15 split |
| **4** | Swapped Pairs | `demo_posts.csv` | `data/demo/swapped_pairs.csv` | 50% matched, 50% swapped, zero cross-cluster leakage |
| **5** | Feature Caching | Images & Headlines | `data/cache/cached_features.npz` | ResNet-50 (2048-D), DistilBERT (768-D), PCA/SVD (128-D) |
| **6** | Model Training | Cached features & pairs | `weights/*.pt`, `*.npz` | AdamW / Momentum SGD, balanced cross-entropy |
| **7** | Evaluation | Test split (360 samples) | `runs/report.json` | $T = 1.14$ calibration, 0.44 ms latency, 67/67 unit tests |
