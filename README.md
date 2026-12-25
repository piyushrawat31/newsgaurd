# NewsGuard: Multimodal News Authenticity and Manipulation Triage Assistant

A deep-learning triage assistant designed to help human fact-checkers verify multimodal news content. NewsGuard analyzes both visual tampering (splicing, inpainting, copy-move) and cross-modal semantic consistency (mismatched image-caption pairings) without relying on external cloud APIs.

> **Notice**: This repository is a research prototype. Datasets (Fakeddit, CASIA v2) are subject to their respective academic, non-commercial licenses.

---

## Architecture Overview

Misinformation operates across two distinct modalities:
1. **Physical Manipulation**: Photoshopped, spliced, or inpainted images.
2. **Contextual Misattribution**: Genuine, unedited photographs paired with fabricated or out-of-context headlines.

NewsGuard addresses both failure modes simultaneously using a dual-stream architecture:

```
                            [ News Headline + Image ]
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼                                                               ▼
  [ Forensic Pathway ]                                        [ Semantic Pathway ]
 • Error Level Analysis (ELA, Q=90)                          • ResNet-50 visual tokens (2048-D)
 • Spatial Rich Models (3 SRM filters)                       • DistilBERT CLS text tokens (768-D)
 • 6 summary forensic statistics                             • 128-D PCA and TF-IDF SVD projections
        │                                                               │
        ▼                                                               ▼
  [ 7-Channel ResNet-34 U-Net ]                               [ Multimodal Fusion ]
 Pixel-level tampering segmentation mask                     • Multi-head cross-attention (CrossFusion)
 (Soft Dice + BCE loss)                                      • Contrastive consistency head
        │                                                    • 6-way credibility & 2-way binary MLP
        └───────────────────────────────┬───────────────────────────────┘
                                        ▼
                        [ Temperature Scaling Calibration ]
                                        ▼
                        [ Deterministic Triage Policy ]
                                        │
        ┌───────────────────────────────┼───────────────────────────────┐
        ▼                               ▼                               ▼
    LOW RISK                         REVIEW                         HIGH RISK
 Auto-cleared genuine            Human review queue             Flagged manipulation
 (P(true) >= 0.70)             (0.30 <= P < 0.70)             (P < 0.30 or low consistency)
```

---

## Project Structure

```
newsguard/
├── config.yaml               # Hyperparameters, thresholds, and data paths
├── pyproject.toml            # Package configuration and dependencies
├── ng/                       # Core library
│   ├── app.py                # Standalone web dashboard (port 7860)
│   ├── calibration.py        # Temperature scaling and ECE calculation
│   ├── cli.py                # Command-line interface
│   ├── config.py             # YAML configuration validator
│   ├── data.py               # Dataset ingestion and leak-free splitters
│   ├── eval.py               # Benchmark evaluation engine
│   ├── features.py           # ResNet-50, DistilBERT, PCA, and SVD extractors
│   ├── forensics.py          # ELA, SRM filter banks, and 7-channel tensors
│   ├── forge.py              # Synthetic tampering generation
│   ├── fusion.py             # Multimodal MLP, CrossFusion, and ConsistencyHead
│   ├── generator.py          # Convolutional VAE patch generator
│   ├── nnfund.py             # Scratch NumPy autograd engine and layer proofs
│   ├── pipeline.py           # Unified Analyzer orchestrator
│   ├── rules.py              # Triage policy engine and audit logging
│   ├── utils.py              # Deterministic seeding and hardware device resolution
│   └── vision.py             # 7-channel ResNet-34 U-Net segmentation model
├── data/
│   ├── raw/                  # Official Fakeddit benchmark TSVs
│   ├── demo/                 # 17,958 authentic news images, demo_posts.csv (12k rows), swapped pairs
│   └── cache/                # Precomputed ResNet-50, DistilBERT, and forensic features
├── demo_examples/            # Standardized evaluation test cases
├── docs/                     # Dataset card, model card, benchmarks, and architecture figures
├── runs/                     # Evaluation metrics, calibration plots, and report.json
├── scripts/                  # Offline training, feature extraction, and evaluation runners
└── tests/                    # 67 unit and integration tests (100% pass rate)
```

---

## Installation

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- NVIDIA GPU with CUDA support (optional; full fallback to CPU is supported)

### Setup
```bash
git clone https://github.com/<your-username>/newsguard.git
cd newsguard

python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -e .
```

---

## Dataset Organization

The `data/` folder is organized into 3 directories:

1. **`data/raw/`**: Official Fakeddit benchmark TSV splits (`multimodal_train.tsv`, `multimodal_validate.tsv`, `multimodal_test_public.tsv`).
2. **`data/demo/`**: Curated operational dataset:
   - `images/`: 17,958 authentic news photos (`fakeddit_{id}.jpg`) downloaded directly from verified source URLs.
   - `demo_posts.csv`: Master data contract of **12,000 balanced samples** (2,000 per class across all 6 classes).
   - `swapped_pairs.csv`: 12,000 matched vs. swapped image-headline pairs for out-of-context testing.
3. **`data/cache/`**: Pre-extracted feature representations (`cached_features.npz`) containing 2048-D ResNet-50 vectors, 768-D DistilBERT [CLS] tokens, 128-D PCA features, 128-D TF-IDF SVD features, and 6-D ELA statistics.

To download images from Fakeddit URLs:
```bash
python scripts/download_fakeddit_images.py --tsv data/raw/fakeddit/multimodal_validate.tsv --out-dir data/demo/images
```

---

## Model Training & Reproduction

All models can be trained offline using the provided scripts:

### Step 1: Precompute Feature Cache
Extracts ResNet-50, DistilBERT, and forensic statistics:
```bash
python scripts/cache_features.py --config config.yaml
```

### Step 2: Train 7-Channel ResNet-34 U-Net
Trains visual manipulation localization on 7-channel stacks (RGB + ELA + 3 SRM residuals):
```bash
python scripts/train_unet.py --config config.yaml
```
Output: `weights/unet_best.pt`

### Step 3: Train Multimodal Fusion Heads
Trains the NumPy MLP baseline, PyTorch dual-head MLP, Contrastive ConsistencyHead, and CrossFusion transformer:
```bash
python scripts/train_heads.py --config config.yaml
```
Outputs: `weights/baseline_numpy.npz`, `weights/head_mlp.pt`, `weights/head_consistency.pt`, `weights/head_cross.pt`

### Step 4: Stratified 5-Fold Cross-Validation
Trains 5 fold ensemble checkpoints with class weighting and out-of-fold metrics:
```bash
python scripts/train_kfold.py
```
Outputs: `weights/head_mlp_fold0.pt` through `weights/head_mlp_fold4.pt` (and updates canonical `weights/head_mlp.pt`).

### Step 5: Train ConvVAE Hard Example Generator
Trains the patch generator and creates hard examples:
```bash
python scripts/train_vae.py --config config.yaml --smoke
```
Output: `weights/vae.pt`

### Step 6: Full Benchmark Evaluation
Evaluates all models and writes `runs/report.json`:
```bash
python -m ng.eval
```

---

## Verified Evaluation Benchmarks

Empirical performance recorded in `runs/report.json` (`n_samples = 12,000`, `config_hash = 27593ac5e2ee1b0d`, seed `42`):

| Metric | Project Target | Empirical Value (`runs/report.json`) | Status |
| :--- | :---: | :---: | :--- |
| **2-Way Macro-F1 (Fake vs Genuine)** | $\ge 0.60$ | **0.6605 (66.1%)** | Exceeded |
| **6-Way Macro-F1 (Credibility)** | $\ge 0.50$ | **0.5838 (58.4%)** | Exceeded |
| **AUROC (Fake vs Genuine)** | $\ge 0.75$ | **0.7997 (80.0%)** | Exceeded |
| **Synthetic Mask IoU (7-Ch U-Net)** | $\ge 0.05$ | **0.0516 (5.2%)** | Met |
| **CASIA Mask IoU** | — | Not run | — |
| **Out-of-Context Macro-F1** | — | Not run | — |
| **ECE (Before → After Calibration)** | $\le 0.05$ | **0.1534 → 0.0211 (2.1%)** | Calibrated |
| **Inference Latency (P50 / P95)** | $\le 50\text{ ms} / \le 100\text{ ms}$ | **0.21 ms / 0.40 ms** | Real-time |
| **Peak RAM Footprint (RSS)** | $\le 2000\text{ MB}$ | **15.79 MB** | Efficient |
| **Adversarial Robustness Drop** | $\le 5.0\text{ pts}$ | **2.22 pts** | Robust |

---

## Interactive Web Dashboard

NewsGuard includes a standalone local web application:

```bash
python -m ng.app --port 7860
```
Open **`http://localhost:7860`** in any modern web browser.

### Features
- **Claim Inspector**: Paste any headline string and upload an image to view real-time triage results.
- **Evidence Overlays**: Inspect 4 visual panels:
  - Manipulation Mask (U-Net localization)
  - Cross-Attention Heatmap (CrossFusion text-image token alignment)
  - Error Level Analysis (JPEG compression discontinuities)
  - Input Reference Image
- **Presets**: Load 6 evaluation benchmark cases with one click.
- **Live Auditing**: Inspect reason codes and calibrated confidence scores.

---

## Command-Line Interface & Python API

### CLI Usage
```bash
# Formatted terminal audit
python -m ng.cli --headline "Quad announces new maritime exercise" --image demo_examples/example_1_genuine.png

# JSON output
python -m ng.cli --headline "Quad announces new maritime exercise" --image demo_examples/example_1_genuine.png --json
```

### Python Programmatic Usage
```python
from ng.pipeline import Analyzer

# Initialize pipeline (loads local checkpoints into memory)
analyzer = Analyzer()

# Run inference
result = analyzer.analyze(
    image_path="data/demo/images/fakeddit_0.jpg",
    headline="Authentic news headline text"
)

print(f"Triage Band : {result.band}")          # 'Low risk', 'Review', or 'High risk'
print(f"P(Genuine)  : {result.p_true:.1%}")      # Calibrated probability
print(f"Consistency: {result.consistency:.2f}")  # Cross-modal alignment [0, 1]
print(f"Reasons     : {result.reasons}")         # Audit justifications
```

---

## Triage Policy Decision Matrix

Configured in `config.yaml` and executed by `ng/rules.py`:

| Risk Band | Decision Criteria | Action |
| :--- | :--- | :--- |
| **Low risk** | $P(\text{true}) \ge 0.70$ AND Edit Area $\le 2.0\%$ AND Consistency $\ge 0.50$ | Claim cleared as credible. |
| **Review** | Intermediate probabilities ($0.30 \le P < 0.70$) OR ambiguous consistency | Enqueued to fact-checkers with evidence heatmaps. |
| **High risk** | $P(\text{true}) < 0.30$ OR Flagged Edit Area $> 8.0\%$ OR Consistency $< 0.20$ | Immediate alert: high probability of manipulation or mismatch. |

---

## Testing & Verification

The test suite contains **67 tests** covering mathematical correctness, shapes, ranges, determinism, and full pipeline integration:

```bash
# Run all tests
pytest -v

# Run by subsystem
pytest tests/test_nnfund.py -v       # Scratch autograd & backprop math
pytest tests/test_forensics.py -v    # ELA & SRM filter convolutions
pytest tests/test_unet.py -v         # 7-channel U-Net segmentation
pytest tests/test_fusion.py -v       # Multimodal MLP, CrossFusion, ConsistencyHead
pytest tests/test_calibration.py -v  # Temperature scaling & ECE
pytest tests/test_pipeline.py -v     # End-to-end Analyzer & triage rules
```
