# NewsGuard: Multi-modal News Authenticity and Manipulation Triage Analyzer

> **NOTICE**: This project is a non-commercial research prototype developed for academic and fact-checking triage research. Fakeddit and CASIA v2 are research-only datasets and subject to their respective non-commercial research licenses. Any use of AGPL-3.0 components requires maintaining open-source distribution.

## Overview
NewsGuard is a multi-modal news authenticity and image manipulation triage assistant designed to aid human fact-checkers. A fact-checker provides a news headline and its associated image; the system returns:
1. **Calibrated Credibility Label**: 2-way and 6-way credibility probabilities calibrated using temperature scaling.
2. **Manipulation Heatmap**: U-Net pixel-level segmentation mask identifying edited regions (splicing, copy-move, erasure).
3. **Consistency Score**: Image-caption semantic consistency score detecting out-of-context pairings.
4. **Triage Risk Band**: Explainable `Low Risk`, `Review`, or `High Risk` classification listing the exact signals that triggered.

## Dataset Placement
Place raw Fakeddit TSV files in the directory:
```
data/raw/fakeddit/
  ├── multimodal_train.tsv
  ├── multimodal_validate.tsv
  └── multimodal_test_public.tsv
```
To run the automated downloader to retrieve images for these TSVs:
```bash
python scripts/download_fakeddit_images.py --tsv data/raw/fakeddit/multimodal_validate.tsv --out-dir data/raw/fakeddit/images
```

## Setup & Verification

```bash
# Generate synthetic offline demo data
python scripts/make_demo_data.py --output-dir data/demo --n 120 --duplicates 10 --seed 42

# Run full test suite
python -m pytest -v tests/

# Run smoke evaluation
python -m ng.eval --smoke --n 50
```
