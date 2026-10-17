# Running NewsGuard Feature Caching and Training on Kaggle

This guide details running feature pre-extraction and GPU training within Kaggle Notebooks.

## 1. Setup & Environment
1. In a new Kaggle notebook, set the accelerator to **GPU T4 x2** or **P100**.
2. Add your uploaded NewsGuard repository zip / dataset or git clone it.
3. In the first notebook cell:
```bash
# Navigate to code directory
cd /kaggle/working/newsguard

# Install NewsGuard in editable mode
pip install -e . --no-deps
```

## 2. Feature Caching (Run Once per Dataset)
Run `scripts/cache_features.py` to precompute ResNet-50 visual tokens, DistilBERT representations, and forensic stats. This prevents CPU bottlenecks during model training:
```bash
# For demo data
python scripts/cache_features.py --config config.yaml --demo --out /kaggle/working/cache/

# For full Fakeddit training split
python scripts/cache_features.py --config config.yaml --split all --out /kaggle/working/cache/
```

## 3. Training Heads within Single Kaggle Session
Keep training runs inside a single session and write checkpoints to `/kaggle/working/weights/`:
```bash
# Train U-Net mask segmentation
python scripts/train_unet.py --config config.yaml

# Train credibility and consistency fusion heads
python scripts/train_heads.py --config config.yaml --cache-dir /kaggle/working/cache/

# Export final weights
cp -r /kaggle/working/weights /kaggle/working/saved_newsguard_weights
```
