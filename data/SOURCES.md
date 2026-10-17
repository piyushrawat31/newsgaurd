# NewsGuard Data Sources & Directory Structure

## Repository Locations
```
data/
  ├── raw/
  │   └── fakeddit/
  │       ├── multimodal_train.tsv
  │       ├── multimodal_validate.tsv
  │       ├── multimodal_test_public.tsv
  │       └── images/                   # Downloaded raw images
  ├── demo/
  │   ├── demo_posts.csv                # 120-post offline test contract
  │   └── images/                       # Synthetic 256x256 RGB images
  ├── processed/                        # Processed and split contract CSVs
  ├── download_failures.csv             # Logs of any 404 or failed image requests
  └── SOURCES.md
```

## Dataset Origins & Citation
1. **Fakeddit**:
   - Reference: *Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection* (Nakamura et al., LREC 2020).
   - Usage: Training, validation, and in-domain testing.
   - Non-commercial research only.
2. **CASIA v2**:
   - Usage: Strictly **Test-Only** out-of-domain benchmark. Never included in training splits or validation threshold selection.
