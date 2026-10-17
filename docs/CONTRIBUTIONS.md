# Contributions & Development Guidelines

## Development Rules
- Python 3.11 with PyTorch.
- Test-driven: Pure functions must have unit tests covering shapes, ranges, and determinism.
- Offline by design: All tests and verification runs must pass with `NG_OFFLINE=1` without network access.
- Leak-free splitting: Strict isolation of clusters, zero data leakage between train/val/test splits.
