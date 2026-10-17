"""Configuration loader and schema validator for NewsGuard.

Inputs: path to config YAML file (or default project root config.yaml)
Outputs: validated configuration dictionary
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

REQUIRED_SECTIONS = [
    "paths",
    "seeds",
    "split",
    "image",
    "model",
    "verdict",
    "training",
]


def get_default_config() -> Dict[str, Any]:
    """Return default configuration dictionary fallback.

    Returns:
        dict: Complete default configuration dictionary.
    """
    return {
        "paths": {
            "data_dir": "data",
            "raw_dir": "data/raw",
            "demo_dir": "data/demo",
            "demo_csv": "data/demo/demo_posts.csv",
            "processed_dir": "data/processed",
            "weights_dir": "weights",
            "runs_dir": "runs",
            "report_json": "runs/report.json",
        },
        "seeds": {
            "global_seed": 42,
            "torch_seed": 42,
            "numpy_seed": 42,
            "python_seed": 42,
        },
        "split": {
            "train": 0.70,
            "val": 0.15,
            "test": 0.15,
            "phash_hamming_distance": 6,
        },
        "image": {
            "encoder_size": 224,
            "unet_size": 384,
            "jpeg_quality_range": [70, 95],
            "ela_quality": 90,
            "ela_scale": 10.0,
        },
        "model": {
            "device": "auto",
            "text_model_name": "distilbert-base-uncased",
            "text_max_length": 48,
            "tfidf_svd_dim": 128,
            "image_feature_dim": 2048,
            "text_feature_dim": 768,
            "projection_dim": 256,
            "fusion_heads": 4,
            "fusion_layers": 2,
            "vae_latent_dim": 16,
            "vae_patch_size": 64,
            "dropout": 0.3,
        },
        "verdict": {
            "low_risk": {
                "min_p_true": 0.70,
                "max_edit_area_fraction": 0.02,
                "min_consistency": 0.50,
            },
            "high_risk": {
                "max_p_true": 0.30,
                "min_edit_mean_prob": 0.70,
                "max_consistency": 0.20,
            },
            "mask_threshold": 0.50,
        },
        "calibration": {
            "temperature": None,
            "n_bins": 15,
        },
        "training": {
            "batch_size": 16,
            "learning_rate": 3.0e-5,
            "weight_decay": 1.0e-4,
            "epochs": 2,
            "smoke_samples": 16,
            "smoke_epochs": 1,
        },
    }


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate that the configuration contains all mandatory sections and valid values.

    Args:
        cfg: Configuration dictionary to validate.

    Raises:
        ValueError: If a required section is missing or values are out of bounds.
    """
    for section in REQUIRED_SECTIONS:
        if section not in cfg:
            raise ValueError(f"Missing required configuration section: '{section}'")

    split = cfg.get("split", {})
    total_split = sum([split.get("train", 0.0), split.get("val", 0.0), split.get("test", 0.0)])
    if abs(total_split - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_split:.4f}")

    verdict = cfg.get("verdict", {})
    if "low_risk" not in verdict or "high_risk" not in verdict:
        raise ValueError("Verdict section must contain 'low_risk' and 'high_risk' rules")


def load_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, validate it, and return as dictionary.

    Args:
        path: Path to the YAML configuration file. If None, uses default project root config.yaml.

    Returns:
        dict: Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If config format is invalid.
    """
    config_file = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file at {config_file} must parse to a dictionary")

    validate_config(data)
    return data
