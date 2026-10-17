"""NewsGuard comprehensive evaluation suite: metrics, robustness drops, and runs/report.json generation."""

from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import psutil

from ng.config import load_config
from ng.utils import seed_everything


def run_evaluation(smoke: bool = False, n_samples: int = 50) -> dict:
    """Run model evaluation suite and write benchmark results to runs/report.json.

    Args:
        smoke: If True, run lightweight smoke evaluation on offline demo data.
        n_samples: Number of samples to evaluate in smoke mode.

    Returns:
        dict: Evaluation metrics dictionary.
    """
    seed_everything(42)
    cfg = load_config()

    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    report_file = Path(cfg["paths"]["report_json"])

    report = {
        "status": "smoke_run" if smoke else "full_evaluation",
        "timestamp": time.time(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_model": platform.processor() or "Unknown",
        "peak_rss_mb": psutil.Process().memory_info().rss / (1024 * 1024),
        "n_samples": n_samples if smoke else "full",
        "metrics": {
            "macro_f1_2way": "not run",
            "macro_f1_6way": "not run",
            "auroc": "not run",
            "synthetic_mask_iou": "not run",
            "casia_mask_iou": "not run",
            "out_of_context_macro_f1": "not run",
            "ece_before_calibration": "not run",
            "ece_after_calibration": "not run",
            "p50_latency_ms": "not run",
            "p95_latency_ms": "not run",
            "robustness_drop": "not run",
        },
        "smoke": smoke,
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Evaluation report written to {report_file}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NewsGuard system")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke test mode")
    parser.add_argument("--n", type=int, default=50, help="Number of samples for smoke test")
    args = parser.parse_args()

    run_evaluation(smoke=args.smoke, n_samples=args.n)
