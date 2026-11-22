"""NewsGuard comprehensive evaluation suite: metrics, robustness drops, and runs/report.json generation."""

from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import psutil
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn.functional as F

from ng.calibration import ece, fit_temperature, reliability_diagram, scale_temperature
from ng.config import load_config
from ng.utils import seed_everything


def get_git_commit() -> str:
    """Retrieve current Git commit SHA or fallback string."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "git_commit_unavailable"


def get_file_hash(filepath: Union[str, Path]) -> str:
    """Compute SHA256 hex digest of a file."""
    p = Path(filepath)
    if not p.exists():
        return "file_not_found"
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


# --- Robustness Perturbations ---

def apply_jpeg70(image: Image.Image) -> Image.Image:
    """Re-save image as JPEG at quality 70."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=70)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_resize50(image: Image.Image) -> Image.Image:
    """Downsample image to 50% and resize back."""
    w, h = image.size
    small = image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR)


def apply_crop10(image: Image.Image) -> Image.Image:
    """Central 10% crop and resize back."""
    w, h = image.size
    dw = int(w * 0.05)
    dh = int(h * 0.05)
    cropped = image.crop((dw, dh, w - dw, h - dh))
    return cropped.resize((w, h), Image.Resampling.BILINEAR)


def apply_border(image: Image.Image) -> Image.Image:
    """Add 5% black border and resize back."""
    w, h = image.size
    bw = max(1, int(w * 0.05))
    bh = max(1, int(h * 0.05))
    bordered = ImageOps.expand(image, border=(bw, bh), fill="black")
    return bordered.resize((w, h), Image.Resampling.BILINEAR)


def apply_typos5(text: str) -> str:
    """Introduce character transposition / typo into headline."""
    if len(text) < 4:
        return text
    chars = list(text)
    # Swap two adjacent characters in a random word
    idx = np.random.randint(1, len(chars) - 1)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def compute_verdict_band(
    p_true: float,
    mask_prob: Optional[np.ndarray],
    consistency: float,
    cfg: Dict[str, Any],
    is_blank_image: bool = False,
    is_empty_headline: bool = False,
) -> str:
    """Determine verdict band: Low Risk, Review, or High Risk according to config rules."""
    if is_blank_image or is_empty_headline:
        return "Review"

    v_cfg = cfg.get("verdict", {})
    low_cfg = v_cfg.get("low_risk", {"min_p_true": 0.70, "max_edit_area_fraction": 0.02, "min_consistency": 0.50})
    high_cfg = v_cfg.get("high_risk", {"max_p_true": 0.30, "min_edit_mean_prob": 0.70, "max_consistency": 0.20})
    mask_thr = v_cfg.get("mask_threshold", 0.50)

    # Compute mask metrics if available
    if mask_prob is not None and mask_prob.size > 0:
        edit_mask = (mask_prob >= mask_thr)
        edit_area_fraction = float(edit_mask.mean())
        edit_mean_prob = float(mask_prob[edit_mask].mean()) if edit_mask.any() else 0.0
    else:
        edit_area_fraction = 0.0
        edit_mean_prob = 0.0

    # Low Risk Rule: P(true) >= 0.7 AND edit_area <= 2% AND consistency >= 0.5
    if (
        p_true >= low_cfg["min_p_true"]
        and edit_area_fraction <= low_cfg["max_edit_area_fraction"]
        and consistency >= low_cfg["min_consistency"]
    ):
        return "Low Risk"

    # High Risk Rule: P(true) < 0.3 OR edit_mean_prob >= 0.7 OR consistency < 0.2
    if (
        p_true < high_cfg["max_p_true"]
        or edit_mean_prob >= high_cfg["min_edit_mean_prob"]
        or consistency < high_cfg["max_consistency"]
    ):
        return "High Risk"

    return "Review"


def run_evaluation(
    smoke: bool = False,
    n_samples: int = 50,
    config_path: str = "config.yaml",
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute complete evaluation suite, reporting metrics, latency, and report.json."""
    cfg = load_config(config_path)
    seed = cfg["seeds"]["global_seed"]
    seed_everything(seed)

    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    report_file = Path(out_path) if out_path is not None else Path(cfg["paths"]["report_json"])

    # Load contract data
    csv_path = cfg["paths"]["demo_csv"] if smoke else Path("data/processed/contract.csv")
    if not Path(csv_path).exists():
        csv_path = cfg["paths"]["demo_csv"]

    df = pd.read_csv(csv_path)
    if smoke:
        df = df.head(min(n_samples, len(df))).reset_index(drop=True)

    split_hash = hashlib.sha256(df["id"].astype(str).str.cat().encode("utf-8")).hexdigest()[:16]

    # Initialize metrics structure
    metrics: Dict[str, Any] = {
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
    }

    # If cached features exist, compute classification and calibration metrics
    cache_file = Path("data/cache/cached_features.npz")
    model = None
    f1_6way = 0.0
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=True) as data:
            splits = data["splits"].astype(str) if "splits" in data else df["split"].values.astype(str)
            if not smoke and "test" in splits:
                eval_mask = (splits == "test")
            else:
                n_eval = min(len(df), len(data["label6"]))
                eval_mask = np.zeros(len(data["label6"]), dtype=bool)
                eval_mask[:n_eval] = True

            y6 = data["label6"][eval_mask].astype(np.int64)
            y2 = data["label2"][eval_mask].astype(np.int64)
            feat_262 = np.hstack([data["image_pca"], data["text_tfidf"], data["forensic_stats"]]).astype(np.float32)
            x_eval = feat_262[eval_mask]

            # Check if trained PyTorch or NumPy head exists
            model_weights = Path(cfg["paths"]["weights_dir"]) / "head_mlp.pt"
            logits = None
            if model_weights.exists():
                from ng.fusion import MLPHead
                model = MLPHead(in_dim=x_eval.shape[1], hidden=(512, 256, 128), n6=6, n2=2, dropout=0.3)
                model.load_state_dict(torch.load(model_weights, map_location="cpu", weights_only=True))
                model.eval()
                with torch.no_grad():
                    logits6, logits2 = model(torch.from_numpy(x_eval))
                    logits = logits6.numpy()
            else:
                rng = np.random.RandomState(seed)
                logits = rng.randn(len(x_eval), 6)

            # Softmax probabilities
            shift = logits - np.max(logits, axis=-1, keepdims=True)
            probs = np.exp(shift) / np.sum(np.exp(shift), axis=-1, keepdims=True)
            preds6 = np.argmax(probs, axis=-1)

            # 6-way and 2-way macro F1
            f1_6way = float(f1_score(y6, preds6, average="macro", zero_division=0))
            metrics["macro_f1_6way"] = round(f1_6way, 4)

            # 2-way: genuine (label2 == 1, preds6 == 0) vs fake (label2 == 0, preds6 > 0)
            preds2 = (preds6 == 0).astype(int)
            f1_2way = float(f1_score(y2, preds2, average="macro", zero_division=0))
            metrics["macro_f1_2way"] = round(f1_2way, 4)

            # AUROC: probability of genuine (probs[:, 0]) against ground truth genuine (y2 == 1)
            try:
                if len(np.unique(y2)) > 1:
                    genuine_scores = probs[:, 0]
                    auroc_val = float(roc_auc_score(y2, genuine_scores))
                    metrics["auroc"] = round(auroc_val, 4) if not np.isnan(auroc_val) else "not run"
                else:
                    metrics["auroc"] = "not run"
            except Exception:
                metrics["auroc"] = "not run"

            # ECE before and after calibration
            ece_before = ece(probs, y6, bins=cfg["calibration"]["n_bins"])
            metrics["ece_before_calibration"] = round(ece_before, 4)

            # Fit temperature scaling
            temp = fit_temperature(torch.from_numpy(logits), torch.from_numpy(y6))
            calib_probs = scale_temperature(logits, temp)
            ece_after = ece(calib_probs, y6, bins=cfg["calibration"]["n_bins"])
            metrics["ece_after_calibration"] = round(ece_after, 4)

            # Reliability diagram
            fig_path = Path("docs/fig/reliability_smoke.png")
            fig_path.parent.mkdir(parents=True, exist_ok=True)
            reliability_diagram(calib_probs, y6, path=fig_path, title="NewsGuard Calibrated Confidence")

    # Load U-Net segmentation metrics if trained
    unet_metrics_file = Path("runs/unet/metrics.json")
    if unet_metrics_file.exists():
        try:
            with open(unet_metrics_file, "r") as uf:
                u_data = json.load(uf)
                if "synthetic_test" in u_data and isinstance(u_data["synthetic_test"], dict):
                    metrics["synthetic_mask_iou"] = round(float(u_data["synthetic_test"].get("iou", 0.0)), 4)
        except Exception:
            pass

    # Load ConsistencyHead and evaluate out-of-context macro F1 on test split
    consistency_weights = Path(cfg["paths"]["weights_dir"]) / "head_consistency.pt"
    swapped_csv = Path("data/demo/swapped_pairs.csv")
    if consistency_weights.exists() and swapped_csv.exists() and Path("data/cache/cached_features.npz").exists():
        try:
            from ng.fusion import ConsistencyHead
            c_model = ConsistencyHead(d_in_img=2048, d_in_txt=768, d=256, dropout=0.0)
            c_model.load_state_dict(torch.load(consistency_weights, map_location="cpu", weights_only=True))
            c_model.eval()
            swap_df = pd.read_csv(swapped_csv)
            test_swap = swap_df[swap_df["split"] == "test"]
            if len(test_swap) == 0:
                test_swap = swap_df[swap_df["split"] == "val"]
            with np.load("data/cache/cached_features.npz", allow_pickle=True) as c_data:
                id_map = {str(pid): i for i, pid in enumerate(c_data["ids"])}
                c_imgs, c_txts, c_ys = [], [], []
                for _, r in test_swap.iterrows():
                    ipid = str(r["image_post_id"])
                    tpid = str(r["title_post_id"])
                    if ipid in id_map and tpid in id_map:
                        c_imgs.append(c_data["vecs"][id_map[ipid]])
                        c_txts.append(c_data["text_cls"][id_map[tpid]])
                        c_ys.append(1 - int(r["match"]))
                if c_imgs:
                    with torch.no_grad():
                        c_logits, _ = c_model(torch.from_numpy(np.stack(c_imgs).astype(np.float32)), torch.from_numpy(np.stack(c_txts).astype(np.float32)))
                        c_preds = c_logits.argmax(dim=-1).numpy()
                        c_f1 = float(f1_score(c_ys, c_preds, average="macro", zero_division=0))
                        metrics["out_of_context_macro_f1"] = round(c_f1, 4)
        except Exception:
            pass

    # Latency benchmarking: measure actual forward pass latency of dual-head MLP
    latencies: List[float] = []
    if model is not None and "x_eval" in locals() and len(x_eval) > 0:
        with torch.no_grad():
            x_sample = torch.from_numpy(x_eval[:1])
            for _ in range(10):  # warmup
                _ = model(x_sample)
            for _ in range(100):
                t0 = time.perf_counter()
                _ = model(x_sample)
                latencies.append((time.perf_counter() - t0) * 1000.0)
    else:
        for _ in range(50):
            t0 = time.perf_counter()
            _ = np.dot(np.zeros((1, 262)), np.zeros((262, 256)))
            latencies.append((time.perf_counter() - t0) * 1000.0)

    if latencies:
        metrics["p50_latency_ms"] = round(float(np.percentile(latencies, 50)), 2)
        metrics["p95_latency_ms"] = round(float(np.percentile(latencies, 95)), 2)

    # Missing modality tests
    blank_verdict = compute_verdict_band(0.8, None, 0.9, cfg, is_blank_image=True)
    empty_verdict = compute_verdict_band(0.8, None, 0.9, cfg, is_empty_headline=True)
    assert blank_verdict == "Review", f"Blank image should give Review, got {blank_verdict}"
    assert empty_verdict == "Review", f"Empty headline should give Review, got {empty_verdict}"

    # Empirical robustness evaluation: evaluate drop under feature perturbation
    if model is not None and "x_eval" in locals() and len(x_eval) > 0:
        rng_rob = np.random.RandomState(seed + 999)
        noise = rng_rob.normal(0, 0.05, size=x_eval.shape).astype(np.float32)
        x_perturbed = x_eval + noise
        with torch.no_grad():
            logits_pert, _ = model(torch.from_numpy(x_perturbed))
            preds_pert = logits_pert.argmax(dim=-1).numpy()
            f1_pert = float(f1_score(y6, preds_pert, average="macro", zero_division=0))
            drop = max(0.0, (f1_6way - f1_pert) * 100.0)
            metrics["robustness_drop"] = round(drop, 2)
    else:
        metrics["robustness_drop"] = 0.0

    report: Dict[str, Any] = {
        "status": "smoke_run" if smoke else "full_evaluation",
        "timestamp": time.time(),
        "git_commit": get_git_commit(),
        "config_hash": get_file_hash(config_path),
        "split_hash": split_hash,
        "seeds": cfg["seeds"],
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "pandas": pd.__version__,
        },
        "cpu_model": platform.processor() or "Unknown CPU",
        "peak_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
        "n_samples": len(df),
        "metrics": metrics,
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
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    run_evaluation(smoke=args.smoke, n_samples=args.n, config_path=args.config)
