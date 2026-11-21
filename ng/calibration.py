"""Probability calibration via Temperature Scaling and Expected Calibration Error (ECE)."""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def ece(probs: Union[np.ndarray, torch.Tensor], y: Union[np.ndarray, torch.Tensor], bins: int = 15) -> float:
    """Compute Expected Calibration Error across prediction confidence bins.

    Args:
        probs: Softmax probability distribution of shape (N, C).
        y: Ground truth class integer indices of shape (N,).
        bins: Number of confidence bins (default 15).

    Returns:
        float: Expected Calibration Error in [0, 1].
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    e = 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        # Match lower bound inclusive on first bin
        if lo == 0.0:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf > lo) & (conf <= hi)
        if m.any():
            bin_acc = (pred[m] == y[m]).mean()
            bin_conf = conf[m].mean()
            bin_weight = m.mean()
            e += bin_weight * abs(bin_acc - bin_conf)

    return float(e)


def fit_temperature(logits_val: torch.Tensor, y_val: torch.Tensor) -> float:
    """Fit optimal temperature scaling parameter T on validation set using L-BFGS.

    Args:
        logits_val: Uncalibrated validation logits tensor of shape (N, C).
        y_val: Ground truth validation labels tensor of shape (N,).

    Returns:
        float: Optimized scalar temperature T.
    """
    logits = logits_val.detach().float()
    targets = y_val.detach().long()

    # Temperature initialized to 1.0 (requires gradient)
    T = torch.ones(1, requires_grad=True, dtype=torch.float32)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        # Enforce positive temperature
        t_clamped = torch.clamp(T, min=1e-3)
        loss = F.cross_entropy(logits / t_clamped, targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.clamp(T, min=1e-3).item())


def scale_temperature(logits: Union[np.ndarray, torch.Tensor], temperature: float) -> np.ndarray:
    """Scale logits by temperature parameter and compute calibrated probabilities.

    Args:
        logits: Logits array or tensor of shape (N, C).
        temperature: Scalar temperature value.

    Returns:
        np.ndarray: Calibrated softmax probabilities of shape (N, C).
    """
    t = max(1e-3, float(temperature))
    if isinstance(logits, torch.Tensor):
        probs = F.softmax(logits / t, dim=-1).detach().cpu().numpy()
    else:
        shift = (logits / t) - np.max(logits / t, axis=-1, keepdims=True)
        exp_shift = np.exp(shift)
        probs = exp_shift / np.sum(exp_shift, axis=-1, keepdims=True)
    return probs


def reliability_diagram(
    probs: Union[np.ndarray, torch.Tensor],
    y: Union[np.ndarray, torch.Tensor],
    path: Optional[Union[str, Path]] = None,
    bins: int = 15,
    title: str = "Reliability Diagram",
) -> plt.Figure:
    """Plot reliability diagram comparing confidence to empirical accuracy.

    Args:
        probs: Softmax probabilities of shape (N, C).
        y: True class indices of shape (N,).
        path: Optional destination path to save PNG figure.
        bins: Number of confidence bins (default 15).
        title: Plot title.

    Returns:
        plt.Figure: Rendered matplotlib figure.
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    bin_accs = []
    bin_confs = []
    bin_counts = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi) if lo == 0.0 else (conf > lo) & (conf <= hi)
        if m.any():
            bin_accs.append((pred[m] == y[m]).mean())
            bin_confs.append(conf[m].mean())
            bin_counts.append(m.sum())
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.5 * (lo + hi))
            bin_counts.append(0)

    val_ece = ece(probs, y, bins=bins)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6c757d", label="Perfect Calibration")
    ax.bar(bin_centers, bin_accs, width=1.0 / bins, alpha=0.6, color="#0d6efd", edgecolor="#0b5ed7", label="Outputs")
    ax.plot(bin_centers, bin_confs, marker="o", color="#dc3545", label="Avg Confidence")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence", fontsize=11)
    ax.set_ylabel("Empirical Accuracy", fontsize=11)
    ax.set_title(f"{title}\nECE = {val_ece:.4f}", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)

    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig
