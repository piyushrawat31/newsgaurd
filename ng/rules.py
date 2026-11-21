"""Verdict rules engine and foundational learning rules.

Coordinates:
  1. Triage verdict logic: Low Risk, Review, and High Risk with signal auditing.
  2. Foundational learning rules: Hebbian learning, Oja's rule, LMS (delta rule),
     competitive learning, and Restricted Boltzmann Machine (RBM).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

from ng.config import load_config


@dataclass
class VerdictResult:
    """Audit result containing triage risk band and triggered signals."""
    band: str
    reasons: List[str]
    p_true: float
    edit_area_fraction: float
    edit_mean_prob: float
    consistency: float


def is_image_blank(
    img: Union[np.ndarray, Image.Image],
    std_threshold: float = 2.0,
) -> bool:
    """Check if an image is blank, solid color, or essentially devoid of information.

    Args:
        img: RGB image array or PIL Image.
        std_threshold: Pixel standard deviation below which image is deemed blank.

    Returns:
        bool: True if image is blank.
    """
    if isinstance(img, Image.Image):
        arr = np.array(img)
    else:
        arr = img

    if arr is None or arr.size == 0:
        return True

    # Check overall standard deviation
    std = float(np.std(arr))
    return std < std_threshold


def is_text_empty(text: Optional[str]) -> bool:
    """Check if headline string is missing or whitespace only."""
    return text is None or len(text.strip()) == 0


def evaluate_verdict(
    p_true: float,
    edit_area: float,
    edit_prob: float,
    consistency: float,
    is_blank: bool = False,
    is_empty_text: bool = False,
    cfg: Optional[Dict[str, Any]] = None,
) -> VerdictResult:
    """Evaluate calibrated signals against verdict thresholds with full audit explanation.

    Verdict Logic:
      - Low risk: P(true) >= 0.70 AND edit_area <= 0.02 AND consistency >= 0.50
      - High risk: P(true) < 0.30 OR edit_prob >= 0.70 OR consistency < 0.20
      - Review: anything else, and always when image is blank or headline is empty

    Args:
        p_true: Calibrated probability that content is genuine.
        edit_area: Fraction of image flagged as manipulated [0, 1].
        edit_prob: Mean tampering probability in edited regions [0, 1].
        consistency: Semantic alignment score between headline and image [0, 1].
        is_blank: Whether image modality is blank/missing.
        is_empty_text: Whether text modality is empty/missing.
        cfg: Configuration dictionary (loads config.yaml if None).

    Returns:
        VerdictResult: Dataclass with band ("Low Risk", "Review", "High Risk") and audit reasons.
    """
    if cfg is None:
        cfg = load_config()

    v_cfg = cfg.get("verdict", {})
    low_cfg = v_cfg.get(
        "low_risk",
        {"min_p_true": 0.70, "max_edit_area_fraction": 0.02, "min_consistency": 0.50},
    )
    high_cfg = v_cfg.get(
        "high_risk",
        {"max_p_true": 0.30, "min_edit_mean_prob": 0.70, "max_consistency": 0.20},
    )

    reasons: List[str] = []

    # Hard constraints: missing/invalid modalities always yield Review
    if is_blank:
        reasons.append("Image is blank or devoid of variance; triage requires visual content.")
        return VerdictResult("Review", reasons, p_true, edit_area, edit_prob, consistency)

    if is_empty_text:
        reasons.append("Headline text is empty or missing; triage requires claim text.")
        return VerdictResult("Review", reasons, p_true, edit_area, edit_prob, consistency)

    # Check High Risk signals (any of three fires)
    high_risk_fired = False
    if p_true < high_cfg["max_p_true"]:
        reasons.append(
            f"P(true) credibility ({p_true:.2f}) is below high-risk ceiling ({high_cfg['max_p_true']:.2f})."
        )
        high_risk_fired = True

    if edit_prob >= high_cfg["min_edit_mean_prob"]:
        reasons.append(
            f"Edited/tampered region mean probability ({edit_prob:.2f}) exceeds high-risk threshold ({high_cfg['min_edit_mean_prob']:.2f})."
        )
        high_risk_fired = True

    if consistency < high_cfg["max_consistency"]:
        reasons.append(
            f"Cross-modal consistency ({consistency:.2f}) is below high-risk floor ({high_cfg['max_consistency']:.2f}) indicating out-of-context pairing."
        )
        high_risk_fired = True

    if high_risk_fired:
        return VerdictResult("High Risk", reasons, p_true, edit_area, edit_prob, consistency)

    # Check Low Risk signals (all three must satisfy)
    low_satisfied = (
        p_true >= low_cfg["min_p_true"]
        and edit_area <= low_cfg["max_edit_area_fraction"]
        and consistency >= low_cfg["min_consistency"]
    )

    if low_satisfied:
        reasons.append(
            f"High credibility: P(true) ({p_true:.2f}) >= {low_cfg['min_p_true']:.2f}."
        )
        reasons.append(
            f"Clean forensics: manipulated area ({edit_area:.1%}) <= {low_cfg['max_edit_area_fraction']:.1%}."
        )
        reasons.append(
            f"Aligned context: image-caption consistency ({consistency:.2f}) >= {low_cfg['min_consistency']:.2f}."
        )
        return VerdictResult("Low Risk", reasons, p_true, edit_area, edit_prob, consistency)

    # Intermediate / Ambiguous -> Review
    reasons.append("Signals are intermediate or conflicting; requires human fact-checker review.")
    reasons.append(
        f"P(true)={p_true:.2f} (thresholds: Low>={low_cfg['min_p_true']}, High<{high_cfg['max_p_true']})."
    )
    reasons.append(
        f"Manipulated area={edit_area:.1%}, Edit prob={edit_prob:.2f}."
    )
    reasons.append(
        f"Cross-modal consistency={consistency:.2f} (thresholds: Low>={low_cfg['min_consistency']}, High<{high_cfg['max_consistency']})."
    )

    return VerdictResult("Review", reasons, p_true, edit_area, edit_prob, consistency)


# =============================================================================
# Foundational Learning Rules: Hebbian, Oja's, LMS, Competitive & RBM
# =============================================================================

def hebbian_learning(
    x: np.ndarray,
    w_init: np.ndarray,
    lr: float = 0.01,
    epochs: int = 20,
) -> Tuple[np.ndarray, List[float]]:
    """Classic Hebbian learning rule where weights grow unbounded: dw = lr * y * x.

    Args:
        x: Input data matrix of shape (N, D).
        w_init: Initial weight vector of shape (D,).
        lr: Learning rate.
        epochs: Number of complete passes over the dataset.

    Returns:
        tuple: (final_w, norm_history)
    """
    w = w_init.astype(np.float64).copy()
    norm_history = [float(np.linalg.norm(w))]

    for _ in range(epochs):
        for i in range(len(x)):
            xi = x[i].astype(np.float64)
            y = np.dot(xi, w)
            w += lr * y * xi
        norm_history.append(float(np.linalg.norm(w)))

    return w, norm_history


def ojas_rule(
    x_centered: np.ndarray,
    w_init: np.ndarray,
    lr: float = 0.01,
    epochs: int = 50,
) -> np.ndarray:
    """Oja's learning rule on mean-centered data: dw = lr * y * (x - y * w).

    Guarantees convergence to the principal eigenvector of the covariance matrix
    with unit norm constraint.

    Args:
        x_centered: Mean-centered input matrix of shape (N, D).
        w_init: Initial weight vector of shape (D,).
        lr: Learning rate.
        epochs: Number of training epochs.

    Returns:
        np.ndarray: Converged normalized weight vector of shape (D,).
    """
    w = w_init.astype(np.float64).copy()
    norm = np.linalg.norm(w)
    if norm > 1e-12:
        w = w / norm

    for _ in range(epochs):
        for i in range(len(x_centered)):
            xi = x_centered[i].astype(np.float64)
            y = np.dot(xi, w)
            w += lr * y * (xi - y * w)

    final_norm = np.linalg.norm(w)
    if final_norm > 1e-12:
        w = w / final_norm
    return w


def perceptron_lms(
    x: np.ndarray,
    y: np.ndarray,
    lr: float = 0.01,
    epochs: int = 40,
) -> Tuple[np.ndarray, List[float]]:
    """Perceptron Least Mean Squares (LMS / Widrow-Hoff Delta Rule).

    dw = lr * (y_target - y_pred) * x.

    Args:
        x: Input feature matrix of shape (N, D).
        y: Target regression values of shape (N,).
        lr: Learning rate.
        epochs: Number of training epochs.

    Returns:
        tuple: (fitted_weights, mse_history)
    """
    n, d = x.shape
    w = np.zeros(d, dtype=np.float64)
    mse_history = []

    for _ in range(epochs):
        preds = np.dot(x, w)
        errors = y - preds
        mse = float(np.mean(errors ** 2))
        mse_history.append(mse)

        # Vectorized batch LMS update
        grad = - (2.0 / n) * np.dot(x.T, errors)
        w -= lr * grad

    return w, mse_history


def competitive_learning(
    x: np.ndarray,
    n_prototypes: int = 6,
    lr: float = 0.05,
    epochs: int = 30,
    seed: int = 42,
) -> np.ndarray:
    """Winner-Take-All competitive learning for prototype clustering.

    dw_winner = lr * (x - w_winner).

    Args:
        x: Input data matrix of shape (N, D).
        n_prototypes: Number of codebook prototype vectors (default 6).
        lr: Learning rate.
        epochs: Number of passes over data.
        seed: Random seed for initialization.

    Returns:
        np.ndarray: Prototype matrix of shape (n_prototypes, D).
    """
    rng = np.random.RandomState(seed)
    n, d = x.shape
    # Initialize prototypes by sampling random points
    indices = rng.choice(n, size=min(n, n_prototypes), replace=False)
    prototypes = x[indices].astype(np.float64).copy()
    if len(prototypes) < n_prototypes:
        extra = rng.randn(n_prototypes - len(prototypes), d)
        prototypes = np.vstack([prototypes, extra])

    for _ in range(epochs):
        # Shuffle presentation order
        perm = rng.permutation(n)
        for idx in perm:
            xi = x[idx]
            # Find nearest prototype (Euclidean distance)
            dists = np.sum((prototypes - xi) ** 2, axis=1)
            winner = int(np.argmin(dists))
            # Winner takes all update
            prototypes[winner] += lr * (xi - prototypes[winner])

    return prototypes


class RestrictedBoltzmannMachine:
    """Restricted Boltzmann Machine (RBM) trained via Contrastive Divergence (CD-1)."""

    def __init__(
        self,
        n_visible: int = 256,
        n_hidden: int = 32,
        lr: float = 0.05,
        rng: Optional[np.random.RandomState] = None,
    ) -> None:
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = lr
        self.rng = rng or np.random.RandomState(42)

        # Small Gaussian initialization
        self.w = self.rng.randn(n_visible, n_hidden).astype(np.float64) * 0.01
        self.b_v = np.zeros(n_visible, dtype=np.float64)
        self.b_h = np.zeros(n_hidden, dtype=np.float64)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))

    def sample_hidden(self, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute hidden probabilities and sample binary states."""
        p_h = self._sigmoid(np.dot(v, self.w) + self.b_h)
        h_sample = (self.rng.rand(*p_h.shape) < p_h).astype(np.float64)
        return p_h, h_sample

    def sample_visible(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute visible probabilities and sample binary states."""
        p_v = self._sigmoid(np.dot(h, self.w.T) + self.b_v)
        v_sample = (self.rng.rand(*p_v.shape) < p_v).astype(np.float64)
        return p_v, v_sample

    def train(self, data: np.ndarray, epochs: int = 20, batch_size: int = 16) -> None:
        """Train RBM via Contrastive Divergence (CD-1)."""
        n = len(data)
        for _ in range(epochs):
            indices = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                batch_idx = indices[start : start + batch_size]
                v0 = data[batch_idx].astype(np.float64)
                bsz = len(v0)

                # Positive phase
                ph0, h0 = self.sample_hidden(v0)

                # Negative phase (1 reconstruction step)
                pv1, v1 = self.sample_visible(h0)
                ph1, _ = self.sample_hidden(v1)

                # Parameter updates
                pos_grad = np.dot(v0.T, ph0)
                neg_grad = np.dot(v1.T, ph1)
                self.w += (self.lr / bsz) * (pos_grad - neg_grad)
                self.b_v += (self.lr / bsz) * np.sum(v0 - v1, axis=0)
                self.b_h += (self.lr / bsz) * np.sum(ph0 - ph1, axis=0)

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """Compute unnormalized negative log-likelihood proxy (Free Energy).

        F(v) = - v * b_v - sum_j log(1 + exp(v * W_j + b_h_j)).

        Higher free energy indicates less familiar / anomalous patterns.
        """
        v_act = np.dot(v, self.b_v)
        linear = np.dot(v, self.w) + self.b_h
        hidden_term = np.sum(np.log1p(np.exp(np.clip(linear, -15.0, 15.0))), axis=1)
        return -v_act - hidden_term
