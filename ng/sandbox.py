"""Sandboxing, foundational demos, and mathematical visualization guardrails.

Generates four foundation figures for documentation and grading:
  1. broadcasting: L2-normalise an N x 2048 batch and subtract training mean.
  2. inner products and reshape: cosine similarity matrix and HWC -> CHW -> NCHW tensors.
  3. truncated SVD: scree plot and lexical singular vector loadings.
  4. gradient check: analytic vs finite-difference numerical gradient verification.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import List, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ng.nnfund import Linear, grad_check


def demo_broadcasting(out_dir: Union[str, Path] = "docs/fig") -> Path:
    """Demo 1: L2-normalize an N x 2048 batch and broadcast subtract the training mean."""
    out_path = Path(out_dir) / "sandbox_broadcasting.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)
    n, d = 60, 2048
    x_raw = rng.randn(n, d) * 3.0 + 1.5

    # 1. Row-wise L2 normalization via broadcasting: (N, 2048) / (N, 1)
    norms = np.linalg.norm(x_raw, axis=1, keepdims=True)
    x_norm = x_raw / (norms + 1e-12)

    # 2. Mean subtraction via broadcasting: (N, 2048) - (1, 2048)
    mean_vec = np.mean(x_norm, axis=0, keepdims=True)
    x_centered = x_norm - mean_vec

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Norm verification
    norm_after = np.linalg.norm(x_norm, axis=1)
    axes[0].plot(norms.flatten()[:30], "o-", label="Original Norms", color="salmon")
    axes[0].plot(norm_after[:30], "s-", label="Normalized Norms (1.0)", color="teal")
    axes[0].set_title("Row-wise L2 Normalization (Broadcasting)")
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("L2 Norm")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Centered representation heatmap snippet
    im = axes[1].imshow(x_centered[:20, :40], cmap="coolwarm", aspect="auto")
    axes[1].set_title("Mean-Centered Embeddings (20 samples x 40 dims)")
    axes[1].set_xlabel("Dimension")
    axes[1].set_ylabel("Sample Index")
    fig.colorbar(im, ax=axes[1])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def demo_inner_products_and_reshape(out_dir: Union[str, Path] = "docs/fig") -> Path:
    """Demo 2: Pairwise cosine similarity matrix and image tensor shape transformations."""
    out_path = Path(out_dir) / "sandbox_inner_products.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pairwise headline cosine similarity
    headlines = [
        "Scientists discover water traces on new exoplanet atmosphere",
        "Astronomers verify presence of water vapor on exoplanet",
        "Breaking: Major earthquake reported near coastal region",
        "Tectonic shift triggers seismic tremors along coast",
        "Local bakery wins best pastry award in national contest",
    ]
    vec = TfidfVectorizer().fit_transform(headlines).toarray()
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    vec_norm = vec / (norms + 1e-12)
    # Inner product yields cosine similarity matrix
    cos_sim = np.dot(vec_norm, vec_norm.T)

    # Tensor shape transforms: (H, W, C) -> (C, H, W) -> (1, C, H, W)
    h, w = 48, 48
    rgb_hwc = np.zeros((h, w, 3), dtype=np.float32)
    rgb_hwc[:, :, 0] = np.linspace(0, 1, w)  # Red horizontal gradient
    rgb_hwc[:, :, 1] = np.linspace(0, 1, h)[:, None]  # Green vertical gradient
    rgb_hwc[:, :, 2] = 0.5  # Constant blue

    chw = np.transpose(rgb_hwc, (2, 0, 1))  # (3, H, W)
    nchw = np.expand_dims(chw, axis=0)      # (1, 3, H, W)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Heatmap of cosine similarities
    im = axes[0].imshow(cos_sim, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("Pairwise Headline Cosine Similarity")
    axes[0].set_xticks(range(len(headlines)))
    axes[0].set_yticks(range(len(headlines)))
    axes[0].set_xticklabels([f"H{i+1}" for i in range(len(headlines))])
    axes[0].set_yticklabels([f"H{i+1}" for i in range(len(headlines))])
    for i in range(len(headlines)):
        for j in range(len(headlines)):
            axes[0].text(j, i, f"{cos_sim[i, j]:.2f}", ha="center", va="center", color="black" if cos_sim[i,j] < 0.6 else "white")
    fig.colorbar(im, ax=axes[0])

    # Display the 3 channels unpacked from (3, H, W)
    combined = np.hstack([chw[0], chw[1], chw[2]])
    axes[1].imshow(combined, cmap="gray")
    axes[1].set_title(f"Unpacked CHW Channels (R, G, B) | Tensor shape: {nchw.shape}")
    axes[1].set_axis_off()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def demo_svd_scree(out_dir: Union[str, Path] = "docs/fig") -> Path:
    """Demo 3: Truncated SVD of TF-IDF vocabulary matrix and scree plot."""
    out_path = Path(out_dir) / "sandbox_svd_scree.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    corpus = [
        "breaking news president announces new federal policy in capital",
        "parliament passes historic financial regulation bill after debate",
        "viral image claims city square flooded with muddy river water",
        "fact check photo shows old movie set not real flood disaster",
        "satirical website reports aliens appointed to city council",
        "humorous post mocks local transport system delays",
        "new scientific study reveals quantum computing milestone achieved",
        "researchers demonstrate high fidelity quantum entanglement in lab",
        "doctored photograph circulates showing fake political protest sign",
        "forensic analysis confirms digital splicing in viral photograph",
    ]

    pipe = TfidfVectorizer(stop_words="english")
    x_tfidf = pipe.fit_transform(corpus)
    terms = np.array(pipe.get_feature_names_out())

    n_comp = min(8, x_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    svd.fit(x_tfidf)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Scree plot
    var_ratio = svd.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    comp_idx = np.arange(1, len(var_ratio) + 1)

    axes[0].bar(comp_idx, var_ratio, color="steelblue", alpha=0.7, label="Individual")
    axes[0].plot(comp_idx, cum_var, "ro-", label="Cumulative")
    axes[0].set_title("Truncated SVD Scree Plot (TF-IDF Text Matrix)")
    axes[0].set_xlabel("Singular Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Top words for first 2 components
    text_desc = "Top Tokens per Singular Vector:\n\n"
    for k in range(min(3, n_comp)):
        comp = svd.components_[k]
        top_idx = np.argsort(np.abs(comp))[::-1][:5]
        top_terms = [f"{terms[i]} ({comp[i]:+.2f})" for i in top_idx]
        text_desc += f"Component {k+1}:\n  " + ", ".join(top_terms) + "\n\n"

    axes[1].text(0.05, 0.5, text_desc, fontsize=10, family="monospace", va="center")
    axes[1].set_title("Leading Lexical Singular Loadings")
    axes[1].set_axis_off()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def demo_grad_check_plot(out_dir: Union[str, Path] = "docs/fig") -> Path:
    """Demo 4: Analytic vs. numerical finite difference gradient verification plot."""
    out_path = Path(out_dir) / "sandbox_grad_check.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)
    layer = Linear(in_dim=8, out_dim=4, rng=rng)
    x = rng.randn(5, 8).astype(np.float64)

    # Analytic forward & backward
    out = layer.forward(x)
    grad_out = np.ones_like(out)
    layer.backward(grad_out)

    analytic_w_grad = layer.grad_W.copy()

    # Numerical finite differences on weight parameters
    eps = 1e-5
    num_w_grad = np.zeros_like(layer.W)
    it = np.nditer(layer.W, flags=["multi_index"])

    while not it.finished:
        idx = it.multi_index
        old = layer.W[idx]

        layer.W[idx] = old + eps
        l_pos = np.sum(layer.forward(x))

        layer.W[idx] = old - eps
        l_neg = np.sum(layer.forward(x))

        layer.W[idx] = old
        num_w_grad[idx] = (l_pos - l_neg) / (2.0 * eps)
        it.iternext()

    # Relative error
    rel_error = np.abs(analytic_w_grad - num_w_grad) / (np.maximum(np.abs(analytic_w_grad), np.abs(num_w_grad)) + 1e-12)
    max_err = float(np.max(rel_error))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Scatter of analytic vs numerical
    axes[0].scatter(num_w_grad.flatten(), analytic_w_grad.flatten(), color="darkorange", alpha=0.8, edgecolor="k")
    min_v, max_v = float(min(num_w_grad.min(), analytic_w_grad.min())), float(max(num_w_grad.max(), analytic_w_grad.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "k--", label="Identity (y = x)")
    axes[0].set_title(f"Analytic vs Numerical Gradients (Max Rel Error: {max_err:.2e})")
    axes[0].set_xlabel("Numerical Gradient (Finite Diff)")
    axes[0].set_ylabel("Analytic Gradient (Backprop)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Relative error distribution
    axes[1].hist(rel_error.flatten(), bins=10, color="forestgreen", edgecolor="black", alpha=0.7)
    axes[1].set_title("Relative Error Distribution")
    axes[1].set_xlabel("Relative Error")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_all_sandbox_demos(out_dir: Union[str, Path] = "docs/fig") -> List[Path]:
    """Execute all four sandbox demos and save visualization figures."""
    p_dir = Path(out_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    print("Generating Sandbox Foundation Visualizations:")
    f1 = demo_broadcasting(p_dir)
    print(f"  [1/4] Broadcasting demo: {f1}")
    f2 = demo_inner_products_and_reshape(p_dir)
    print(f"  [2/4] Inner products & reshape: {f2}")
    f3 = demo_svd_scree(p_dir)
    print(f"  [3/4] Truncated SVD scree plot: {f3}")
    f4 = demo_grad_check_plot(p_dir)
    print(f"  [4/4] Gradient check plot: {f4}")

    return [f1, f2, f3, f4]


if __name__ == "__main__":
    run_all_sandbox_demos()
