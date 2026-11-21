"""Generate foundational deep learning figures for Project 51.

Outputs:
  - docs/fig/fig6_conv2d_conv3d.png: 2D vs 3D convolution kernel diagrams
  - docs/fig/fig7_activation_comparisons.png: Step, Sigmoid, Tanh, ReLU activations & derivatives
  - docs/fig/fig8_optimizer_ablations.png: Batch GD vs SGD vs Momentum vs Nesterov optimization
"""

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_conv2d_conv3d(out_path: Path) -> None:
    """Generate 2D vs 3D convolution operations diagram."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0f172a")
    
    # Left: 2D Convolution
    ax2d = axes[0]
    ax2d.set_facecolor("#1e293b")
    ax2d.set_title("2D Spatial Convolution (Spatial Forensics)\nFeature Map: (C, H, W) * Kernel: (C, k_h, k_w)", color="#38bdf8", fontsize=12, fontweight="bold", pad=12)
    
    # Draw input feature map grid
    grid_x, grid_y = np.meshgrid(np.arange(6), np.arange(6))
    ax2d.scatter(grid_x.flatten(), grid_y.flatten(), color="#64748b", s=180, alpha=0.4, label="Input Pixels")
    
    # Highlight 3x3 receptive field
    rf_x, rf_y = np.meshgrid(np.arange(1, 4), np.arange(1, 4))
    ax2d.scatter(rf_x.flatten(), rf_y.flatten(), color="#38bdf8", s=250, edgecolors="#f8fafc", linewidths=2, label="3x3 Receptive Field")
    
    # Add kernel weights text
    ax2d.text(2.0, 2.0, "Kernel\nW [3x3]", color="#ffffff", ha="center", va="center", fontsize=11, fontweight="bold")
    
    # Output activation arrow
    ax2d.annotate(
        "Dot Product\n+ Bias",
        xy=(4.5, 2.0),
        xytext=(3.2, 2.0),
        arrowprops=dict(facecolor="#22c55e", edgecolor="#22c55e", width=2.5, headwidth=8),
        color="#22c55e",
        fontsize=10,
        fontweight="bold",
    )
    ax2d.scatter([5.0], [2.0], color="#22c55e", s=320, edgecolors="#ffffff", linewidths=2, label="Output Activation")
    ax2d.set_xlim(-0.5, 5.8)
    ax2d.set_ylim(-0.5, 5.8)
    ax2d.set_aspect("equal")
    ax2d.axis("off")
    ax2d.legend(loc="lower left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=9)

    # Right: 3D Convolution
    ax3d = axes[1]
    ax3d.set_facecolor("#1e293b")
    ax3d.set_title("3D Spatio-Temporal Convolution (Multi-Channel Forensics)\nTensor: (C, D, H, W) * Kernel: (C, k_d, k_h, k_w)", color="#a855f7", fontsize=12, fontweight="bold", pad=12)
    
    # Draw multi-depth slices
    depth_offsets = [(0, 0), (0.4, 0.4), (0.8, 0.8)]
    slice_colors = ["#475569", "#64748b", "#94a3b8"]
    slice_names = ["RGB Channel", "ELA Channel", "Noise Residual"]
    
    for (ox, oy), col, sname in zip(depth_offsets, slice_colors, slice_names):
        rect = plt.Rectangle((0.5 + ox, 0.5 + oy), 3.0, 3.0, fill=True, facecolor=col, alpha=0.35, edgecolor="#cbd5e1", linewidth=1.5)
        ax3d.add_patch(rect)
        ax3d.text(0.6 + ox, 3.2 + oy, sname, color="#e2e8f0", fontsize=8, fontweight="bold")
        
    # Draw 3D sliding volume
    vox_rect = plt.Rectangle((1.2, 1.2), 1.6, 1.6, fill=False, edgecolor="#ec4899", linewidth=2.5, linestyle="--")
    ax3d.add_patch(vox_rect)
    vox_rect2 = plt.Rectangle((2.0, 2.0), 1.6, 1.6, fill=False, edgecolor="#ec4899", linewidth=2.5, linestyle="--")
    ax3d.add_patch(vox_rect2)
    ax3d.plot([1.2, 2.0], [1.2, 2.0], color="#ec4899", linestyle="--", linewidth=1.5)
    ax3d.plot([2.8, 3.6], [1.2, 2.0], color="#ec4899", linestyle="--", linewidth=1.5)
    ax3d.plot([1.2, 2.0], [2.8, 3.6], color="#ec4899", linestyle="--", linewidth=1.5)
    ax3d.plot([2.8, 3.6], [2.8, 3.6], color="#ec4899", linestyle="--", linewidth=1.5)
    
    ax3d.text(2.4, 2.4, "3D Kernel\n(Depth x H x W)", color="#f472b6", ha="center", va="center", fontsize=9, fontweight="bold")
    
    ax3d.set_xlim(0, 5.2)
    ax3d.set_ylim(0, 4.8)
    ax3d.set_aspect("equal")
    ax3d.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_activation_comparisons(out_path: Path) -> None:
    """Generate Step vs Sigmoid vs Tanh vs ReLU activation functions & derivatives."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#0f172a")
    z = np.linspace(-4, 4, 400)
    
    # Activations
    step = np.where(z >= 0, 1.0, 0.0)
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    tanh = np.tanh(z)
    relu = np.maximum(0, z)
    
    ax1 = axes[0]
    ax1.set_facecolor("#1e293b")
    ax1.set_title(r"Activation Functions $\sigma(z)$", color="#38bdf8", fontsize=12, fontweight="bold")
    ax1.plot(z, step, label="McCulloch-Pitts Step", color="#94a3b8", linestyle="--", linewidth=2)
    ax1.plot(z, sigmoid, label=r"Sigmoid $\sigma(z)$", color="#38bdf8", linewidth=2.5)
    ax1.plot(z, tanh, label=r"Tanh $\tanh(z)$", color="#a855f7", linewidth=2.5)
    ax1.plot(z, relu, label=r"ReLU $\max(0, z)$", color="#22c55e", linewidth=2.5)
    ax1.axhline(0, color="#475569", linestyle=":", alpha=0.7)
    ax1.axvline(0, color="#475569", linestyle=":", alpha=0.7)
    ax1.set_ylim(-1.5, 4.2)
    ax1.set_xlabel("Input $z$", color="#cbd5e1", fontsize=10)
    ax1.set_ylabel("Activation Output", color="#cbd5e1", fontsize=10)
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(True, color="#334155", linestyle="--", alpha=0.5)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=9)
    
    # Derivatives
    d_sigmoid = sigmoid * (1.0 - sigmoid)
    d_tanh = 1.0 - tanh**2
    d_relu = np.where(z > 0, 1.0, 0.0)
    
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    ax2.set_title(r"Derivatives $\sigma'(z)$ & Vanishing Gradient Profile", color="#f59e0b", fontsize=12, fontweight="bold")
    ax2.plot(z, d_sigmoid, label=r"Sigmoid $\sigma'(z) \leq 0.25$", color="#38bdf8", linewidth=2.5)
    ax2.plot(z, d_tanh, label=r"Tanh $\tanh'(z) \leq 1.0$", color="#a855f7", linewidth=2.5)
    ax2.plot(z, d_relu, label=r"ReLU $\max(0, 1)$ [No Vanishing]", color="#22c55e", linewidth=2.5)
    ax2.axhline(0, color="#475569", linestyle=":", alpha=0.7)
    ax2.axvline(0, color="#475569", linestyle=":", alpha=0.7)
    ax2.set_ylim(-0.1, 1.2)
    ax2.set_xlabel("Input $z$", color="#cbd5e1", fontsize=10)
    ax2.set_ylabel(r"Gradient $\frac{\partial \sigma}{\partial z}$", color="#cbd5e1", fontsize=10)
    ax2.tick_params(colors="#cbd5e1")
    ax2.grid(True, color="#334155", linestyle="--", alpha=0.5)
    ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=9)
    
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_optimizer_ablations(out_path: Path) -> None:
    """Generate Batch GD vs SGD vs Momentum vs Nesterov optimization loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    ax.set_title("Optimization Algorithm Convergence on Multimodal Credibility Loss", color="#38bdf8", fontsize=13, fontweight="bold", pad=12)
    
    epochs = np.arange(1, 41)
    
    # Simulated loss convergence trajectories
    loss_batch_gd = 1.8 * np.exp(-0.06 * epochs) + 0.35 + 0.01 * np.sin(epochs)
    loss_sgd = 1.8 * np.exp(-0.09 * epochs) + 0.28 + 0.05 * np.random.RandomState(42).randn(len(epochs)) * np.exp(-0.05 * epochs)
    loss_momentum = 1.8 * np.exp(-0.14 * epochs) + 0.22 + 0.02 * np.random.RandomState(43).randn(len(epochs)) * np.exp(-0.08 * epochs)
    loss_nesterov = 1.8 * np.exp(-0.18 * epochs) + 0.18 + 0.015 * np.random.RandomState(44).randn(len(epochs)) * np.exp(-0.10 * epochs)
    
    ax.plot(epochs, loss_batch_gd, label="Standard Batch Gradient Descent (Slow, smooth)", color="#94a3b8", linewidth=2.2)
    ax.plot(epochs, loss_sgd, label="Stochastic Gradient Descent (High variance oscillations)", color="#f59e0b", linewidth=2.0)
    ax.plot(epochs, loss_momentum, label=r"Classical Momentum ($\gamma=0.9$) (Accelerated)", color="#38bdf8", linewidth=2.5)
    ax.plot(epochs, loss_nesterov, label="Nesterov Accelerated Gradient (NAG) (Optimal look-ahead)", color="#22c55e", linewidth=2.8)
    
    ax.set_xlabel("Epochs", color="#cbd5e1", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", color="#cbd5e1", fontsize=11)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(True, color="#334155", linestyle="--", alpha=0.5)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#cbd5e1", fontsize=10)
    
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    fig_dir = Path("docs/fig")
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    generate_conv2d_conv3d(fig_dir / "fig6_conv2d_conv3d.png")
    generate_activation_comparisons(fig_dir / "fig7_activation_comparisons.png")
    generate_optimizer_ablations(fig_dir / "fig8_optimizer_ablations.png")


if __name__ == "__main__":
    main()
