"""Generate high-resolution dataset, dimensions, and DL algorithms diagram for NewsGuard.

Generates:
  docs/fig/fig5_dataset_dimensions.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path("docs/fig")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def create_dataset_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=250)
    ax.set_facecolor('#ffffff')
    fig.patch.set_facecolor('#ffffff')
    ax.axis('off')

    # Title Block
    ax.text(5.0, 4.95, "NewsGuard: Dataset Provenance, Tensor Dimensions & Deep Learning Algorithms",
            ha='center', va='center', fontsize=12.5, fontweight='bold', color='#0f172a')
    ax.text(5.0, 4.65, "Multimodal Data Flow: Ingestion, Preprocessing, Dimensions, Loss Functions & Models",
            ha='center', va='center', fontsize=8.5, color='#64748b')

    C_BLUE = '#0284c7'
    C_INDIGO = '#4f46e5'
    C_GREEN = '#16a34a'
    C_SLATE = '#1e293b'
    C_ORANGE = '#d97706'

    def draw_card(x, y, w, h, title, subtitle, bullets, border_col, bg_col):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
                                     linewidth=1.2, edgecolor=border_col, facecolor=bg_col)
        ax.add_patch(box)
        # Header banner
        header = patches.FancyBboxPatch((x, y + h - 0.32), w, 0.32,
                                        boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=border_col, edgecolor='none')
        ax.add_patch(header)
        ax.text(x + w/2, y + h - 0.16, title, ha='center', va='center', fontsize=7.5, fontweight='bold', color='#ffffff')
        if subtitle:
            ax.text(x + w/2, y + h - 0.45, subtitle, ha='center', va='center', fontsize=6.5, fontweight='bold', color=border_col)

        # Bullets
        y_text = y + h - 0.65
        for b in bullets:
            ax.text(x + 0.1, y_text, b, ha='left', va='top', fontsize=6, color='#334155')
            y_text -= 0.22

    # Column 1: Datasets & Leakage Defense
    draw_card(0.2, 0.2, 2.9, 4.2, "1. DATASETS & PROVENANCE", "Fakeddit, CASIA v2 & Synthetic", [
        "• Fakeddit Dataset (Multimodal):",
        "  - Reddit posts: Title text + Post image",
        "  - 6-Way: True, Satire, Misleading,",
        "    Manipulated, False Conn, Imposter",
        "  - 2-Way: Genuine (0) vs Fake (1)",
        "• CASIA v2 (Tampering Benchmark):",
        "  - 7,491 Authentic + 5,123 Tampered",
        "  - Pixel ground-truth binary masks",
        "• Leakage Defense (Critical):",
        "  - Grouped by Reddit Submission ID",
        "  - pHash clustering (Hamming dist <= 6)",
        "  - Duplicate viral images kept strictly",
        "    in training split (0 test leaks!)"
    ], C_BLUE, '#f0f9ff')

    # Column 2: Dimensions & Preprocessing
    draw_card(3.5, 0.2, 3.1, 4.2, "2. TENSOR DIMENSIONS", "Feature Preprocessing & Caching", [
        "• Headline Text Modality:",
        "  - Token IDs: (B, <= 128) tokens",
        "  - DistilBERT Context: (B, 768) [CLS]",
        "  - TF-IDF Truncated SVD: (B, 128)",
        "• News Image Modality:",
        "  - Raw Input: (B, H, W, 3) RGB",
        "  - ResNet-50 Input: (B, 3, 224, 224)",
        "  - ResNet-50 Pooled: (B, 2048) -> PCA (128)",
        "  - ResNet-50 Spatial: (B, 49, 2048) patches",
        "• Forensic Stack (Vision Stream):",
        "  - ELA (Q=90) residual: (B, 1, 384, 384)",
        "  - 3 SRM High-Pass: (B, 3, 384, 384)",
        "  - 7-Channel Tensor: (B, 7, 384, 384)",
        "  - Forensic Scalars: (B, 6) summary stats"
    ], C_INDIGO, '#eef2ff')

    # Column 3: DL Algorithms & Models
    draw_card(7.0, 0.2, 3.0, 4.2, "3. DEEP LEARNING ALGORITHMS", "Loss Formulations & Optimization", [
        "• 7-Channel ResNet-34 U-Net (24.4M):",
        "  - Loss: Soft Dice Loss + BCE Loss",
        "  - Output: (B, 1, 384, 384) Tampering Mask",
        "• Multimodal Dual-Head MLP (300K):",
        "  - Input: 262-D (128 PCA + 128 SVD + 6 stats)",
        "  - Loss: CrossEntropy6 + lambda*BCE2",
        "• CrossFusion Transformer (2.3M):",
        "  - Text queries 49 visual patch tokens",
        "  - Output: (B, 1, 49) Cross-Attention Map",
        "• Consistency Head (985K params):",
        "  - Shared 256-D space; Cosine distance",
        "• Conv-VAE Generator (1.58M params):",
        "  - Reparameterization: z = mu + sigma*eps",
        "  - ELBO Loss: Reconstruction MSE + beta*KL"
    ], C_GREEN, '#f0fdf4')

    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 5.3)
    plt.tight_layout()
    p = OUT_DIR / "fig5_dataset_dimensions.png"
    plt.savefig(p, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}")


if __name__ == "__main__":
    create_dataset_diagram()
