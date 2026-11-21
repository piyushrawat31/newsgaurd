"""Generate crisp, publication-grade figures for NewsGuard Master Viva PDF.

Generates:
1. docs/fig/fig1_architecture_flowchart.png - Dual-stream architecture schematic
2. docs/fig/fig2_roadmap_timeline.png       - 13-phase engineering roadmap
3. docs/fig/fig3_mindmap_tree.png          - 5-branch hierarchical mind map
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path("docs/fig")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Shared styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def create_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=250)
    ax.set_facecolor('#f8fafc')
    fig.patch.set_facecolor('#ffffff')
    ax.axis('off')

    # Title
    ax.text(5.0, 5.0, "NewsGuard: Dual-Stream Multimodal Architecture Flow", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')
    ax.text(5.0, 4.65, "Combines Physics-Based Forensics (U-Net) with Semantic Deep Transformers (CrossFusion)", 
            ha='center', va='center', fontsize=9, color='#475569')

    # Color definitions
    C_BLUE = '#0284c7'
    C_INDIGO = '#4f46e5'
    C_SLATE = '#1e293b'
    C_GREEN = '#16a34a'
    C_BORDER = '#cbd5e1'

    def draw_box(x, y, w, h, title, subtitle, color, bg='#ffffff'):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                     linewidth=1.2, edgecolor=color, facecolor=bg)
        ax.add_patch(box)
        ax.text(x + w/2, y + h*0.65, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color=color)
        ax.text(x + w/2, y + h*0.30, subtitle, ha='center', va='center', fontsize=7, color='#334155')

    def draw_arrow(x1, y1, x2, y2, color='#64748b'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2, mutation_scale=10))

    # Column 1: Inputs
    draw_box(0.2, 3.2, 1.8, 0.9, "Headline Text", "Raw Claim String\nTokens <= 128", C_INDIGO, '#eef2ff')
    draw_box(0.2, 1.2, 1.8, 0.9, "News Image (RGB)", "Native Pixel Grid\n384 x 384 x 3", C_BLUE, '#f0f9ff')

    # Column 2: Forensics & Features
    draw_box(2.5, 3.2, 2.0, 0.9, "DistilBERT (768-D)", "Pretrained Transformer\nFrozen [CLS] Vector", C_INDIGO)
    draw_box(2.5, 2.0, 2.0, 0.9, "ResNet-50 Features", "2048-D Pooled Vector +\n49 Visual Patch Tokens", C_BLUE)
    draw_box(2.5, 0.4, 2.0, 1.3, "7-Channel Forensics", "• RGB (3 channels)\n• ELA Residuals (Q=90)\n• 3 SRM Kernels (K1-3)", C_SLATE, '#f1f5f9')

    # Connections 1 -> 2
    draw_arrow(2.0, 3.65, 2.5, 3.65, C_INDIGO)
    draw_arrow(2.0, 1.65, 2.5, 2.45, C_BLUE)
    draw_arrow(2.0, 1.65, 2.5, 1.05, C_SLATE)

    # Column 3: Deep Processing Modules
    draw_box(5.0, 3.2, 2.2, 0.9, "CrossFusion Attention", "2-layer, 4-head Transformer\nText Queries Visual Patches", C_INDIGO, '#eef2ff')
    draw_box(5.0, 2.0, 2.2, 0.9, "Consistency & MLP Head", "Shared 256-D Metric Space\nDual-Head Classification", C_BLUE)
    draw_box(5.0, 0.6, 2.2, 1.1, "7-Channel ResNet-34 U-Net", "Encoder-Decoder + Skips\nLoss: Dice + BCE", C_SLATE, '#f1f5f9')

    # Connections 2 -> 3
    draw_arrow(4.5, 3.65, 5.0, 3.65, C_INDIGO)
    draw_arrow(4.5, 2.45, 5.0, 3.5, C_INDIGO)
    draw_arrow(4.5, 2.45, 5.0, 2.45, C_BLUE)
    draw_arrow(4.5, 1.05, 5.0, 1.15, C_SLATE)

    # Column 4: Calibrated Triage Engine
    draw_box(7.7, 2.2, 2.1, 1.7, "Temperature Scaling &\nPolicy Triage Engine", "• T > 0 NLL Optimization\n• Minimizes ECE\n• Explainable Audit Rules", C_GREEN, '#f0fdf4')
    draw_box(7.7, 0.6, 2.1, 1.1, "Pixel Tampering Mask", "Binary Localization Map\nFlagged Edit Area (%)", C_SLATE, '#f8fafc')

    # Connections 3 -> 4
    draw_arrow(7.2, 3.65, 7.7, 3.2, C_GREEN)
    draw_arrow(7.2, 2.45, 7.7, 2.9, C_GREEN)
    draw_arrow(7.2, 1.15, 7.7, 1.15, C_SLATE)
    draw_arrow(8.75, 1.7, 8.75, 2.2, C_SLATE)

    # Output Pills
    ax.text(8.75, 0.2, "Verdict: [LOW RISK] | [REVIEW] | [HIGH RISK]",
            ha='center', va='center', fontsize=7.5, fontweight='bold', color='#15803d')

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.3)
    plt.tight_layout()
    p = OUT_DIR / "fig1_architecture_flowchart.png"
    plt.savefig(p, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}")


def create_roadmap_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=250)
    ax.set_facecolor('#ffffff')
    fig.patch.set_facecolor('#ffffff')
    ax.axis('off')

    ax.text(5.0, 4.6, "NewsGuard: 13-Phase Engineering Build Roadmap", 
            ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a')
    ax.text(5.0, 4.25, "Systematic Progression from Foundations to Calibrated Deployment", 
            ha='center', va='center', fontsize=8.5, color='#64748b')

    # Stages (3 columns)
    stages = [
        ("STAGE 1: DATA & FORENSICS", 0.3, 3.0, "#0284c7", "#f0f9ff", [
            ("Phase 0", "Scaffold, Seeded Config & Demo Data"),
            ("Phase 1", "Schema & Submission-ID Leakage Defense"),
            ("Phase 2", "Synthetic Forgery Generator (Splicing/Copy)"),
            ("Phase 3", "Forensic Extraction (7-ch ELA + SRM)")
        ]),
        ("STAGE 2: DEEP LEARNING MODELS", 3.6, 3.0, "#4f46e5", "#eef2ff", [
            ("Phase 4", "Pretrained ResNet-50 & DistilBERT Caching"),
            ("Phase 5", "7-Channel ResNet-34 U-Net (Dice + BCE)"),
            ("Phase 6", "NumPy Autograd & Dual-Head MLP Head"),
            ("Phase 7", "Consistency Head (Caption Swap F1=1.0)"),
            ("Phase 8", "CrossFusion Attention Transformer"),
            ("Phase 9", "Conv-VAE Patch Generator (ELBO Loss)")
        ]),
        ("STAGE 3: CALIBRATION & TRIAGE", 6.9, 3.0, "#16a34a", "#f0fdf4", [
            ("Phase 10", "Temperature Scaling (T > 0) & ECE Evals"),
            ("Phase 11", "Unified Pipeline & Web Dashboard (:7860)"),
            ("Phase 12", "Fundamental Learning Rules (Oja, LMS, RBM)"),
            ("Post-Phase", "Critical 250x PCA Scale Fix & Resilience")
        ])
    ]

    for title, x, w, border_col, bg_col, phases in stages:
        # Header banner
        header = patches.FancyBboxPatch((x, 3.75), w, 0.35, boxstyle="round,pad=0.03,rounding_size=0.08",
                                        linewidth=1, edgecolor=border_col, facecolor=border_col)
        ax.add_patch(header)
        ax.text(x + w/2, 3.92, title, ha='center', va='center', fontsize=7.5, fontweight='bold', color='#ffffff')

        # Container box
        box = patches.FancyBboxPatch((x, 0.4), w, 3.25, boxstyle="round,pad=0.04,rounding_size=0.1",
                                     linewidth=1, edgecolor=border_col, facecolor=bg_col)
        ax.add_patch(box)

        # Draw phase items
        y_step = 3.25 / (len(phases) + 0.5)
        for i, (p_num, p_desc) in enumerate(phases):
            py = 3.6 - (i + 1) * y_step
            # Badge
            badge = patches.FancyBboxPatch((x + 0.1, py - 0.12), 0.7, 0.24, boxstyle="round,pad=0.02,rounding_size=0.05",
                                           facecolor=border_col, edgecolor='none')
            ax.add_patch(badge)
            ax.text(x + 0.45, py, p_num, ha='center', va='center', fontsize=6.5, fontweight='bold', color='#ffffff')
            ax.text(x + 0.88, py, p_desc, ha='left', va='center', fontsize=6.5, color='#1e293b', wrap=True)

    ax.set_xlim(0, 10.2)
    ax.set_ylim(0.2, 4.9)
    plt.tight_layout()
    p = OUT_DIR / "fig2_roadmap_timeline.png"
    plt.savefig(p, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}")


def create_mindmap_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=250)
    ax.set_facecolor('#ffffff')
    fig.patch.set_facecolor('#ffffff')
    ax.axis('off')

    # Central Hub
    hub = patches.FancyBboxPatch((3.8, 2.0), 2.4, 1.0, boxstyle="round,pad=0.08,rounding_size=0.2",
                                 facecolor='#0f172a', edgecolor='#38bdf8', linewidth=2)
    ax.add_patch(hub)
    ax.text(5.0, 2.6, "NEWSGUARD", ha='center', va='center', fontsize=12, fontweight='bold', color='#38bdf8')
    ax.text(5.0, 2.25, "Multimodal Verification\n& Explainable Triage", ha='center', va='center', fontsize=7.5, color='#f8fafc')

    # 5 Key Branches
    branches = [
        ("1. Digital Forensics", "• Error Level Analysis (Q=90)\n• 3 SRM Steganalysis Filters\n• 6-D Forensic Statistics\n• 7-Channel Input Tensor", 1.2, 3.4, '#0284c7', '#f0f9ff'),
        ("2. Visual Segmentation", "• ResNet-34 U-Net Encoder\n• 4-Stage Skip Decoder\n• Compound Soft Dice + BCE\n• Pixel Manipulation Mask", 1.2, 0.6, '#0284c7', '#f0f9ff'),
        ("3. Multimodal Semantics", "• Frozen DistilBERT [CLS]\n• Frozen ResNet-50 Features\n• CrossFusion Transformer\n• Consistency Metric Head", 6.8, 3.4, '#4f46e5', '#eef2ff'),
        ("4. Reliability & Calibration", "• Temperature Scaling (T > 0)\n• NLL Validation Optimization\n• 15-Bin Expected Calib. Error\n• Monotonic Confidence Fix", 6.8, 0.6, '#16a34a', '#f0fdf4'),
        ("5. Operational Integrity", "• Leak-Free Grouped Splits\n• 250x PCA Normalization Fix\n• Zero Cloud APIs (100% Offline)\n• Audit Trail Decision Rules", 5.0, 4.1, '#d97706', '#fffbeb')
    ]

    for title, desc, bx, by, color, bg in branches:
        # Connecting lines
        ax.plot([5.0, bx + 1.0], [2.5, by + 0.4], color=color, lw=1.5, linestyle='-', alpha=0.6, zorder=1)

        box = patches.FancyBboxPatch((bx, by), 2.0, 0.8, boxstyle="round,pad=0.05,rounding_size=0.1",
                                     linewidth=1.2, edgecolor=color, facecolor=bg, zorder=2)
        ax.add_patch(box)
        ax.text(bx + 1.0, by + 0.62, title, ha='center', va='center', fontsize=7.5, fontweight='bold', color=color, zorder=3)
        ax.text(bx + 0.1, by + 0.32, desc, ha='left', va='center', fontsize=6, color='#334155', zorder=3)

    ax.set_xlim(0.8, 9.2)
    ax.set_ylim(0.2, 4.9)
    plt.tight_layout()
    p = OUT_DIR / "fig3_mindmap_tree.png"
    plt.savefig(p, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}")


if __name__ == "__main__":
    create_architecture_diagram()
    create_roadmap_diagram()
    create_mindmap_diagram()
    print("All 3 figures successfully generated in docs/fig/")
