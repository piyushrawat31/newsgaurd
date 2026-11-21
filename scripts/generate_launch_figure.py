"""Generate high-resolution launch lifecycle diagram for NewsGuard.

Generates:
  docs/fig/fig4_launch_lifecycle.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path("docs/fig")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def create_launch_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=250)
    ax.set_facecolor('#ffffff')
    fig.patch.set_facecolor('#ffffff')
    ax.axis('off')

    # Title Block
    ax.text(5.0, 4.95, "NewsGuard: Model Launch & Request Execution Lifecycle",
            ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a')
    ax.text(5.0, 4.65, "End-to-End Sequence: From 'python -m ng.app' to Calibrated Triage Output",
            ha='center', va='center', fontsize=8.5, color='#64748b')

    # Colors
    C_BLUE = '#0284c7'
    C_INDIGO = '#4f46e5'
    C_GREEN = '#16a34a'
    C_ORANGE = '#d97706'
    C_BORDER = '#cbd5e1'

    def draw_step_card(x, y, w, h, step_num, title, items, color, bg):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
                                     linewidth=1.2, edgecolor=color, facecolor=bg)
        ax.add_patch(box)
        # Header Badge
        badge = patches.FancyBboxPatch((x + 0.1, y + h - 0.35), 0.7, 0.22,
                                       boxstyle="round,pad=0.02,rounding_size=0.05",
                                       facecolor=color, edgecolor='none')
        ax.add_patch(badge)
        ax.text(x + 0.45, y + h - 0.24, step_num, ha='center', va='center', fontsize=7, fontweight='bold', color='#ffffff')
        ax.text(x + 0.9, y + h - 0.24, title, ha='left', va='center', fontsize=8, fontweight='bold', color=color)

        # Body items
        y_text = y + h - 0.55
        for item in items:
            ax.text(x + 0.15, y_text, item, ha='left', va='top', fontsize=6.5, color='#334155')
            y_text -= 0.28

    def draw_arrow(x1, y1, x2, y2, color='#64748b'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.3, mutation_scale=10))

    # Row 1: Initialization & Boot Sequence (Left to Right)
    draw_step_card(0.2, 2.5, 2.9, 1.8, "Stage 1", "Hardware & Device", [
        "• Invokes ng.utils.get_device()",
        "• Checks CUDA (NVIDIA GTX 1650)",
        "• Auto fallback to CPU if unavailable",
        "• Sets deterministic seed = 42"
    ], C_BLUE, '#f0f9ff')

    draw_step_card(3.5, 2.5, 3.1, 1.8, "Stage 2", "Feature Extractors & Transforms", [
        "• Loads DistilBERT (local_files_only)",
        "• Loads ResNet-50 visual backbone",
        "• Loads PCA (128-D) from data/cache/",
        "• Loads TF-IDF SVD (128-D) from data/cache/"
    ], C_INDIGO, '#eef2ff')

    draw_step_card(7.0, 2.5, 2.8, 1.8, "Stage 3", "Load Checkpoints & Server", [
        "• unet_best.pt (7-ch ResNet-34 U-Net)",
        "• head_mlp.pt, head_cross.pt, cons.pt",
        "• DualStackThreadingServer binds :7860",
        "• Ready for concurrent HTTP requests"
    ], C_ORANGE, '#fffbeb')

    draw_arrow(3.1, 3.4, 3.5, 3.4, C_BLUE)
    draw_arrow(6.6, 3.4, 7.0, 3.4, C_INDIGO)

    # Downward transition to Request Execution
    draw_arrow(8.4, 2.5, 8.4, 2.05, '#64748b')

    # Row 2: Live Request Execution (Right to Left)
    draw_step_card(6.8, 0.2, 3.0, 1.8, "Stage 4", "Dual-Stream Extraction", [
        "• POST /api/analyze (Headline + Image)",
        "• ELA (Q=90) + 3 SRM filters (K1-3)",
        "• 7-Channel Tensor (384x384x7)",
        "• ResNet-50 tokens + DistilBERT CLS"
    ], C_INDIGO, '#eef2ff')

    draw_step_card(3.5, 0.2, 3.0, 1.8, "Stage 5", "Deep Inference & Calibration", [
        "• U-Net: Tampering Segmentation Mask",
        "• CrossFusion: 4-head patch attention",
        "• Consistency: 256-D cosine similarity",
        "• Temperature Scaling (T > 0) -> ECE"
    ], C_BLUE, '#f0f9ff')

    draw_step_card(0.2, 0.2, 3.0, 1.8, "Stage 6", "Policy Triage & Delivery", [
        "• ng.rules evaluates signals & thresholds",
        "• Assigns: LOW RISK / REVIEW / HIGH RISK",
        "• Generates 4 base64 evidence overlays",
        "• HTTP 200 OK delivered in ~2.2 seconds"
    ], C_GREEN, '#f0fdf4')

    draw_arrow(6.8, 1.1, 6.5, 1.1, C_INDIGO)
    draw_arrow(3.5, 1.1, 3.2, 1.1, C_BLUE)

    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 5.3)
    plt.tight_layout()
    p = OUT_DIR / "fig4_launch_lifecycle.png"
    plt.savefig(p, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved: {p}")


if __name__ == "__main__":
    create_launch_diagram()
