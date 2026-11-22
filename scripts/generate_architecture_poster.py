"""Generate publication-grade dark-themed architecture flowchart matching NewsGuard design.

Produces:
- docs/fig/newsguard_architecture_flow.png
- understanding_and_study_guide/visual_diagrams/newsguard_architecture_flow.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_flowchart():
    # Setup dark canvas (high resolution, 9 x 13.5 inches at 300 DPI = 2700 x 4050 px)
    fig, ax = plt.subplots(figsize=(9, 13.5), dpi=300)
    
    BG_COLOR = '#070b13'
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis('off')

    # Color Palette matching modern dark UI
    C_BLUE = '#38bdf8'
    C_INDIGO = '#818cf8'
    C_CYAN = '#22d3ee'
    C_TEAL = '#2dd4bf'
    C_PURPLE = '#c084fc'
    C_VIOLET = '#a855f7'
    C_GREEN = '#34d399'
    C_AMBER = '#fbbf24'
    C_ROSE = '#fb7185'
    C_WHITE = '#f8fafc'
    C_MUTED = '#94a3b8'
    C_ARROW = '#475569'

    def draw_card(x, y, w, h, title, subtitle, border_color, bg_color='#0f172a', title_color=None, badge=None):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.6,
            edgecolor=border_color,
            facecolor=bg_color
        )
        ax.add_patch(box)
        
        tc = title_color if title_color else C_WHITE
        # Title
        ax.text(x + w / 2, y + h * 0.62, title,
                ha='center', va='center', fontsize=11, fontweight='bold', color=tc)
        
        # Subtitle
        ax.text(x + w / 2, y + h * 0.28, subtitle,
                ha='center', va='center', fontsize=8.2, color=C_MUTED)

        # Optional Badge Pill
        if badge:
            badge_box = patches.FancyBboxPatch(
                (x + w - 1.25, y + h - 0.22), 1.15, 0.20,
                boxstyle="round,pad=0.01,rounding_size=0.04",
                linewidth=0.8, edgecolor=border_color, facecolor=bg_color
            )
            ax.add_patch(badge_box)
            ax.text(x + w - 0.675, y + h - 0.12, badge,
                    ha='center', va='center', fontsize=6.2, fontweight='bold', color=border_color)

    def draw_arrow(x1, y1, x2, y2, color=C_ARROW, label=None, label_side='right'):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=1.6,
                mutation_scale=14,
                shrinkA=2,
                shrinkB=2,
            )
        )
        if label:
            lx = (x1 + x2) / 2 + (0.15 if label_side == 'right' else -0.15)
            ly = (y1 + y2) / 2
            ax.text(lx, ly, label, ha='left' if label_side == 'right' else 'right',
                    va='center', fontsize=7.2, color=C_MUTED, fontweight='bold')

    # ==========================================
    # 1. TOP HEADER / TITLE
    # ==========================================
    ax.text(4.5, 13.0, "NewsGuard: Multimodal Authenticity Architecture",
            ha='center', va='center', fontsize=14.5, fontweight='bold', color=C_WHITE)
    ax.text(4.5, 12.65, "True End-to-End Pipeline: Parallel Physical Forensics + Deep Multimodal Ensembling",
            ha='center', va='center', fontsize=8.5, color=C_MUTED)

    # ==========================================
    # 2. INPUT CARD
    # ==========================================
    draw_card(1.2, 11.2, 6.6, 1.05,
              "News Input",
              "Headline Text  +  Authentic News Photograph (RGB)",
              C_BLUE, bg_color='#0c1a30', title_color=C_BLUE)

    draw_arrow(4.5, 11.2, 4.5, 10.35)

    # ==========================================
    # 3. EXTRACTION LAYER (3 PARALLEL PATHWAYS)
    # ==========================================
    # Left: DistilBERT
    draw_card(0.5, 9.35, 2.45, 1.0,
              "DistilBERT",
              "Text Semantics (768-D [CLS])",
              C_INDIGO, bg_color='#101530', title_color=C_INDIGO)

    # Center: ResNet-50
    draw_card(3.275, 9.35, 2.45, 1.0,
              "ResNet-50 CNN",
              "Visual Scene (2048-D Vector)",
              C_BLUE, bg_color='#0b1d33', title_color=C_BLUE)

    # Right: ELA + SRM Forensics
    draw_card(6.05, 9.35, 2.45, 1.0,
              "ELA + SRM Forensics",
              "JPEG & Noise Residuals (6-D)",
              C_TEAL, bg_color='#092323', title_color=C_TEAL)

    # Input Distribution Arrows
    draw_arrow(2.5, 11.2, 1.725, 10.35, color=C_INDIGO)
    draw_arrow(4.5, 11.2, 4.5, 10.35, color=C_BLUE)
    draw_arrow(6.5, 11.2, 7.275, 10.35, color=C_TEAL)

    # ==========================================
    # 4. CROSS-MODAL ALIGNMENT & REDUCTION LAYER
    # ==========================================
    # ConsistencyHead (Takes Text 768-D + Vision 2048-D)
    draw_card(0.5, 7.6, 3.8, 1.05,
              "ConsistencyHead (Out-of-Context)",
              "Metric Alignment: Detects Reused Photos with False Headlines",
              C_CYAN, bg_color='#06202e', title_color=C_CYAN, badge="Contrastive")

    # PCA + TF-IDF SVD Reduction
    draw_card(4.7, 7.6, 3.8, 1.05,
              "PCA + TF-IDF SVD Reduction",
              "128-D Vision PCA  +  128-D Text SVD  +  6-D Forensics",
              C_PURPLE, bg_color='#1f1035', title_color=C_PURPLE, badge="Compression")

    # Arrows from Extractors to Alignment & Reduction
    draw_arrow(1.725, 9.35, 1.725, 8.65, color=C_INDIGO)  # DistilBERT -> Consistency
    draw_arrow(4.0, 9.35, 3.0, 8.65, color=C_BLUE)        # ResNet -> Consistency
    draw_arrow(5.0, 9.35, 6.0, 8.65, color=C_BLUE)        # ResNet -> PCA
    draw_arrow(7.275, 9.35, 7.275, 8.65, color=C_TEAL)    # Forensics -> 6D Stats

    # ==========================================
    # 5. CANONICAL 262-D FEATURE VECTOR
    # ==========================================
    draw_card(1.2, 5.95, 6.6, 1.0,
              "Canonical 262-D Multimodal Feature Vector",
              "X = [ 128-D Vision PCA  ||  128-D Text SVD  ||  6-D Forensic Stats ]",
              C_VIOLET, bg_color='#250e3d', title_color=C_VIOLET)

    draw_arrow(6.6, 7.6, 5.5, 6.95, color=C_VIOLET)

    # ==========================================
    # 6. PARALLEL DEEP PROCESSING (CRUCIAL ARCHITECTURAL CORRECTION!)
    # ==========================================
    # Branch A: Dual-Head MLP Classifier (5-Fold Ensemble)
    draw_card(0.5, 4.15, 3.8, 1.15,
              "Dual-Head MLP (5-Fold Ensemble)",
              "Multi-Task Classification:\n6-Way Credibility + 2-Way Real/Fake Logits",
              C_GREEN, bg_color='#06281e', title_color=C_GREEN, badge="5x Soft Voting")

    # Branch B (PARALLEL!): 7-Channel ResNet-34 U-Net
    draw_card(4.7, 4.15, 3.8, 1.15,
              "7-Channel ResNet-34 U-Net",
              "Pixel-Level Manipulation Segmentation:\n3 RGB + 1 ELA + 3 SRM -> Tampering Heatmap",
              C_AMBER, bg_color='#2a1705', title_color=C_AMBER, badge="Parallel Vision")

    # Flow into MLP
    draw_arrow(3.0, 5.95, 2.4, 5.3, color=C_GREEN)

    # Flow into U-Net directly from raw inputs & forensics (Parallel pathway)
    # Route an arrow from right side of input/forensics down to U-Net
    ax.annotate(
        '', xy=(7.0, 5.3), xytext=(7.8, 9.35),
        arrowprops=dict(
            arrowstyle="-|>",
            color=C_AMBER,
            lw=1.6,
            mutation_scale=14,
            connectionstyle="arc3,rad=-0.15"
        )
    )
    ax.text(8.35, 7.1, "7-Channel\nRaw Pixels\n(RGB+ELA+SRM)",
            ha='center', va='center', fontsize=7.2, color=C_AMBER, fontweight='bold')

    # ==========================================
    # 7. TRIPARTITE DECISION RULES & GUARDRAILS
    # ==========================================
    draw_card(1.2, 2.4, 6.6, 1.1,
              "Decision Rules & Calibrated Guardrails",
              "Temperature Scaling (T=1.14, ECE 2.11%)  +  Consistency Alignment Guardrails\nIntegrates: Class Probabilities  +  Consistency Score  +  % Tampered Edit Area",
              C_ROSE, bg_color='#260c14', title_color=C_ROSE)

    # Both parallel branches merge into Decision Rules!
    draw_arrow(2.4, 4.15, 3.0, 3.5, color=C_GREEN, label="Probabilities")
    draw_arrow(6.6, 4.15, 6.0, 3.5, color=C_AMBER, label="Tampering %")
    draw_arrow(1.2, 7.6, 1.8, 3.5, color=C_CYAN, label="Consistency")

    # ==========================================
    # 8. FINAL TRIAGE RESULT
    # ==========================================
    draw_card(0.8, 0.45, 7.4, 1.35,
              "Final NewsGuard Triage Verdict",
              "Verdict Band:  [ Safe / Low Risk ]  |  [ Amber Review ]  |  [ High Risk Fake ]\n"
              "Output Payload: Authenticity Label  +  6-Way Category  +  Calibrated %  +  Pixel Heatmap",
              C_GREEN, bg_color='#032014', title_color='#4ade80')

    draw_arrow(4.5, 2.4, 4.5, 1.8, color=C_GREEN)

    # Set canvas boundaries
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 13.5)
    plt.tight_layout()

    # Save to both target locations
    out1 = Path("docs/fig/newsguard_architecture_flow.png")
    out2 = Path("understanding_and_study_guide/visual_diagrams/newsguard_architecture_flow.png")
    
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out1, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.savefig(out2, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()

    print(f"Flowchart successfully generated and saved to:")
    print(f"  1. {out1}")
    print(f"  2. {out2}")

if __name__ == "__main__":
    generate_flowchart()
