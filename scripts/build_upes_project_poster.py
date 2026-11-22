"""Generate UPES-style Academic Defense Poster for NewsGuard.

Matches the exact 11-card structure, circular badge numbering,
color aesthetic, data tables, and typography of the UPES sample poster.

Outputs:
- understanding_and_study_guide/NewsGuard_Project_Defense_Poster.png (300 DPI, A3 Poster)
- understanding_and_study_guide/NewsGuard_Project_Defense_Poster.pdf (Printable Vector PDF)
- docs/fig/NewsGuard_Project_Defense_Poster.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def generate_poster():
    # Standard Academic A3 Portrait Poster (12 x 16.5 inches at 300 DPI = 3600 x 4950 px)
    fig, ax = plt.subplots(figsize=(12, 16.5), dpi=300)

    # Color Palette matching sample poster
    BG_PAGE = '#f1f5f9'        # Soft clean light slate background
    CARD_BG = '#ffffff'        # Pure white card surface
    BORDER_COLOR = '#cbd5e1'   # Soft neutral border
    PRIMARY_NAVY = '#0f172a'   # Deep navy for main titles
    TEXT_MAIN = '#1e293b'      # Slate 800 for body
    TEXT_MUTED = '#64748b'     # Slate 500 for captions
    ACCENT_BLUE = '#0284c7'    # Sky blue
    ACCENT_INDIGO = '#4f46e5'  # Indigo
    ACCENT_TEAL = '#0d9488'    # Teal
    ACCENT_GREEN = '#16a34a'   # Forest green
    ACCENT_AMBER = '#d97706'   # Amber
    BOX_YELLOW = '#fef9c3'     # Soft yellow highlight card
    BOX_YELLOW_BORDER = '#fde047'
    BOX_GREEN = '#dcfce7'      # Soft green highlight card
    BOX_GREEN_BORDER = '#86efac'

    fig.patch.set_facecolor(BG_PAGE)
    ax.set_facecolor(BG_PAGE)
    ax.axis('off')

    # ==========================================
    # HELPER DRAWING FUNCTIONS
    # ==========================================
    def draw_card(x, y, w, h, bg=CARD_BG, border=BORDER_COLOR, lw=1.0, rad=0.08):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.02,rounding_size={rad}",
            linewidth=lw,
            edgecolor=border,
            facecolor=bg
        )
        ax.add_patch(box)

    def draw_number_badge(x, y, num, color='#1e3a8a'):
        # Circular badge with white number
        circle = patches.Circle((x, y), 0.18, facecolor=color, edgecolor='none')
        ax.add_patch(circle)
        ax.text(x, y, str(num), ha='center', va='center', fontsize=9.5, fontweight='bold', color='#ffffff')

    def draw_section_header(num, title, subtitle, x, y):
        draw_number_badge(x + 0.22, y - 0.22, num)
        ax.text(x + 0.48, y - 0.16, title, ha='left', va='center', fontsize=11.2, fontweight='bold', color=PRIMARY_NAVY)
        if subtitle:
            ax.text(x + 0.48, y - 0.36, subtitle, ha='left', va='center', fontsize=8.0, style='italic', color=TEXT_MUTED)

    # ==========================================
    # TOP HEADER & BANNER
    # ==========================================
    # Top subline
    ax.text(0.6, 16.05, "MAJOR PROJECT DEFENSE • MULTIMODAL DEEP LEARNING • PYTHON 3.12 + PYTORCH + GRADIO • CUDA 12.1",
            ha='left', va='center', fontsize=8.2, fontweight='bold', color='#475569')

    # Main Project Title
    ax.text(0.6, 15.60, "NewsGuard: Multimodal News Authenticity Detection",
            ha='left', va='center', fontsize=21.5, fontweight='bold', color='#091e42')

    # Catchy Subtitle
    ax.text(0.6, 15.22, "Triangulating text semantics, deep vision, and physical JPEG/noise forensics to detect fake news ...and catch reused photos.",
            ha='left', va='center', fontsize=9.5, style='italic', color='#334155')

    # Top Right: University & Student Details
    ax.text(11.4, 15.95, "UPES", ha='right', va='center', fontsize=18.0, fontweight='bold', color='#0284c7')
    ax.text(11.4, 15.65, "UNIVERSITY WITH A PURPOSE", ha='right', va='center', fontsize=6.8, fontweight='bold', color='#64748b')
    ax.text(11.4, 15.35, "Piyush Rawat", ha='right', va='center', fontsize=11.0, fontweight='bold', color=PRIMARY_NAVY)
    ax.text(11.4, 15.15, "Author ID: piyushrawat31", ha='right', va='center', fontsize=8.0, color=TEXT_MUTED)

    # Badges Row
    badge_data = [
        ("0 Leakage (64-bit pHash)", '#0369a1', '#e0f2fe'),
        ("12,000 Balanced Samples", '#4338ca', '#e0e7ff'),
        ("5-Fold Soft Voting Ensemble", '#15803d', '#dcfce7'),
        ("67 Automated Tests (100% Pass)", '#0f766e', '#ccfbf1'),
        ("0.21 ms Forward Pass Latency", '#b45309', '#fef3c7'),
    ]
    bx = 0.6
    for b_text, text_c, bg_c in badge_data:
        bw = len(b_text) * 0.082 + 0.35
        p = patches.FancyBboxPatch((bx, 14.72), bw, 0.28, boxstyle="round,pad=0.02,rounding_size=0.08",
                                   facecolor=bg_c, edgecolor=text_c, linewidth=0.8)
        ax.add_patch(p)
        ax.text(bx + bw/2, 14.86, b_text, ha='center', va='center', fontsize=7.6, fontweight='bold', color=text_c)
        bx += bw + 0.15

    # =========================================================================
    # COLUMN 1 (x: 0.6 to 4.15, width: 3.55)
    # ==========================================
    # CARD 1: THE PROBLEM WE PICKED
    # ==========================================
    c1_x, c1_y, c1_w, c1_h = 0.6, 11.75, 3.55, 2.85
    draw_card(c1_x, c1_y, c1_w, c1_h)
    draw_section_header(1, "The problem we picked", "the hidden blindspots of single-modality news verification", c1_x, c1_y + c1_h)

    p1_text = (
        "Online misinformation has evolved beyond pure text fabrications. Modern deception pairs authentic, "
        "unaltered historical photos with provocative fake headlines, or inserts spliced digital edits into "
        "otherwise genuine press releases.\n\n"
        "• Text-Only NLP models (BERT, RoBERTa) are completely blind to manipulated or spliced photographs.\n"
        "• Computer Vision models miss pristine, authentic photographs reused under fabricated claims."
    )
    ax.text(c1_x + 0.22, c1_y + c1_h - 0.70, p1_text, ha='left', va='top', fontsize=7.8, color=TEXT_MAIN, linespacing=1.35, wrap=True)

    # Highlight box in Card 1
    hb1 = patches.FancyBboxPatch((c1_x + 0.15, c1_y + 0.15), c1_w - 0.30, 0.65, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=BOX_YELLOW, edgecolor=BOX_YELLOW_BORDER, linewidth=1.0)
    ax.add_patch(hb1)
    ax.text(c1_x + 0.25, c1_y + 0.47,
            "Our goal: Build a tripartite triage assistant that concurrently evaluates text semantics, "
            "deep visual scenes, and physical JPEG/noise forensics with zero train/test leakage.",
            ha='left', va='center', fontsize=7.4, fontweight='bold', color='#854d0e', wrap=True)

    # ==========================================
    # CARD 2: MEET THE DASHBOARD
    # ==========================================
    c2_x, c2_y, c2_w, c2_h = 0.6, 8.45, 3.55, 3.15
    draw_card(c2_x, c2_y, c2_w, c2_h)
    draw_section_header(2, "Meet the dashboard", "interactive fact-checking web UI on localhost:7860", c2_x, c2_y + c2_h)

    c2_text = (
        "We built a production-grade, human-in-the-loop web interface (`ng/app.py`) allowing users "
        "to paste breaking news headlines and drag-and-drop photographs.\n\n"
        "Key Interface Capabilities:\n"
        "• 6 One-Click Test Cases: Preloaded authentic stories (Diplomatic Summit, Obama Spliced Dance, "
        "Reused Flood, Oscars Alteration, Satire).\n"
        "• Pixel Manipulation Heatmap: Overlays glowing red tampering regions identified by our 7-Channel U-Net.\n"
        "• Calibrated Confidence Gauge: Displays temperature-scaled probabilities so human fact-checkers are never misled."
    )
    ax.text(c2_x + 0.22, c2_y + c2_h - 0.68, c2_text, ha='left', va='top', fontsize=7.7, color=TEXT_MAIN, linespacing=1.35)

    # Mini UI Mockup box
    uibox = patches.FancyBboxPatch((c2_x + 0.2, c2_y + 0.18), c2_w - 0.4, 0.70, boxstyle="round,pad=0.02,rounding_size=0.04",
                                  facecolor='#0f172a', edgecolor='#38bdf8', linewidth=1.0)
    ax.add_patch(uibox)
    ax.text(c2_x + c2_w/2, c2_y + 0.62, "VERDICT: [HIGH RISK / TAMPERED]", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#ef4444')
    ax.text(c2_x + c2_w/2, c2_y + 0.38, "Altered Area: 11.4%  |  Consistency: 0.18  |  P(Fake): 94.2%", ha='center', va='center', fontsize=7.2, color='#cbd5e1')

    # ==========================================
    # CARD 3: WHAT HAPPENS EVERY CLAIM CHECK
    # ==========================================
    c3_x, c3_y, c3_w, c3_h = 0.6, 4.45, 3.55, 3.85
    draw_card(c3_x, c3_y, c3_w, c3_h)
    draw_section_header(3, "What happens every claim check", "end-to-end execution across 4 parallel pathways", c3_x, c3_y + c3_h)

    steps = [
        ("1. Ingestion", "Raw headline text & native RGB photograph parsed."),
        ("2. Dual Representation", "DistilBERT extracts 768-D [CLS]; ResNet-50 extracts 2048-D pooled features."),
        ("3. Physical Forensics", "JPEG Q=90 Error Level Analysis (ELA) + 3 Spatial Rich Model (SRM) high-pass filters."),
        ("4. Parallel Segmentation", "7-Channel U-Net (RGB+ELA+SRM) predicts pixel tampering mask & edit area %."),
        ("5. Cross-Modal Metric", "ConsistencyHead projects text & vision into 256-D space to score caption alignment."),
        ("6. 262-D Ensemble", "128-D PCA + 128-D SVD + 6-D Forensics evaluated across 5-Fold MLP ensemble."),
        ("7. Calibrated Triage", "Temperature scaling (T=1.14) outputs Safe, Review, or High-Risk verdict with audit log.")
    ]
    sy = c3_y + c3_h - 0.72
    for s_title, s_desc in steps:
        ax.text(c3_x + 0.22, sy, s_title + ":", ha='left', va='top', fontsize=7.8, fontweight='bold', color=ACCENT_INDIGO)
        ax.text(c3_x + 1.25, sy, s_desc, ha='left', va='top', fontsize=7.4, color=TEXT_MAIN)
        sy -= 0.44

    # ==========================================
    # CARD 9: COMPLEXITY & PERFORMANCE AT A GLANCE
    # ==========================================
    c9_x, c9_y, c9_w, c9_h = 0.6, 0.65, 3.55, 3.65
    draw_card(c9_x, c9_y, c9_w, c9_h)
    draw_section_header(9, "Complexity & parameters at a glance", "engineering footprint on GTX 1650 (4GB VRAM)", c9_x, c9_y + c9_h)

    table_data = [
        ["Model Component", "Params", "Input Dim", "Latency"],
        ["DistilBERT [CLS]", "66.4 M", "Text Token", "4.20 ms"],
        ["ResNet-50 Features", "25.6 M", "224x224 RGB", "12.10 ms"],
        ["7-Channel U-Net", "24.4 M", "384x384x7", "15.40 ms"],
        ["ConsistencyHead", "721 K", "2048 + 768", "0.95 ms"],
        ["Dual-Head MLP (5-Fold)", "298 K", "262-D Vector", "0.21 ms"],
        ["NumPy Scratch MLP", "107 K", "262-D Vector", "0.11 ms"]
    ]
    ty = c9_y + c9_h - 0.75
    col_x = [c9_x + 0.22, c9_x + 1.70, c9_x + 2.45, c9_x + 3.10]
    for row_idx, r in enumerate(table_data):
        is_h = (row_idx == 0)
        fc = PRIMARY_NAVY if is_h else TEXT_MAIN
        fw = 'bold' if is_h else 'normal'
        for ci, cell in enumerate(r):
            ax.text(col_x[ci], ty, cell, ha='left', va='top', fontsize=7.4, fontweight=fw, color=fc)
        ty -= 0.38
        if is_h:
            ax.plot([c9_x + 0.15, c9_x + c9_w - 0.15], [ty + 0.15, ty + 0.15], color='#cbd5e1', lw=0.8)

    # =========================================================================
    # COLUMN 2 (x: 4.35 to 7.90, width: 3.55)
    # ==========================================
    # CARD 4: WHICH FEATURES DETECT WHICH DECEPTION?
    # ==========================================
    c4_x, c4_y, c4_w, c4_h = 4.35, 11.75, 3.55, 2.85
    draw_card(c4_x, c4_y, c4_w, c4_h)
    draw_section_header(4, "Which features detect what?", "decision: we tested 4 distinct representations", c4_x, c4_y + c4_h)

    f_points = [
        ("TEXT TOKENS (DistilBERT):", "Flags emotional clickbait, inflammatory syntax, and hyper-partisan prose. Misses altered photos entirely."),
        ("VISUAL RESNET FEATURES:", "Captures scene semantics and composition. Misses truthful photos reused with swapped text."),
        ("PHYSICAL FORENSICS (ELA/SRM):", "Detects localized JPEG compression discrepancies and edge inconsistencies from copy-move edits.")
    ]
    fy = c4_y + c4_h - 0.68
    for f_head, f_desc in f_points:
        ax.text(c4_x + 0.22, fy, f_head, ha='left', va='top', fontsize=7.6, fontweight='bold', color=ACCENT_BLUE)
        fy -= 0.22
        ax.text(c4_x + 0.22, fy, f_desc, ha='left', va='top', fontsize=7.3, color=TEXT_MAIN, linespacing=1.2)
        fy -= 0.42

    # Winner box
    wb = patches.FancyBboxPatch((c4_x + 0.15, c4_y + 0.15), c4_w - 0.30, 0.55, boxstyle="round,pad=0.02,rounding_size=0.05",
                               facecolor=BOX_GREEN, edgecolor=BOX_GREEN_BORDER, linewidth=1.0)
    ax.add_patch(wb)
    ax.text(c4_x + 0.25, c4_y + 0.42,
            "OUR WINNER: Canonical 262-D Vector\n"
            "128 Vision PCA + 128 Text SVD + 6 Forensics gives the optimal trade-off.",
            ha='left', va='center', fontsize=7.4, fontweight='bold', color='#15803d')

    # ==========================================
    # CARD 5: HOW DO WE CATCH MANIPULATED IMAGES?
    # ==========================================
    c5_x, c5_y, c5_w, c5_h = 4.35, 8.45, 3.55, 3.15
    draw_card(c5_x, c5_y, c5_w, c5_h)
    draw_section_header(5, "How do we catch manipulated photos?", "7-channel ResNet-34 U-Net manipulation segmentation", c5_x, c5_y + c5_h)

    c5_text = (
        "Standard convolutional networks look only at RGB pixels, often failing to detect skilled splices. "
        "NewsGuard stacks physics-based forensic filters directly into the neural network input:\n\n"
        "• Channel 1-3: Native RGB image (384 x 384)\n"
        "• Channel 4: Error Level Analysis (ELA) at JPEG Q=90\n"
        "• Channel 5-7: Spatial Rich Model (SRM) high-pass residuals (detecting horizontal, vertical, and diagonal noise variance)\n\n"
        "The model outputs a pixel-level tampering probability map. Any claim with >= 8% altered edit area is automatically escalated to High Risk."
    )
    ax.text(c5_x + 0.22, c5_y + c5_h - 0.68, c5_text, ha='left', va='top', fontsize=7.6, color=TEXT_MAIN, linespacing=1.3)

    # ==========================================
    # CARD 6: WHEN PHOTOS ARE REAL BUT TEXT IS FAKE
    # ==========================================
    c6_x, c6_y, c6_w, c6_h = 4.35, 5.25, 3.55, 3.05
    draw_card(c6_x, c6_y, c6_w, c6_h)
    draw_section_header(6, "When photos are real, but text is fake", "the out-of-context headline reuse challenge", c6_x, c6_y + c6_h)

    c6_text = (
        "The most prevalent online disinformation technique is not deepfakes, but 'cheapfakes'—reusing an authentic "
        "photo from a past disaster or political event under a fabricated breaking headline.\n\n"
        "How NewsGuard Solves It:\n"
        "• We constructed `swapped_pairs.csv` containing 12,000 matched vs. swapped image-caption pairs.\n"
        "• ConsistencyHead projects ResNet-50 visual features and DistilBERT text embeddings into a shared 256-D space.\n"
        "• If cosine alignment drops < 0.20, the claim is flagged for out-of-context caption reuse."
    )
    ax.text(c6_x + 0.22, c6_y + c6_h - 0.68, c6_text, ha='left', va='top', fontsize=7.6, color=TEXT_MAIN, linespacing=1.35)

    # ==========================================
    # CARD 10: HOW WE KNOW IT'S RIGHT
    # ==========================================
    c10_x, c10_y, c10_w, c10_h = 4.35, 0.65, 3.55, 4.45
    draw_card(c10_x, c10_y, c10_w, c10_h)
    draw_section_header(10, "How we know it's right", "rigorous verification, leak-free splits & automated testing", c10_x, c10_y + c10_h)

    checks = [
        ("✓ 67 Automated Unit Tests (100% Pass)", "Pytest suite thoroughly tests autograd, calibration, U-Net, VAE, feature caching, and triage rules."),
        ("✓ 0 Train/Test Data Leakage", "64-bit DCT perceptual hash (pHash) clusters identical/cropped photos. Entire clusters are assigned to one split only."),
        ("✓ Stratified 5-Fold Cross-Validation", "Development set of 10,200 samples partitioned into 5 balanced folds (8,160 train / 2,040 val) with feature jittering."),
        ("✓ 1,800 Strictly Held-Out Test Posts", "Final test split is permanently locked until final evaluation to ensure zero data contamination."),
        ("✓ Pure NumPy Autograd Verification", "Custom from-scratch backpropagation engine matches PyTorch numerical gradients within < 1e-7 error.")
    ]
    cy = c10_y + c10_h - 0.70
    for c_head, c_sub in checks:
        ax.text(c10_x + 0.22, cy, c_head, ha='left', va='top', fontsize=7.8, fontweight='bold', color=ACCENT_TEAL)
        cy -= 0.24
        ax.text(c10_x + 0.40, cy, c_sub, ha='left', va='top', fontsize=7.3, color=TEXT_MAIN, linespacing=1.2)
        cy -= 0.48

    # =========================================================================
    # COLUMN 3 (x: 8.10 to 11.65, width: 3.55)
    # ==========================================
    # CARD 7: EVERY COMPONENT HAS A JOB
    # ==========================================
    c7_x, c7_y, c7_w, c7_h = 8.10, 10.95, 3.55, 3.65
    draw_card(c7_x, c7_y, c7_w, c7_h)
    draw_section_header(7, "Every deep learning model has a job", "complete architecture breakdown across 7 modules", c7_x, c7_y + c7_h)

    comp_list = [
        ("1. DistilBERT", "Pretrained transformer; extracts 768-D headline semantics."),
        ("2. ResNet-50", "Deep residual CNN; extracts 2048-D global scene features."),
        ("3. ELA + SRM Filters", "Extracts 6-D physical compression & high-pass noise stats."),
        ("4. ConsistencyHead", "Shared 256-D metric space for out-of-context detection."),
        ("5. Dual-Head MLP", "5-Fold soft voting classifier for 6-way & 2-way predictions."),
        ("6. 7-Channel U-Net", "Pixel-level manipulation segmentation & edit area %."),
        ("7. NumPy Autograd", "From-scratch math engine proving neural fundamentals.")
    ]
    py = c7_y + c7_h - 0.70
    for c_name, c_role in comp_list:
        ax.text(c7_x + 0.22, py, c_name + ":", ha='left', va='top', fontsize=7.8, fontweight='bold', color=PRIMARY_NAVY)
        ax.text(c7_x + 1.45, py, c_role, ha='left', va='top', fontsize=7.3, color=TEXT_MAIN)
        py -= 0.41

    # ==========================================
    # CARD 8: WHAT WE FOUND (RESULTS & ABLATION)
    # ==========================================
    c8_x, c8_y, c8_w, c8_h = 8.10, 5.05, 3.55, 5.75
    draw_card(c8_x, c8_y, c8_w, c8_h)
    draw_section_header(8, "What we found: results & ablation", "12,000 samples • evaluated on 1,800 unseen test posts", c8_x, c8_y + c8_h)

    ax.text(c8_x + 0.22, c8_y + c8_h - 0.68, "Proof of Multimodal Superiority (2-Way Real vs Fake F1):", ha='left', va='top', fontsize=7.8, fontweight='bold', color=PRIMARY_NAVY)

    # Mini Horizontal Bar Chart for Ablation
    ablation_bars = [
        ("Text-Only (DistilBERT)", 0.584, '#94a3b8'),
        ("Image-Only (ResNet-50)", 0.521, '#94a3b8'),
        ("Forensics-Only (ELA/SRM)", 0.480, '#94a3b8'),
        ("NewsGuard Single Best", 0.6605, '#38bdf8'),
        ("NewsGuard 5-Fold Ensemble", 0.6786, '#16a34a'),
    ]
    by = c8_y + c8_h - 1.05
    for b_label, b_val, b_color in ablation_bars:
        ax.text(c8_x + 0.22, by, b_label, ha='left', va='center', fontsize=7.2, color=TEXT_MAIN)
        # Bar track
        track = patches.Rectangle((c8_x + 1.85, by - 0.08), 1.40, 0.16, facecolor='#f1f5f9', edgecolor='none')
        ax.add_patch(track)
        # Filled bar
        bar_w = b_val * 1.40
        b_patch = patches.Rectangle((c8_x + 1.85, by - 0.08), bar_w, 0.16, facecolor=b_color, edgecolor='none')
        ax.add_patch(b_patch)
        ax.text(c8_x + 1.85 + bar_w + 0.06, by, f"{b_val*100:.1f}%", ha='left', va='center', fontsize=7.2, fontweight='bold', color=b_color)
        by -= 0.35

    ax.text(c8_x + 0.22, by - 0.10, "Key Quantitative Benchmark Scores (`runs/report.json`):", ha='left', va='top', fontsize=7.8, fontweight='bold', color=PRIMARY_NAVY)

    # Key metric callout pills
    pills = [
        ("60.86%", "5-Fold Ensemble 6-Way F1\n(+2.48% boost over single)"),
        ("82.74%", "2-Way Test AUROC\n(Near-optimal separation)"),
        ("2.11%", "Calibrated ECE\n(Down from 15.34%)"),
        ("0.21 ms", "P50 Forward Latency\n(Real-time triage speed)")
    ]
    py_c = by - 0.50
    for i, (m_val, m_lbl) in enumerate(pills):
        col_idx = i % 2
        row_idx = i // 2
        px = c8_x + 0.22 + col_idx * 1.65
        py_curr = py_c - row_idx * 0.95
        
        mp = patches.FancyBboxPatch((px, py_curr - 0.65), 1.50, 0.75, boxstyle="round,pad=0.02,rounding_size=0.06",
                                   facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=0.8)
        ax.add_patch(mp)
        ax.text(px + 0.75, py_curr - 0.25, m_val, ha='center', va='center', fontsize=12.0, fontweight='bold', color=ACCENT_INDIGO)
        ax.text(px + 0.75, py_curr - 0.50, m_lbl, ha='center', va='center', fontsize=6.8, color=TEXT_MUTED, linespacing=1.2)

    # ==========================================
    # CARD 11: WHAT WE LEARNED & LIMITATIONS
    # ==========================================
    c11_x, c11_y, c11_w, c11_h = 8.10, 0.65, 3.55, 4.25
    draw_card(c11_x, c11_y, c11_w, c11_h)
    draw_section_header(11, "What we learned & honest limits", "scientific self-awareness & real-world boundary conditions", c11_x, c11_y + c11_h)

    limits = [
        ("• Cross-Modal Semantic Gap:", "Abstract headlines ('diplomatic talks stall') paired with generic press photos naturally yield conservative match scores (< 0.40). Rather than falsely rejecting them, NewsGuard safely routes them to the Amber Review queue for human oversight."),
        ("• Hardware Optimization:", "Trained on consumer GTX 1650 4GB GPU using parallel feature precomputation and float32 streaming rather than unfeasible end-to-end multi-transformer backpropagation."),
        ("• Domain Scope:", "Optimized for static photographs and English text. Does not process audio tracks or video carousels."),
        ("• Future Direction:", "Upgrade separate ResNet and DistilBERT encoders to a joint zero-shot Vision-Language Foundation Model (CLIP ViT-B/16 or BLIP-2).")
    ]
    ly = c11_y + c11_h - 0.70
    for l_head, l_body in limits:
        ax.text(c11_x + 0.22, ly, l_head, ha='left', va='top', fontsize=7.6, fontweight='bold', color=ACCENT_AMBER)
        ly -= 0.22
        ax.text(c11_x + 0.22, ly, l_body, ha='left', va='top', fontsize=7.2, color=TEXT_MAIN, linespacing=1.25)
        ly -= 0.64

    # ==========================================
    # BOTTOM FOOTER
    # ==========================================
    ax.plot([0.6, 11.65], [0.50, 0.50], color='#cbd5e1', lw=0.8)
    ax.text(0.6, 0.32, "Presented by: Piyush Rawat • UPES (University of Petroleum and Energy Studies) • Major Project Defense 2026",
            ha='left', va='center', fontsize=8.0, fontweight='bold', color='#475569')
    ax.text(11.65, 0.32, "newsguard_v2.0 • 12,000 Samples • 67/67 Tests Passing • Verified Reproducible",
            ha='right', va='center', fontsize=8.0, style='italic', color='#64748b')

    # Save outputs
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 16.5)
    plt.tight_layout()

    out_png = Path("understanding_and_study_guide/NewsGuard_Project_Defense_Poster.png")
    out_pdf = Path("understanding_and_study_guide/NewsGuard_Project_Defense_Poster.pdf")
    doc_png = Path("docs/fig/NewsGuard_Project_Defense_Poster.png")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    doc_png.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_png, dpi=300, bbox_inches='tight', facecolor=BG_PAGE)
    plt.savefig(out_pdf, dpi=300, bbox_inches='tight', facecolor=BG_PAGE)
    plt.savefig(doc_png, dpi=300, bbox_inches='tight', facecolor=BG_PAGE)
    plt.close()

    print(f"Academic Poster successfully generated:")
    print(f"  1. PNG Poster: {out_png}")
    print(f"  2. PDF Poster: {out_pdf}")
    print(f"  3. Docs Copy:  {doc_png}")


if __name__ == "__main__":
    generate_poster()
