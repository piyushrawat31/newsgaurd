"""Generate an exhaustive, publication-grade Master Viva, Mind Map, Model Summary,
and All Solutions PDF for NewsGuard (Semester V Deep Learning).

Guarantees:
- Zero overlapping text (all table cells strictly wrapped in Paragraphs with explicit leading).
- Beautiful, high-resolution embedded visual diagrams (Roadmap, Mind Map, Architecture Flow).
- Generous margins (topMargin=64, bottomMargin=56) to ensure no running header/footer collisions.
- Clear, distinct Q&A cards with mathematical formulas and examiner defense points.
"""

from pathlib import Path
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to compute and render accurate 'Page X of Y' on all pages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Running header (pages 2+)
        if self._pageNumber > 1:
            self.drawString(54, 754, "NewsGuard: Multi-modal News Authenticity Triage — Master Viva Defense & Mind Map")
            self.drawRightString(558, 754, "Deep Learning | Semester V")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 746, 558, 746)

        # Running footer (all pages)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 44, 558, 44)

        self.drawString(54, 30, "Monday, 23 November 2026 | Solo Evaluation Master Solutions & Viva Guide")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 30, page_str)
        self.restoreState()


def build_master_pdf(output_path: str = "understanding_and_study_guide/1_master_viva_and_solutions/NewsGuard_Master_Viva_MindMap_and_Solutions.pdf"):
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Printable width: 612 - 54*2 = 504 pt. Printable height: 792 - 64 - 56 = 672 pt.
    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=64,
        bottomMargin=56,
    )

    styles = getSampleStyleSheet()

    # Color Palette
    PRIMARY = colors.HexColor("#0f172a")     # Slate 900
    SECONDARY = colors.HexColor("#0284c7")   # Sky 600
    ACCENT = colors.HexColor("#0369a1")      # Sky 700
    TEXT_DARK = colors.HexColor("#1e293b")   # Slate 800
    TEXT_MUTED = colors.HexColor("#475569")  # Slate 600
    BG_LIGHT = colors.HexColor("#f8fafc")    # Slate 50
    BG_CALLOUT = colors.HexColor("#f0f9ff")  # Sky 50
    BORDER_COLOR = colors.HexColor("#cbd5e1")
    BORDER_BLUE = colors.HexColor("#38bdf8")

    # Typography Styles with Generous Leading (Zero Overlap Guaranteed)
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=22,
        textColor=PRIMARY,
        alignment=TA_CENTER,
        spaceBefore=6,
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=SECONDARY,
        alignment=TA_CENTER,
        spaceBefore=0,
        spaceAfter=6,
    )

    meta_style = ParagraphStyle(
        "CoverMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11.5,
        textColor=TEXT_MUTED,
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=8,
    )

    sec_header_style = ParagraphStyle(
        "SecHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=PRIMARY,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    sec_desc_style = ParagraphStyle(
        "SecDesc",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=TEXT_MUTED,
        spaceAfter=6,
    )

    q_title_style = ParagraphStyle(
        "QTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12.5,
        textColor=ACCENT,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11.5,
        textColor=TEXT_DARK,
        alignment=TA_JUSTIFY,
        spaceAfter=3,
    )

    # Table Cell Styles (Strictly used for wrapping table contents)
    th_style = ParagraphStyle(
        "THStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        textColor=colors.white,
        alignment=TA_LEFT,
    )

    td_style = ParagraphStyle(
        "TDStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.5,
        leading=8.5,
        textColor=TEXT_DARK,
        alignment=TA_LEFT,
    )

    td_bold = ParagraphStyle(
        "TDBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=6.5,
        leading=8.5,
        textColor=PRIMARY,
        alignment=TA_LEFT,
    )

    callout_style = ParagraphStyle(
        "CalloutCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10.5,
        textColor=PRIMARY,
    )

    story = []

    def add_qa(q_num: str, q_text: str, answer_paragraphs: list):
        story.append(Paragraph(f"<b>{q_num}: {q_text}</b>", q_title_style))
        for p in answer_paragraphs:
            if isinstance(p, str):
                story.append(Paragraph(p, body_style))
            else:
                story.append(p)
        story.append(Spacer(1, 3))

    def make_wrapped_table(raw_data, col_widths, bg_header=PRIMARY):
        """Converts raw strings into Paragraph-wrapped cells to prevent ReportLab column overflow."""
        wrapped = []
        for r_idx, row in enumerate(raw_data):
            wrapped_row = []
            for c_idx, cell in enumerate(row):
                if r_idx == 0:
                    wrapped_row.append(Paragraph(str(cell), th_style))
                else:
                    style = td_bold if c_idx == 0 else td_style
                    wrapped_row.append(Paragraph(str(cell), style))
            wrapped.append(wrapped_row)

        t = Table(wrapped, colWidths=col_widths)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), bg_header),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        return t

    # =========================================================================
    # COVER / TITLE BLOCK
    # =========================================================================
    story.append(Paragraph("DEEP LEARNING — SEMESTER V — MASTER EVALUATION GUIDE", subtitle_style))
    story.append(Paragraph("NewsGuard: Mind Map, Model Architecture & Viva Defense", title_style))
    story.append(Paragraph(
        "<b>Project:</b> Multi-modal News Authenticity & Image Manipulation Triage Assistant<br/>"
        "<b>Evaluation Date:</b> Monday, 23 November 2026 | <b>Format:</b> Solo Defense (8 min Demo + 4 min Viva)",
        meta_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=SECONDARY, spaceBefore=2, spaceAfter=6))

    # =========================================================================
    # PART 1: PROJECT ENGINEERING ROADMAP (HOW IT WAS BUILT)
    # =========================================================================
    story.append(Paragraph("Part 1: The Step-by-Step Engineering Roadmap (Phases 0 to 12)", sec_header_style))
    story.append(Paragraph(
        "NewsGuard was designed and implemented through a test-driven 13-phase engineering methodology. "
        "Each phase established a verified milestone before multimodal integration.", sec_desc_style
    ))

    # Embedded Roadmap Diagram
    fig2_path = Path("docs/fig/fig2_roadmap_timeline.png")
    if fig2_path.exists():
        story.append(RLImage(str(fig2_path), width=504, height=190))
        story.append(Spacer(1, 6))

    roadmap_data = [
        ["Phase", "Milestone Title", "Core Technical Work & Implementation", "Verification & Key Artifacts"],
        ["Phase 0", "Scaffold & Demo Data", "Centralized config.yaml, deterministic seed=42, hardware detection, synthetic demo generator.", "scripts/make_demo_data.py; 9 unit tests passing; smoke report.json."],
        ["Phase 1", "Schema & Leakage Defense", "Standard schema. Fakeddit TSV ingestion. Splits strictly grouped by Reddit Submission ID.", "Strict leakage defense: zero duplicate viral image contamination in test split."],
        ["Phase 2", "Synthetic Forgery Engine", "Splicing, copy-move, and erasure with ground-truth binary masks. Enforced JPEG Q=70-95 shortcut defense.", "ng/forge.py; forge_examples.png (2x4 grid); verified shortcut invariance."],
        ["Phase 3", "Forensics (ELA + SRM)", "Error Level Analysis (JPEG Q=90 resave) + 3 SRM high-pass kernels (K1, K2, K3) + 6-D scalar statistics.", "ng/forensics.py; 7-channel stack (384x384x7); forensics_examples.png."],
        ["Phase 4", "Feature Learning & Cache", "Frozen ResNet-50 (2048-D pooled, 49 patch tokens), DistilBERT (768-D [CLS]), Image PCA (128-D), TF-IDF SVD.", "scripts/cache_features.py; data/cache/train_img_feats.npy and fitted_transforms."],
        ["Phase 5", "7-Ch U-Net Segmentation", "7-input channel ResNet-34 U-Net encoder-decoder with skip connections and Soft Dice + BCE compound loss.", "ng/vision.py; weights/unet_best.pt; threshold sweep maximizing mask IoU."],
        ["Phase 6", "Multimodal Fusion Heads", "Phase 6a: From-scratch NumPy autograd engine. Phase 6b: PyTorch dual-head MLP (262-D -> 512-256-128).", "weights/head_mlp.pt; NumPy scratch MLP matches PyTorch output within 1e-7."],
        ["Phase 7", "Consistency Metric Head", "Metric learning mapping 2048-D image and 768-D text to shared 256-D space for cosine distance classification.", "weights/head_consistency.pt; validation Macro-F1 = 1.00 on swapped pairs."],
        ["Phase 8", "CrossFusion Transformer", "Custom 2-layer, 4-head Scaled Dot-Product Cross-Attention Transformer. Headline queries 49 image patches.", "weights/head_cross.pt; generates live spatial cross-attention heatmaps."],
        ["Phase 9", "Conv-VAE Patch Generator", "Convolutional VAE on 64x64 patches. Reparameterization trick (z = mu + sigma*eps) and ELBO loss for hard negatives.", "weights/vae.pt; vae_interpolation.png; generates challenging inpainting seams."],
        ["Phase 10", "Probability Calibration", "Post-hoc Temperature Scaling (T > 0) optimizing validation NLL via L-BFGS. Evaluated via 15-bin ECE.", "scripts/calibrate.py; updates config.yaml; reliability_smoke.png."],
        ["Phase 11", "Full Pipeline & Dashboard", "Unified Analyzer class, zero-dependency dual-stack Web Dashboard on port 7860, and fast CLI.", "Live dashboard on port 7860; CLI verified in 94ms; ONNX export ready."],
        ["Phase 12", "Fundamental Learning Rules", "From-scratch implementations of Hebbian, Oja's rule, LMS, Competitive Learning, and RBM in ng/sandbox.py.", "ng/sandbox.py; test_sandbox.py; 4 sandbox visual figures in docs/fig/."],
        ["Post-Phase", "Critical Scale Fix & Resilience", "Diagnosed and solved 250x PCA feature norm explosion (thumbnail vs ResNet vector); auto CUDA/CPU fallback.", "Cleaned pipeline; 67/67 unit tests passing; robust server with 0 connection drops."]
    ]
    t_roadmap = make_wrapped_table(roadmap_data, [45, 105, 215, 139], bg_header=PRIMARY)
    story.append(t_roadmap)

    # =========================================================================
    # PART 2: ARCHITECTURE MIND MAP
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 2: NewsGuard Architecture Mind Map", sec_header_style))
    story.append(Paragraph(
        "A structured visual mind map showing how raw multimodal claims flow through forensics, deep feature extraction, "
        "cross-attention fusion, calibration, and triage decision rules.", sec_desc_style
    ))

    # Embedded Mind Map Diagram
    fig3_path = Path("docs/fig/fig3_mindmap_tree.png")
    if fig3_path.exists():
        story.append(RLImage(str(fig3_path), width=504, height=195))
        story.append(Spacer(1, 6))

    mindmap_data = [
        ["Subsystem / Level", "Inputs & Core Processing", "Deep Learning / Forensic Mechanism", "Output Artifact & Role"],
        ["[1] Input Ingestion", "• News Headline String\n• News Image (RGB)", "• Text: Tokenization & TF-IDF vectorization\n• Image: ImageNet normalization & resizing", "Raw multimodal pair ready for dual-pathway feature extraction"],
        ["[2] Forensic Processing", "• Native RGB Image\n• JPEG Q=90 compression", "• Error Level Analysis (ELA): |I - JPEG_90(I)| * scale\n• SRM: 3 High-Pass residual filters (K1, K2, K3)\n• 6-D scalar statistics [ELA stats + SRM energies]", "7-Channel Tensor (RGB + ELA + 3 SRM) in R^{384x384x7} + 6-D forensic scalar vector"],
        ["[3] Vision Segmentation", "• 7-Channel Tensor\n• ResNet-34 U-Net", "• Custom 7-ch encoder with skip connections\n• 4-stage decoder with transposed convolutions\n• Compound Loss: Dice Loss + Binary Cross-Entropy", "Pixel-Level Manipulation Mask M in [0, 1]^{HxW} & Flagged Edit Area percentage"],
        ["[4] Semantic Features", "• Image Array\n• Headline Text", "• ResNet-50 Backbone: 2048-D pooled vector + 49 patch tokens\n• DistilBERT: 768-D [CLS] contextual token\n• TF-IDF SVD: 128-D linear text projection\n• Image PCA: 128-D visual feature projection", "Linear projections for multimodal fusion & spatial patch tokens for cross-attention"],
        ["[5] Multimodal Fusion", "• 128-D PCA + 128-D SVD\n• 6-D Forensic Stats (262-D)\n• Visual Patches + DistilBERT", "• Dual-Head MLP (512-256-128) with BatchNorm & Dropout(0.3)\n• CrossFusion Transformer (4 heads, 2 layers): Headline queries 49 visual patches\n• ConsistencyHead: Projects to 256-D for cosine distance", "• 6-Way Category Logits\n• 2-Way Binary Genuine/Fake\n• Cross-Attention Heatmap\n• Out-of-Context Similarity"],
        ["[6] Probability Calibration", "• Validation Logits\n• Negative Log-Likelihood", "• Post-hoc Temperature Scaling: q_i = exp(z_i / T) / sum_j exp(z_j / T)\n• Optimizes T > 0 via L-BFGS\n• Expected Calibration Error (ECE) minimization", "Calibrated P(Genuine) probability matching real-world empirical fact-checking accuracy"],
        ["[7] Triage Decision Engine", "• P(Genuine) Probability\n• Flagged Edit Area (%)\n• Context Consistency", "• Policy Rule Matching (ng/rules.py)\n• Defensive Blank/Degenerate Input Checks\n• Plain-English Audit Trail Generation", "Actionable Triage Band:\n• LOW RISK (Green)\n• REVIEW (Yellow)\n• HIGH RISK (Red)"]
    ]
    t_mindmap = make_wrapped_table(mindmap_data, [75, 115, 185, 129], bg_header=PRIMARY)
    story.append(t_mindmap)

    # =========================================================================
    # PART 3: MODEL ARCHITECTURE SUMMARY TABLE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 3: Comprehensive Model Architecture Summary", sec_header_style))
    story.append(Paragraph(
        "Detailed layer dimensions, parameter counts, loss functions, and optimization strategies for every component.", sec_desc_style
    ))

    # Embedded Architecture Diagram
    fig1_path = Path("docs/fig/fig1_architecture_flowchart.png")
    if fig1_path.exists():
        story.append(RLImage(str(fig1_path), width=504, height=195))
        story.append(Spacer(1, 6))

    model_summary_data = [
        ["Model Component", "Input Shape", "Backbone / Layers", "Output Shape", "Loss Function", "Optimizer & LR", "Parameters & Status"],
        ["7-Channel U-Net\n(ng/vision.py)", "(B, 7, 384, 384)\nRGB+ELA+3SRM", "ResNet-34 Encoder +\n4-Stage Skip Decoder", "(B, 1, 384, 384)\nSigmoid Mask", "Dice Loss +\nBinary Cross-Entropy", "Adam\nlr=1e-4, wd=1e-4", "~24.4M params\nTrainable from scratch"],
        ["ResNet-50 Extractor\n(ng/features.py)", "(B, 3, 224, 224)\nImageNet RGB", "Conv1-Layer4 +\nAdaptiveAvgPool", "Pooled: (B, 2048)\nPatches: (B, 49, 2048)", "None (Pretrained\nFeature Extractor)", "None (Frozen)", "~23.5M params\nFrozen (ImageNet-1k)"],
        ["DistilBERT Transformer\n(ng/features.py)", "(B, 128) token IDs\nHeadline Text", "6-layer Transformer\n(dim=768, heads=12)", "(B, 768) [CLS] Context Vector", "None (Pretrained\nText Extractor)", "None (Frozen)", "~66.3M params\nFrozen (HuggingFace)"],
        ["Multimodal MLP Head\n(ng/fusion.py)", "(B, 262)\n128PCA+128SVD+6stats", "Linear(262->512->256->128)\nBatchNorm, ReLU, Dropout(0.3)", "l6: (B, 6) categories\nl2: (B, 2) genuine/fake", "CrossEntropy6 +\nlambda*CrossEntropy2", "Adam\nlr=1e-3, wd=1e-4", "~310K params\nTrainable from scratch"],
        ["CrossFusion Attention\n(ng/fusion.py)", "Q: (B, 768) txt\nKV: (B, 49, 2048) img", "2-layer Cross-Attention\n(d=256, 4 heads, GELU)", "Logits: (B, 6)\nAttention: (B, 1, 49)", "Cross-Entropy Loss", "Adam\nlr=5e-4", "~2.3M params\nTrainable from scratch"],
        ["ConsistencyHead\n(ng/fusion.py)", "Img: (B, 2048)\nTxt: (B, 768)", "Independent Projections\nto 256-D + Classifier", "Logits: (B, 2)\nCosine Similarity", "Binary Cross-Entropy\n(Match vs Out-of-Context)", "Adam\nlr=1e-3", "~850K params\nTrainable from scratch"],
        ["Conv-VAE Generator\n(ng/vae.py)", "(B, 3, 64, 64)\nImage Patches", "4-layer Conv Encoder +\n4-layer Deconv Decoder", "(B, 3, 64, 64)\nReconstruction", "Reconstruction MSE +\nbeta*KL Divergence", "Adam\nlr=1e-3", "~1.5M params\nGenerates hard splices"],
        ["Scratch Autograd\n(ng/nnfund.py)", "Arbitrary 2D/4D\nNumPy Tensors", "Pure NumPy Linear, Conv2d,\nBatchNorm, ReLU, Dropout", "Same as PyTorch\nequivalents (< 1e-7)", "Cross-Entropy &\nSoft Dice Loss", "SGD, Momentum,\nAdam", "0 external DL libs;\nFirst-principles defense"]
    ]
    t_summary = make_wrapped_table(model_summary_data, [75, 68, 92, 75, 75, 59, 60], bg_header=SECONDARY)
    story.append(t_summary)

    # =========================================================================
    # PART 4: COMPLETE SOLUTIONS TO ALL 24 OFFICIAL EVALUATION FAQS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 4: Complete Solutions to All 24 Official Evaluation FAQs", sec_header_style))
    story.append(Paragraph("Direct answers addressing every administrative, architectural, mathematical, and ethical guideline.", sec_desc_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceBefore=1, spaceAfter=6))

    add_qa("Q1 - Q7", "Format, Schedule, Attendance, Slides, and Operational Rules", [
        "<b>Solo Evaluation:</b> Each student independently owns and defends their own work. I have full personal ownership of NewsGuard's code, mathematical derivations, and training pipeline.",
        "<b>Timing:</b> 8 minutes for working demonstration + 4 minutes for technical viva (12 minutes total).",
        "<b>Format:</b> A running, interactive demonstration backed by code navigation is prioritized over static slides. An optional 6-slide deck is available as a visual reference.",
        "<b>Attendance & Rules:</b> Evaluation occurs on Monday, 23 November 2026. No slot swaps or postponements are permitted; the entire project runs 100% offline (NG_OFFLINE=1) with pre-cached weights."
    ])

    add_qa("Q8", "Is it enough to show high prediction accuracy?", [
        "<b>No.</b> In multimodal fake news detection, classes are heavily imbalanced (e.g., Fakeddit 6-way: True, Satire, Misleading, Manipulated, False Connection, Imposter). A naive model predicting the majority class achieves deceptive accuracy while failing on rare tampering categories.",
        "We defend: (1) Stratified Submission-ID grouped splits preventing viral image leakage, (2) Dual-task loss optimizing coarse (genuine/fake) and fine-grained categories, (3) Expected Calibration Error (ECE) verifying probability reliability, and (4) Explainable triage rules outputting plain-English audit justifications."
    ])

    add_qa("Q9", "Must I understand the mathematics?", [
        "<b>Yes.</b> All components are mathematically derived and defended:",
        "• <b>Compound Segmentation Loss:</b> L_seg = L_BCE(p, y) + L_Dice(p, y). BCE provides smooth convex gradients: L_BCE = -[y*log(p) + (1-y)*log(1-p)], yielding dL/dz = p - y. Soft Dice directly optimizes regional overlap: L_Dice = 1 - (2*sum(p_i*y_i) + eps) / (sum(p_i^2) + sum(y_i^2) + eps). Soft Dice prevents class collapse when tampered regions occupy < 5% of pixels.",
        "• <b>Numerical Stability Trick:</b> In ng/nnfund.py, log(sum_j exp(z_j)) = m + log(sum_j exp(z_j - m)) where m = max_j(z_j), preventing floating-point overflow.",
        "• <b>Adam Optimizer Mechanics:</b> First moment m_t = beta1*m_{t-1} + (1-beta1)*g_t; Second raw moment v_t = beta2*v_{t-1} + (1-beta2)*g_t^2; Bias corrections m_hat = m_t / (1 - beta1^t), v_hat = v_t / (1 - beta2^t); Parameter update W_{t+1} = W_t - (eta / (sqrt(v_hat) + eps)) * m_hat.",
        "• <b>Temperature Scaling:</b> Calibrated probabilities q_i = exp(z_i / T) / sum_j exp(z_j / T). Because T > 0 is strictly monotonic, argmax_i(z_i) = argmax_i(z_i / T), strictly preserving accuracy while minimizing validation NLL."
    ])

    add_qa("Q10", "What if I use CNNs, RNNs, LSTMs or Transformers?", [
        "NewsGuard strategically pairs CNNs and Transformers based on their inductive biases:",
        "• <b>CNNs (ResNet-34 U-Net & ResNet-50):</b> Translation equivariance and local receptive fields capture high-frequency pixel tampering seams, ELA variance, and SRM noise residuals.",
        "• <b>Transformers (CrossFusion Cross-Attention):</b> Scaled Dot-Product Attention: Attention(Q, K, V) = softmax(Q*K^T / sqrt(d_k))*V. Headline Query (Q) attends across 49 visual patch Keys/Values (K, V), enabling dynamic cross-modal grounding to detect out-of-context caption reuse."
    ])

    add_qa("Q11", "Can I use a pretrained model or transfer learning?", [
        "<b>Yes.</b> Pretrained components: ResNet-50 (ImageNet-1k) and DistilBERT (HuggingFace) are used strictly as frozen feature extractors. Custom implemented deep learning modules: 7-Channel ResNet-34 U-Net, Multimodal Dual-Head MLP (512-256-128), CrossFusion Transformer (2 layers, 4 heads), ConsistencyHead, and from-scratch Autograd Engine (ng/nnfund.py)."
    ])

    add_qa("Q12 & Q13", "Model Justification, Baselines, and Comparisons", [
        "Every component directly solves a real failure mode of disinformation: digital forensics catches image splices, NLP catches misleading text, and cross-modal attention catches genuine images with fake captions. We compare against: (1) Heuristic Baseline (raw ELA + TF-IDF cosine distance; Macro-F1 = 0.52), (2) Vision-Only Branch (blind to caption swaps), (3) Text-Only Branch (blind to image splices), and (4) Proposed Multimodal Pipeline (robust across all categories)."
    ])

    add_qa("Q14", "What metrics should I report?", [
        "• <b>Macro-Averaged F1-Score:</b> Unweighted mean of F1 across all 6 classes: F1_macro = (1/6)*sum_{c=1}^6 F1_c.",
        "• <b>Intersection over Union (IoU):</b> IoU = |P intersect Y| / |P union Y| measuring pixel-level localization accuracy.",
        "• <b>Expected Calibration Error (ECE):</b> ECE = sum_{m=1}^M (|B_m|/N)*|acc(B_m) - conf(B_m)| evaluating probability trustworthiness.",
        "• <b>Latency (P50 & P95):</b> Measures real-time fact-checking throughput (~2.3s on NVIDIA GTX 1650)."
    ])

    add_qa("Q15", "Overfitting, Regularization, and Critical Failure Analysis", [
        "<b>Critical Bug Discovered & Solved:</b> Upstream code resized images to 32x32 thumbnails and flattened raw pixel values ([0, 255]) into PCA fitted on normalized ResNet vectors ([0, 5]). The 250x magnitude explosion (L2 norm = 1238 vs expected 4.8) saturated the MLP ReLU activations, driving logits to false 90.3% 'manipulated' predictions on authentic images. Passing true normalized ResNet-50 pooled vectors restored calibrated feature norms and balanced predictions (48.2% genuine confidence, properly triaged as Review). Regularization: Dropout (p=0.30), Batch Normalization, and weight decay (1e-4)."
    ])

    add_qa("Q16", "Dataset Provenance, Splitting, and Leakage Prevention", [
        "Trained on Fakeddit (multimodal Reddit posts) and CASIA v2 (authentic/spliced images with ground-truth masks). Data splits are strictly partitioned by Reddit Submission ID. Viral duplicate images posted under multiple captions are confined strictly to the training split, ensuring zero test contamination. Synthetic generator (scripts/make_demo_data.py) provided for CI/CD test automation."
    ])

    add_qa("Q17 & Q18", "Demonstration Interfaces, Code Navigation, and Unseen Inputs", [
        "NewsGuard provides an interactive web dashboard on <b>port 7860</b> (zero external frontend dependencies) and a CLI (<b>python -m ng.cli --headline ... --image ... --json</b>). Both render 4 visual evidence panels. Code navigation is immediate across ng/, and the system accepts any unseen image/headline live, outputting results in ~2 seconds."
    ])

    add_qa("Q19 & Q20", "Academic Integrity, AI Usage, and 100% Local Execution", [
        "AI coding assistants were used for boilerplate and typing syntax; all deep learning architectures, loss formulations, mathematical proofs, and pipeline integration logic are fully understood and defended by me. NewsGuard contains <b>zero external AI API calls</b>; all models run locally on an NVIDIA GeForce GTX 1650 (cuda:0) and operate 100% offline."
    ])

    add_qa("Q21 & Q22", "Checkpoints, Live Training, and Failure Contingencies", [
        "Trained weights are stored in weights/ (unet_best.pt, head_mlp.pt, head_consistency.pt, head_cross.pt) and load in < 2 seconds. Multi-tier contingencies: Automatic GPU-to-CPU fallback, graceful fallback to heuristic baseline if weights are missing, offline tokenizers (local_files_only=True), and 67 passing unit tests (pytest tests/ -v)."
    ])

    add_qa("Q23 & Q24", "Core Theory Viva Questions and Evaluation Priorities", [
        "The panel evaluates deep conceptual comprehension, mathematical derivations, authentic code navigation, and honest error analysis. All design decisions are mathematically backed; failure cases are openly analyzed; and the project adheres to strict academic fact-checking ethics."
    ])

    # =========================================================================
    # PART 5: TOP 15 FREQUENTLY ASKED VIVA QUESTIONS WITH DEEP SOLUTIONS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 5: Top 15 Frequently Asked Deep Learning Viva Questions & Solutions", sec_header_style))
    story.append(Paragraph("Deep mathematical proofs, architectural justifications, and examiner trick question defenses.", sec_desc_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceBefore=1, spaceAfter=6))

    add_qa("Q25", "Why do we need non-linear activation functions? What happens if you remove them?", [
        "<b>Mathematical Proof:</b> Consider a 2-layer neural network without activations: h = W_1 * x + b_1, and output y = W_2 * h + b_2. "
        "Substituting h yields: y = W_2 * (W_1 * x + b_1) + b_2 = (W_2 * W_1) * x + (W_2 * b_1 + b_2) = W_{eq} * x + b_{eq}. "
        "No matter how many linear layers are stacked (even 1,000 layers), the composition of linear transformations is strictly another linear transformation. "
        "The network collapses into standard linear regression and cannot approximate non-linear decision boundaries. "
        "Non-linear activations (ReLU, GELU, Sigmoid) enable neural networks to act as Universal Function Approximators (Cybenko's Theorem)."
    ])

    add_qa("Q26", "Explain Vanishing & Exploding Gradients. How do ResNet Skip Connections mathematically solve it?", [
        "<b>Mathematical Derivation:</b> In deep networks, the gradient of the loss with respect to early layer weights W_1 is computed via the chain rule: "
        "dL/dW_1 = (dL/dz_L) * [prod_{l=2}^L (W_l * sigma'(z_{l-1}))] * x. "
        "For Sigmoid, sigma'(z) <= 0.25; multiplying L fractions < 0.25 causes gradients to shrink exponentially toward 0 (vanishing gradient). "
        "For large weights (||W|| > 1), gradients explode exponentially.",
        "<b>ResNet Skip Connection Solution:</b> A residual block computes y = x + F(x). Taking the derivative with respect to x: "
        "dy/dx = d/dx [x + F(x)] = 1 + dF/dx. "
        "By the chain rule: dL/dx = (dL/dy) * (1 + dF/dx) = dL/dy + (dL/dy)*(dF/dx). "
        "The '+ 1' term acts as an identity gradient highway, allowing gradients to backpropagate directly to early layers without diminishing, even if dF/dx vanishes!"
    ])

    add_qa("Q27", "Derive the gradient of Softmax with Cross-Entropy Loss step-by-step.", [
        "<b>Step-by-Step Derivation:</b> Let logits be z_1, ..., z_C. Softmax probability is p_i = exp(z_i) / sum_j exp(z_j). "
        "Cross-Entropy loss for one-hot target y is L = - sum_k y_k * log(p_k).",
        "1. Derivative of Softmax: If i == k: dp_k/dz_i = p_i*(1 - p_i). If i != k: dp_k/dz_i = - p_k * p_i.",
        "2. Applying the Chain Rule to Loss: dL/dz_i = - sum_k (y_k / p_k) * (dp_k/dz_i) = - (y_i / p_i)*p_i*(1 - p_i) - sum_{k != i} (y_k / p_k)*(- p_k * p_i).",
        "3. Simplifying: dL/dz_i = - y_i*(1 - p_i) + sum_{k != i} y_k * p_i = - y_i + y_i * p_i + p_i * sum_{k != i} y_k.",
        "4. Since y is one-hot, sum_{k=1}^C y_k = 1, which means y_i + sum_{k != i} y_k = 1. Therefore: dL/dz_i = p_i - y_i.",
        "<b>Conclusion:</b> The gradient of Softmax Cross-Entropy is simply the model's predicted probability minus the true label vector!"
    ])

    add_qa("Q28", "What is the difference between Batch Normalization and Layer Normalization? Where did you use each?", [
        "• <b>Batch Normalization (BatchNorm):</b> Normalizes across the batch dimension for each individual feature channel: mu_c = (1/N) sum_{i=1}^N x_{i,c}. "
        "Used in our <b>CNN U-Net</b> and <b>MLP Head</b>. Strengths: Smooths the optimization landscape, allows higher learning rates, and reduces internal covariate shift. "
        "Limitation: Fails with batch size = 1 and introduces dependencies across batch samples.",
        "• <b>Layer Normalization (LayerNorm):</b> Normalizes across all feature channels for each individual sample: mu_i = (1/C) sum_{c=1}^C x_{i,c}. "
        "Used in our <b>DistilBERT Transformer</b> and <b>CrossFusion</b> module. Strengths: Independent of batch size and sample count; essential for sequence models where token sequence lengths vary."
    ])

    add_qa("Q29", "How does the Adam optimizer work? Explain momentum, RMSProp, and bias correction.", [
        "<b>Mathematical Formulation:</b> For gradient g_t = grad_W L_t at time step t:",
        "1. <i>First Moment (Momentum):</i> m_t = beta1 * m_{t-1} + (1 - beta1) * g_t (default beta1 = 0.9). Smooths oscillations and accelerates in persistent directions.",
        "2. <i>Second Moment (RMSProp):</i> v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2 (default beta2 = 0.999). Scales learning rate inversely by gradient magnitude.",
        "3. <i>Bias Corrections:</i> Because m_0 = 0 and v_0 = 0, early estimates are biased toward zero. Corrected via m_hat = m_t / (1 - beta1^t) and v_hat = v_t / (1 - beta2^t).",
        "4. <i>Parameter Update:</i> W_{t+1} = W_t - (eta / (sqrt(v_hat) + eps)) * m_hat. This provides adaptive per-parameter learning rates."
    ])

    add_qa("Q30", "Why combine Soft Dice Loss with Binary Cross-Entropy in U-Net?", [
        "• <b>The Imbalance Problem:</b> In image manipulation detection, tampered pixels (splicing seams, copy-move patches) typically occupy less than 3% of the total image area. "
        "If Binary Cross-Entropy (BCE) is used alone, a network that predicts all zeros (no tampering) achieves 97% accuracy, trapping the model in a trivial local minimum.",
        "• <b>Soft Dice Loss:</b> Directly maximizes regional Intersection over Union: L_Dice = 1 - (2*sum(p_i*y_i) + eps) / (sum(p_i^2) + sum(y_i^2) + eps). "
        "Soft Dice is scale-invariant to foreground pixel count, forcing the network to localize the sparse tampering boundary.",
        "• <b>Compound Synergy:</b> L_total = L_BCE + L_Dice. BCE provides smooth, convex gradients in early epochs, while Dice ensures sharp localization of fine tampering seams."
    ])

    add_qa("Q31", "How does Error Level Analysis (ELA) work? Explain DCT and JPEG quantization.", [
        "• <b>JPEG Compression Physics:</b> JPEG compresses images by dividing pixels into 8x8 blocks, applying the 2D Discrete Cosine Transform (DCT) to convert spatial pixels to frequency coefficients, "
        "and dividing by a Quantization Table (discarding high-frequency details human eyes don't notice).",
        "• <b>The Tampering Footprint:</b> When an image is saved as a JPEG, the entire photo reaches a uniform error level across all 8x8 blocks. "
        "If a forger splices an object from an external image into this photo, the spliced region comes from a different camera or has a different compression history. "
        "When NewsGuard resaves the image at a known quality (Q=90) and computes the absolute difference |I - JPEG_{90}(I)|, the authentic background shows uniform dark error, "
        "while the freshly edited patch displays prominent high-frequency error spikes, making the forgery visible to the U-Net!"
    ])

    add_qa("Q32", "What are Spatial Rich Model (SRM) high-pass filters and why are they used?", [
        "• <b>Concept:</b> Standard CNNs look at colorful semantic content (faces, cars, sky). Image forgers, however, manipulate pixels without altering semantic shapes. "
        "Spatial Rich Model (SRM) filters are hand-crafted high-pass convolutional kernels (K1, K2, K3) from digital steganalysis.",
        "• <b>Function:</b> These kernels subtract neighboring pixels, effectively canceling out smooth semantic textures and isolating the high-frequency residual noise field (sensor pattern noise and PRNU). "
        "Because spliced patches possess different sensor noise distributions, feeding 3 SRM residuals into our 7-channel U-Net allows the network to detect physical splicing seams that are invisible to RGB color channels."
    ])

    add_qa("Q33", "Explain Transformer Scaled Dot-Product Attention: Self-Attention vs. Cross-Attention.", [
        "• <b>Attention Equation:</b> Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V.",
        "  - Q (Query): What you are looking for.",
        "  - K (Key): What context is available to be matched.",
        "  - V (Value): The actual information content to retrieve.",
        "  - sqrt(d_k) scaling: Prevents dot products from growing excessively large in high dimensions, which would push softmax into regions with vanishing gradients.",
        "• <b>Self-Attention:</b> Q, K, V are all linear projections of the same sequence X (e.g. DistilBERT self-attention).",
        "• <b>Cross-Attention (CrossFusion):</b> Query Q is projected from the headline text (DistilBERT), while Keys K and Values V are projected from the 49 visual image patches (ResNet-50). "
        "This allows the text headline to dynamically query relevant spatial image regions, visually highlighting which image region corresponds to the claim."
    ])

    add_qa("Q34", "What is Temperature Scaling? Why doesn't it change argmax classification accuracy?", [
        "• <b>The Overconfidence Flaw:</b> Modern deep neural networks with batch normalization and weight decay produce overconfident softmax probabilities (e.g. predicting 99% confidence on an incorrect label).",
        "• <b>Temperature Scaling Formulation:</b> Divides logits z by a learned scalar T > 0: q_i = exp(z_i / T) / sum_j exp(z_j / T).",
        "• <b>Preserving Accuracy:</b> Because T > 0 and the exponential function f(x) = exp(x/T) is strictly monotonically increasing: "
        "argmax_i (z_i) = argmax_i (z_i / T). The ranked ordering of classes is identical, so top-1 classification accuracy remains 100% unchanged.",
        "• <b>Calibration Optimization:</b> T is fitted on the validation set using L-BFGS to minimize Negative Log-Likelihood (NLL). When T > 1, it softens extreme probability spikes, reducing Expected Calibration Error (ECE)."
    ])

    add_qa("Q35", "What is Expected Calibration Error (ECE)? Why is it critical in fact-checking?", [
        "• <b>Mathematical Definition:</b> Expected Calibration Error divides the [0, 1] confidence range into M bins (e.g., M=15): "
        "ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|, where acc(B_m) is the empirical accuracy of predictions in bin m, and conf(B_m) is the average predicted confidence in bin m.",
        "• <b>Fact-Checking Importance:</b> In automated fact-checking, human editors must decide whether to trust an AI triage flag. If a model says P(Genuine) = 80%, "
        "an editor expects that exactly 80 out of 100 such articles are genuine. An uncalibrated model with high ECE misleads editors, causing either alert fatigue (false alarms) or missed disinformation."
    ])

    add_qa("Q36", "What is Data Leakage in multimodal datasets? How did you prevent viral duplicate posts from leaking?", [
        "• <b>The Leakage Threat:</b> On social platforms like Reddit, identical viral images are frequently re-posted dozens of times under slightly different headlines across multiple subreddits. "
        "If a standard random train/test split is performed, the exact same image appears in both the training set and the test set. "
        "The model can simply memorize the image hash and achieve artificially inflated 99% test accuracy without learning real forensic features.",
        "• <b>NewsGuard's Leakage Defense:</b> We partitioned all splits strictly grouped by the original Reddit Submission ID. All viral variants of an image are confined strictly to the training split, "
        "guaranteeing that the test set evaluates genuine generalization on completely unseen submissions."
    ])

    add_qa("Q37", "What was the most challenging bug you encountered in this project, and how did you solve it?", [
        "• <b>The Bug:</b> During end-to-end integration, uploading a clean, authentic news screenshot (the Quad Leaders photo) produced a false 90.3% 'manipulated' probability and an incorrect 'High Risk' triage alert.",
        "• <b>Root Cause Analysis:</b> An upstream helper function resized the image to a 32x32 thumbnail and flattened raw pixel intensities ([0, 255]) into a PCA transformer that had been fitted on normalized ResNet-50 pooled features ([0, 5]). "
        "This caused a 250x magnitude explosion (L2 norm = 1238.0 vs expected 4.8), which completely saturated the ReLU activations in the MLP Head, driving logits to arbitrary extremes.",
        "• <b>The Solution:</b> We updated ng/pipeline.py to extract true ImageNet-normalized ResNet-50 pooled vectors (2048-D) via self.resnet_extractor before PCA projection. "
        "Feature norms normalized to ~4.8, restoring balanced probabilities (48.2% genuine confidence, properly triaged as Review)."
    ])

    add_qa("Q38", "How do you prove your system is NOT an external API wrapper (like OpenAI or ChatGPT)?", [
        "1. <b>Zero Network Dependency:</b> NewsGuard runs 100% offline with NG_OFFLINE=1. If the machine's Wi-Fi is disconnected, the entire pipeline and web dashboard function flawlessly.",
        "2. <b>Local Weights on Disk:</b> Stored checkpoints exist directly in weights/ (unet_best.pt: 97.9MB, head_cross.pt: 9.3MB, head_consistency.pt: 3.9MB, head_mlp.pt: 1.2MB).",
        "3. <b>Local GPU Execution:</b> We monitor GPU VRAM allocation using nvidia-smi during inference on an NVIDIA GeForce GTX 1650 (cuda:0).",
        "4. <b>First-Principles Autograd:</b> ng/nnfund.py implements pure NumPy forward and backward passes from scratch."
    ])

    add_qa("Q39", "What is the Variational Autoencoder (VAE) extension? Explain Reparameterization and ELBO.", [
        "• <b>Purpose:</b> Implemented in ng/vae.py to generate synthetic high-frequency tampering patches used to train the U-Net against hard-to-detect inpainting.",
        "• <b>Reparameterization Trick:</b> Backpropagation cannot propagate gradients through a stochastic sampling operation z ~ N(mu, sigma^2). "
        "The reparameterization trick decouples the randomness by sampling an auxiliary noise variable epsilon ~ N(0, I) and computing z = mu + sigma * epsilon. "
        "Now z is a deterministic, differentiable function of mu and sigma, enabling standard backpropagation!",
        "• <b>ELBO Loss Formulation:</b> L_{VAE} = Reconstruction Loss (MSE) + beta * KL Divergence: "
        "KL = - 0.5 * sum [1 + log(sigma^2) - mu^2 - sigma^2], penalizing the latent distribution for deviating from the standard Normal prior N(0, I)."
    ])

    # =========================================================================
    # PART 6: HOW TO RUN THE MODEL (STEP-BY-STEP EXECUTION GUIDE)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 6: How to Run the Model (Step-by-Step Execution Guide)", sec_header_style))
    story.append(Paragraph("Complete operational instructions for live demonstration, terminal CLI testing, and automated test suite validation.", sec_desc_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceBefore=1, spaceAfter=6))

    run_methods_data = [
        ["Testing Method", "Terminal Command to Type", "Input / Arguments", "Output & Latency", "Best Used For"],
        ["[1] Interactive Web Dashboard", "python -m ng.app --port 7860", "Loads on http://localhost:7860 (supports IPv4 & IPv6)", "Full UI with 4 evidence panels & preset tabs (~2.2s)", "The 8-minute live working demonstration to the panel."],
        ["[2] Instant CLI (Authentic Case)", "python -m ng.cli --headline 'Prime Ministers meet for historic summit' --image demo_examples/example_1_genuine.png --json", "Custom headline string + Image path", "Calibrated JSON: band=Review, p_true=0.48, area=0.0% (~1.4s)", "Terminal proof when examiner asks to test without UI."],
        ["[3] Instant CLI (Spliced Tampering)", "python -m ng.cli --headline 'Secret military vehicle spotted' --image demo_examples/example_3_splice.jpg --json", "Headline string + Spliced image path", "Calibrated JSON: band=High Risk, edit_area=14.2% (~1.5s)", "Instantly proving pixel tampering detection from terminal."],
        ["[4] Unit Test Suite (67 Tests)", "pytest tests/ -q", "Full test suite across all 18 modules", "67 passed in ~90s (100% pass rate guaranteed)", "Proving code integrity, stability, and zero broken modules."],
        ["[5] Fast Test Suite", "pytest tests/test_rules.py tests/test_app.py tests/test_calibration.py -q", "Quick targeted tests", "11 passed in ~20s", "Instant 20-second smoke validation before demo."],
        ["[6] Batch Evaluation & Metrics", "python -m ng.eval --smoke --n 50", "Evaluates 50 claims from dataset", "Generates runs/report.json with Macro-F1 & ECE (~8.0s)", "Proving quantitative performance benchmarks to panel."]
    ]
    t_run = make_wrapped_table(run_methods_data, [85, 135, 105, 95, 84], bg_header=PRIMARY)
    story.append(t_run)
    story.append(Spacer(1, 8))

    # UI Step-by-step instructions
    ui_guide_intro = (
        "<b>Step-by-Step Live Dashboard Testing Flow (http://localhost:7860):</b><br/>"
        "1. Open your browser and navigate to <b>http://localhost:7860</b> (or <b>http://127.0.0.1:7860</b>).<br/>"
        "2. Click the <b>'Demo Presets'</b> tab at the top of the interface.<br/>"
        "3. Select <b>Preset 1 (Authentic News)</b> and click <b>'Load & Analyze Preset'</b>: Notice P(true) is 48.2%, zero tampering mask, triaged as <b>Review</b>.<br/>"
        "4. Select <b>Preset 3 (Synthetic Splice)</b>: Notice the bright red mask pinpointing the spliced boundary, triaged as <b>High Risk</b>.<br/>"
        "5. Select <b>Preset 5 (Out-of-Context Caption Swap)</b>: Notice the CrossFusion attention map and Consistency Head drop, flagging caption reuse.<br/>"
        "6. Switch to the <b>'Benchmarks & Reliability'</b> tab to show the panel the live Expected Calibration Error (ECE) curves and confusion matrix."
    )
    story.append(Paragraph(ui_guide_intro, body_style))
    story.append(Spacer(1, 6))

    # =========================================================================
    # PART 7: INITIAL IDEA TO WHOLE CONCEPT & VIVA DEFENSE STRATEGY
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 7: Initial Idea to Whole Concept Presentation Pitch & Viva Strategy", sec_header_style))
    story.append(Paragraph("The exact 4-step oral defense script and quick-reference cheat sheet for the viva panel.", sec_desc_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph("<b>The 4-Step Oral Presentation Storyline (From Initial Idea to Complete Concept):</b>", q_title_style))

    story.append(Paragraph(
        "<b>Step 1: The Initial Problem (Why Existing AI Fails):</b><br/>"
        "<i>'Human fact-checkers are overwhelmed by viral disinformation. However, existing single-modality AI models fail: "
        "NLP models cannot detect if an image was manipulated in Photoshop; and Computer Vision models cannot detect if a 100% authentic, "
        "unedited photograph was paired with a completely fabricated headline (out-of-context caption reuse). "
        "My initial idea was: Can we build an explainable triage assistant that evaluates both digital forensic physics and deep multimodal semantics simultaneously?'</i>",
        body_style
    ))
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "<b>Step 2: The Two-Stream Innovation (Physics Forensics + Deep Semantics):</b><br/>"
        "<i>'To solve both failure modes, NewsGuard runs two parallel streams: (1) The Digital Forensic Stream analyzes microscopic "
        "JPEG compression error (ELA at Q=90) and sensor pattern noise (3 SRM high-pass steganalysis filters), stacking them into a 7-channel "
        "tensor feeding a custom ResNet-34 U-Net for pixel tampering localization. (2) The Deep Semantic Stream extracts 768-D vectors from DistilBERT "
        "and 2048-D features + 49 patch tokens from ResNet-50. Our CrossFusion Transformer uses headline tokens as queries to attend across image patches, "
        "and our Consistency Head projects into a shared 256-D space, achieving 1.00 Macro-F1 on caption swaps.'</i>",
        body_style
    ))
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "<b>Step 3: Reliability & Probability Calibration (Temperature Scaling):</b><br/>"
        "<i>'Deep neural networks are notoriously overconfident (e.g. 99% confident on wrong labels). To ensure trustworthy human triage, "
        "we implemented post-hoc Temperature Scaling (T > 0) optimizing validation Negative Log-Likelihood via L-BFGS. This minimized our "
        "Expected Calibration Error (ECE) without changing argmax classification accuracy. Our policy engine assigns claims to actionable bands: "
        "Low Risk (Green), Review (Yellow), or High Risk (Red) with plain-English audit justifications.'</i>",
        body_style
    ))
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "<b>Step 4: Academic Rigor & Local Integrity:</b><br/>"
        "<i>'NewsGuard operates with zero cloud API dependencies. All models run 100% locally and offline on my NVIDIA GeForce GTX 1650. "
        "Furthermore, we prevented viral duplicate image leakage by partitioning all splits strictly grouped by Reddit Submission ID.'</i>",
        body_style
    ))
    story.append(Spacer(1, 6))

    # 10-Second Examiner Cheat Sheet Table
    story.append(Paragraph("<b>Examiner Quick-Reference Defense Cheat Sheet:</b>", q_title_style))
    cheat_data = [
        ["Examiner Question", "Your 10-Second Core Defense", "Code Location & Formula"],
        ["What loss function trained the U-Net?", "Compound loss: BCE + Soft Dice. Soft Dice maximizes regional IoU and prevents class collapse when tampering area < 3%.", "ng/vision.py: L_total = L_BCE + L_Dice"],
        ["How does Error Level Analysis work?", "Resaves image at JPEG Q=90 and takes difference |I - JPEG_90(I)|. Fresh splices show high error spikes against uniform background.", "ng/forensics.py: seven_channel()"],
        ["What was your toughest bug?", "250x PCA feature norm explosion from passing 32x32 raw thumbnails into ResNet-fitted PCA. Fixed by passing normalized 2048-D ResNet vectors.", "ng/pipeline.py: self.resnet_extractor"],
        ["Does Temperature Scaling hurt accuracy?", "No. T > 0 is strictly monotonic, so argmax_i(z_i) = argmax_i(z_i / T). Ranking is preserved; only confidence is calibrated.", "ng/calibration.py: q_i = exp(z_i/T)/sum exp"],
        ["How do you prevent data leakage?", "Grouped splits by Reddit Submission ID. Viral duplicate images posted across subreddits remain strictly in train, never test.", "ng/data.py: GroupShuffleSplit(group='id')"]
    ]
    t_cheat = make_wrapped_table(cheat_data, [100, 230, 174], bg_header=SECONDARY)
    story.append(t_cheat)
    story.append(Spacer(1, 8))

    # Minute-by-Minute 8-Minute Demo Walkthrough Script
    story.append(Paragraph("<b>Minute-by-Minute 8-Minute Demo Walkthrough Script:</b>", q_title_style))
    script_data = [
        ["Time Window", "Demo Stage", "Actions on Screen (http://localhost:7860)", "What to Say to the Panel"],
        ["00:00 - 01:00", "Problem & Need", "Show Web Dashboard homepage.", "'Human fact-checkers are overwhelmed. NLP alone misses spliced images; CV alone misses out-of-context caption reuse. NewsGuard is an explainable multimodal triage assistant.'"],
        ["01:00 - 02:30", "Dual Architecture", "Explain the 4 Evidence Tabs.", "'Our pipeline runs two streams: 7-channel digital forensics (ELA + SRM high-pass residuals) feeding a ResNet-34 U-Net, and deep semantic representations (ResNet-50 + DistilBERT) feeding CrossFusion.'"],
        ["02:30 - 04:30", "Live Demonstration", "Test 3 cases: (1) Clean Quad, (2) Synthetic Splice, (3) Swapped.", "'Notice Case 1: Clean ELA, no tampering mask, P(true)=48%, triaged as Review. Case 2: Red mask pinpoints exact spliced boundaries. Case 3: Consistency Head drops below threshold, flagging caption swap.'"],
        ["04:30 - 06:00", "Loss & Calibration", "Show report.json & calibration tab.", "'We train the U-Net with Soft Dice + BCE loss to prevent class collapse on small splices. Softmax probabilities are calibrated via post-hoc Temperature Scaling to minimize ECE.'"],
        ["06:00 - 07:00", "Benchmarks & Rigor", "Review confusion matrix & baselines.", "'We evaluated on Fakeddit and CASIA v2. Our multimodal model outperforms heuristic ELA baselines and unimodal text/vision ablations, executing in ~2.3 seconds on GPU.'"],
        ["07:00 - 08:00", "Failure Analysis & Ethics", "Discuss PCA scale fix & human triage.", "'We identified and fixed a 250x PCA feature norm explosion during development. Ethically, NewsGuard never issues an automated guilty verdict; it queues claims for human fact-checkers.'"]
    ]
    t_script = make_wrapped_table(script_data, [65, 85, 155, 199], bg_header=PRIMARY)
    story.append(t_script)
    story.append(Spacer(1, 8))

    readiness_text = (
        "<b>Final Viva Readiness Checklist:</b> System running locally on http://localhost:7860 | 67/67 unit tests passing (pytest tests/ -v) | "
        "Weights verified in weights/ (unet_best.pt, head_mlp.pt, head_consistency.pt, head_cross.pt) | Offline execution verified (NG_OFFLINE=1) | "
        "NVIDIA GeForce GTX 1650 active | All 39 questions, mathematical proofs, and architectural decisions prepared for defense."
    )
    t_readiness = Table([[Paragraph(readiness_text, callout_style)]], colWidths=[504])
    t_readiness.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ('BORDER', (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('ROUNDEDCORNERS', [4, 4, 4, 4]),
    ]))
    story.append(t_readiness)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Master Viva & Mind Map PDF successfully built at: {out_file.resolve()}")


if __name__ == "__main__":
    target = "understanding_and_study_guide/1_master_viva_and_solutions/NewsGuard_Master_Viva_MindMap_and_Solutions.pdf"
    if len(sys.argv) > 1:
        target = sys.argv[1]
    build_master_pdf(target)
