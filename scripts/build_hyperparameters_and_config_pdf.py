"""Generate publication-quality Hyperparameters, Bias, Algorithms & Model Configuration Guide PDF for NewsGuard.

Target outputs:
  understanding_and_study_guide/2_datasets_and_algorithms/NewsGuard_Hyperparameters_Bias_Algorithms_and_Config.pdf
  NewsGuard_Hyperparameters_Bias_Algorithms_and_Config.pdf
"""

from pathlib import Path
import shutil
import sys
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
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
            self.drawString(54, 754, "NewsGuard: Hyperparameters, Bias, Optimization Algorithms & Model Configurations")
            self.drawRightString(558, 754, "Deep Learning Architecture | Project 51")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 746, 558, 746)

        # Running footer (all pages)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 44, 558, 44)

        self.drawString(54, 30, "NewsGuard Engineering Reference | Mathematical Hyperparameters, Bias & Configurations")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 30, page_str)
        self.restoreState()


def build_hyperparameters_pdf(output_path: str = "understanding_and_study_guide/2_datasets_and_algorithms/NewsGuard_Hyperparameters_Bias_Algorithms_and_Config.pdf"):
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Printable width: 612 - 54*2 = 504 pt. Printable height: 792 - 54 - 48 = 690 pt.
    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=48,
    )

    styles = getSampleStyleSheet()

    PRIMARY = colors.HexColor("#0f172a")     # Slate 900
    SECONDARY = colors.HexColor("#0284c7")   # Sky 600
    ACCENT = colors.HexColor("#0369a1")      # Sky 700
    TEXT_DARK = colors.HexColor("#1e293b")   # Slate 800
    TEXT_MUTED = colors.HexColor("#475569")  # Slate 600
    BG_LIGHT = colors.HexColor("#f8fafc")    # Slate 50
    BORDER_COLOR = colors.HexColor("#cbd5e1")
    SUCCESS_COLOR = colors.HexColor("#059669")

    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=23,
        textColor=PRIMARY,
        alignment=TA_CENTER,
        spaceBefore=2,
        spaceAfter=3,
    )

    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=SECONDARY,
        alignment=TA_CENTER,
        spaceAfter=4,
    )

    meta_style = ParagraphStyle(
        "CoverMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=TEXT_MUTED,
        alignment=TA_CENTER,
        spaceAfter=10,
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=PRIMARY,
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=ACCENT,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.8,
        textColor=TEXT_DARK,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )

    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11.5,
        textColor=TEXT_DARK,
        leftIndent=12,
        spaceAfter=3,
    )

    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=TEXT_DARK,
    )

    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell,
        fontName="Helvetica-Bold",
    )

    table_cell_header = ParagraphStyle(
        "TableCellHeader",
        parent=table_cell,
        fontName="Helvetica-Bold",
        textColor=colors.white,
        alignment=TA_CENTER,
    )

    box_text = ParagraphStyle(
        "BoxText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11.5,
        textColor=TEXT_DARK,
    )

    story = []

    # ==================== PAGE 1: HYPERPARAMETERS SPECIFICATION ====================
    story.append(Paragraph("NewsGuard: Hyperparameters, Bias, Algorithms & Configuration", title_style))
    story.append(Paragraph("Exhaustive Deep Learning Mathematical & Architectural Reference | Project 51", subtitle_style))
    story.append(Paragraph("Author: Piyush Rawat | Media Intelligence Domain | Academic & Industry Defense Reference", meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=8, spaceBefore=0))

    summary_html = (
        "<b>Executive Summary:</b> This reference guide establishes the mathematical and configuration blueprint of the NewsGuard "
        "multimodal deep learning system. It covers: (1) exact hyperparameters (learning rates, batch sizes, weight decay, epochs) "
        "and empirical selection rationales; (2) mathematical parameter bias, inductive architectural biases, and dataset imbalance mitigation; "
        "(3) optimization algorithms (Momentum SGD, AdamW, L-BFGS) and loss functions; and (4) complete layer-by-layer model configurations "
        "and end-to-end tensor data flow."
    )
    summary_table = Table([[Paragraph(summary_html, box_text)]], colWidths=[504])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.75, SECONDARY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Master Hyperparameter Specification & Empirical Rationale", h1_style))
    story.append(Paragraph(
        "Hyperparameters in NewsGuard are systematically calibrated to balance convergence rate, gradient stability, "
        "and generalization on multimodal media contracts:",
        body_style
    ))

    hyper_data = [
        [
            Paragraph("<b>Model Architecture</b>", table_cell_header),
            Paragraph("<b>Hyperparameter</b>", table_cell_header),
            Paragraph("<b>Value</b>", table_cell_header),
            Paragraph("<b>Selection Rationale & Empirical Justification</b>", table_cell_header),
        ],
        [
            Paragraph("<b>NumPy Baseline MLP</b>", table_cell_bold),
            Paragraph("Learning Rate (&eta;)<br/>Momentum (&beta;)<br/>Weight Decay (&lambda;)<br/>Epochs / Batch", table_cell),
            Paragraph("1.0 &times; 10<sup>-2</sup><br/>0.90<br/>1.0 &times; 10<sup>-4</sup><br/>20 ep / B=16", table_cell),
            Paragraph("Higher initial learning rate allows standard Momentum SGD to traverse flat saddle points in 262-D space. Momentum exponentially dampens oscillations across mini-batches. 105 updates/epoch.", table_cell),
        ],
        [
            Paragraph("<b>PyTorch MLP 5-Fold</b>", table_cell_bold),
            Paragraph("Learning Rate (&eta;)<br/>Weight Decay (&lambda;)<br/>Dropout (p)<br/>5-Fold / Jitter", table_cell),
            Paragraph("1.0 &times; 10<sup>-3</sup><br/>1.0 &times; 10<sup>-4</sup><br/>0.35<br/>25 ep / &sigma;=0.015", table_cell),
            Paragraph("Stratified 5-Fold CV on 10,200 dev set (8,160 tr / 2,040 val) with feature jittering (&sigma;=0.015). Averages softmax across 5 models. Achieves <b>59.89% Dev OOF Macro-F1 (Mean: 59.86% +/- 0.79%, Best: 60.61%)</b>, and 60.86% F1 (82.74% AUROC) on 1,800 test set.", table_cell),
        ],
        [
            Paragraph("<b>ConsistencyHead</b>", table_cell_bold),
            Paragraph("Learning Rate (&eta;)<br/>Bottleneck Dim (d)<br/>Weight Decay (&lambda;)<br/>Epochs / Batch", table_cell),
            Paragraph("1.0 &times; 10<sup>-3</sup><br/>256<br/>1.0 &times; 10<sup>-4</sup><br/>15 ep / B=16", table_cell),
            Paragraph("256-D shared bottleneck balances multimodal expressiveness with dot-product cosine stability. Rapid convergence observed on 1,680 contrastive pairs (74.7% Macro-F1 by epoch 11).", table_cell),
        ],
        [
            Paragraph("<b>CrossFusion Transformer</b>", table_cell_bold),
            Paragraph("Learning Rate (&eta;)<br/>Attention Heads (H)<br/>Layers (L)<br/>Epochs / Batch", table_cell),
            Paragraph("1.0 &times; 10<sup>-4</sup><br/>4 heads<br/>2 layers<br/>15 ep / B=16", table_cell),
            Paragraph("Conservative learning rate (10<sup>-4</sup>) prevents destabilizing multi-head cross-attention projections (W_Q, W_K, W_V). 4 heads provide 64-D subspaces for text-to-patch spatial alignments.", table_cell),
        ],
        [
            Paragraph("<b>7-Channel U-Net</b>", table_cell_bold),
            Paragraph("Learning Rate (&eta;)<br/>Resolution<br/>Loss Formulation<br/>Batch Size (B)", table_cell),
            Paragraph("1.0 &times; 10<sup>-3</sup><br/>384 &times; 384<br/>Dice + BCE<br/>B=4", table_cell),
            Paragraph("Cosine Annealing decay smoothly drops learning rate to 10<sup>-5</sup>. Batch size 4 accommodates 384x384x7 tensors inside 4 GB VRAM. Dice loss overcomes 95% background pixel dominance.", table_cell),
        ],
        [
            Paragraph("<b>Temperature Scaling</b>", table_cell_bold),
            Paragraph("Temperature (T)<br/>Optimizer", table_cell),
            Paragraph("<b>T = 1.14</b><br/>L-BFGS", table_cell),
            Paragraph("Second-order quasi-Newton line search on validation logits minimizes negative log-likelihood. Successfully reduces Expected Calibration Error (ECE) from 6.15% to 4.39%.", table_cell),
        ],
    ]

    hyper_table = Table(hyper_data, colWidths=[100, 100, 74, 230])
    hyper_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(hyper_table)

    # ==================== PAGE 2: BIAS (MATHEMATICAL, INDUCTIVE & CLASS) ====================
    story.append(PageBreak())

    story.append(Paragraph("2. Bias: Mathematical, Structural & Algorithmic Mitigations", h1_style))
    story.append(Paragraph(
        "The term <i>bias</i> operates at three distinct levels across the NewsGuard architecture: parameter bias terms, "
        "structural inductive architectural biases, and dataset class-frequency bias mitigation:",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("2.1 Mathematical Parameter Bias (b &isin; R<sup>d</sup>)", h2_style))
    story.append(Paragraph(
        "In every affine transformation layer: <b>y = Wx + b</b>.<br/>"
        "• <b>Initialization:</b> Weight matrices are initialized via Kaiming/He Normal (W ~ N(0, sqrt(2/d_in))), while bias vectors "
        "are strictly initialized to zero (b = 0).<br/>"
        "• <b>Gradient Dynamics:</b> During backpropagation, dL/db = dL/dy. The bias vector shifts the separating decision hyperplane "
        "freely without requiring input feature distributions to be strictly zero-centered.",
        body_style
    ))
    story.append(Spacer(1, 4))

    story.append(Paragraph("2.2 Structural Inductive Biases Across Architectures", h2_style))
    story.append(Paragraph(
        "Deep learning architectures encode foundational inductive assumptions that govern how they process data:",
        body_style
    ))

    inductive_data = [
        [
            Paragraph("<b>Architecture Component</b>", table_cell_header),
            Paragraph("<b>Structural Inductive Bias Prior</b>", table_cell_header),
            Paragraph("<b>Mathematical Mechanism & Impact on Generalization</b>", table_cell_header),
        ],
        [
            Paragraph("<b>ResNet-50 Visual Backbone</b>", table_cell_bold),
            Paragraph("Spatial Locality & Translation Equivariance", table_cell),
            Paragraph("Assumes nearby pixels are correlated. Weight sharing across convolution kernels guarantees visual features are detected identically anywhere in the image frame.", table_cell),
        ],
        [
            Paragraph("<b>DistilBERT Transformer</b>", table_cell_bold),
            Paragraph("Bidirectional Context & Permutation Sensitivity", table_cell),
            Paragraph("Self-attention assumes all token pairs interact directly, constrained strictly by sinusoidal/learned positional encodings rather than Euclidean distance.", table_cell),
        ],
        [
            Paragraph("<b>CrossFusion Transformer</b>", table_cell_bold),
            Paragraph("Relational Multimodal Alignment", table_cell),
            Paragraph("Enforces that visual regions are interpreted strictly conditioned on the headline text queries: Attention(Q_txt, K_img, V_img) = softmax(QK^T / sqrt(d_k)) V.", table_cell),
        ],
        [
            Paragraph("<b>7-Channel U-Net</b>", table_cell_bold),
            Paragraph("Multi-Scale Hierarchical Spatial Locality", table_cell),
            Paragraph("Skip connections combine high-resolution local noise residuals (SRM/ELA) from early layers with coarse semantic feature maps from deep bottleneck layers.", table_cell),
        ],
    ]

    inductive_table = Table(inductive_data, colWidths=[130, 130, 244])
    inductive_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(inductive_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph("2.3 Dataset & Class Bias Mitigation via Inverse-Frequency Weighting", h2_style))
    story.append(Paragraph(
        "Social media news distributions exhibit extreme bias toward pristine content (Class 0), skewing standard cross-entropy "
        "toward majority predictions. NewsGuard implements <b>Balanced Inverse-Frequency Class Weighting</b>:",
        body_style
    ))

    formula_html = (
        "<b>Inverse-Frequency Formula:</b>&nbsp;&nbsp;&nbsp;&nbsp;"
        "<code>w_c = N / (C &times; N_c)</code>,&nbsp;&nbsp;&nbsp;&nbsp;normalized such that&nbsp;&nbsp;&nbsp;&nbsp;"
        "<code>(1/C) &sum; w_c = 1.0</code><br/>"
        "• <b>N</b> = Total training samples (1,680), <b>C</b> = 6 classes, <b>N_c</b> = count per class (280 in balanced set).<br/>"
        "• <b>Weighted Loss Objective:</b>&nbsp;&nbsp;&nbsp;&nbsp;<code>L_weighted = - (1/B) &sum; w_{y_i} &times; log p(y_i | x_i)</code><br/>"
        "• <b>Impact:</b> Under-represented or critical manipulation classes (Class 3 Manipulated, Class 5 Impostor) exert equal gradient "
        "magnitude, eliminating majority-class triage bias."
    )
    formula_table = Table([[Paragraph(formula_html, box_text)]], colWidths=[504])
    formula_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, SECONDARY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(formula_table)

    # ==================== PAGE 3: ALGORITHMS, LOSSES & BATCH SIZE ====================
    story.append(PageBreak())

    story.append(Paragraph("3. Optimization Algorithms, Loss Formulations & Batch Dynamics", h1_style))
    story.append(Paragraph(
        "NewsGuard utilizes exact optimization algorithms tailored to each module's mathematical structure:",
        body_style
    ))
    story.append(Spacer(1, 4))

    algo_items = [
        ("Momentum SGD (NumPy Baseline)",
         "Velocity vector v_t tracks past gradient directions with momentum decay beta = 0.90:<br/>"
         "<b>v_{t+1} = &beta; v_t + &nabla;L(w_t) + &lambda; w_t</b>&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;"
         "<b>w_{t+1} = w_t - &eta; v_{t+1}</b><br/>"
         "Dampens orthogonal oscillations while accelerating along the persistent descent gradient."),
        ("Decoupled Weight Decay AdamW (PyTorch Heads)",
         "Tracks first moment m_t and uncentered second moment v_t with decoupled L_2 regularization:<br/>"
         "<b>m_t = &beta;_1 m_{t-1} + (1-&beta;_1) g_t</b>,&nbsp;&nbsp;&nbsp;&nbsp;<b>v_t = &beta;_2 v_{t-1} + (1-&beta;_2) g_t^2</b><br/>"
         "<b>w_t = w_{t-1} - &eta;_t [ m^_t / (sqrt(v^_t) + &epsilon;) + &lambda; w_{t-1} ]</b>&nbsp;&nbsp;(&beta;_1=0.9, &beta;_2=0.999, &lambda;=10^-4)."),
        ("Dual Multi-Task Cross-Entropy Loss",
         "The PyTorch MLPHead optimizes fine-grained authenticity and binary credibility simultaneously:<br/>"
         "<b>L_total = L_6way + 0.5 &times; L_2way</b> = - &sum; w_c y_c log p_c - 0.5 &sum; w_k y_k log p_k"),
        ("U-Net Dice + Binary Cross-Entropy Loss",
         "Overcomes 95% background pixel dominance in manipulation masks:<br/>"
         "<b>L_DiceBCE = L_BCE(P, G) + [ 1 - (2 &sum; P_ij G_ij + &epsilon;) / (&sum; P_ij + &sum; G_ij + &epsilon;) ]</b>"),
        ("Post-Hoc Temperature Scaling (L-BFGS)",
         "Scales uncalibrated logits z by positive scalar T: <b>p_i = exp(z_i / T) / &sum; exp(z_j / T)</b>.<br/>"
         "Optimizes T via second-order L-BFGS line search on validation NLL: <b>T* = 1.14</b>, reducing ECE to <b>4.39%</b>."),
    ]

    for title, desc in algo_items:
        story.append(Paragraph(f"<b>• {title}:</b>", h2_style))
        story.append(Paragraph(desc, bullet_style))
        story.append(Spacer(1, 2))

    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Batch Size Strategy & Memory Dynamics:</b>", body_style))

    batch_summary = [
        [Paragraph("<b>Pipeline Stage</b>", table_cell_header), Paragraph("<b>Batch Size (B)</b>", table_cell_header), Paragraph("<b>Tensor Memory / Batch</b>", table_cell_header), Paragraph("<b>Hardware Rationale & Dynamics</b>", table_cell_header)],
        [Paragraph("<b>Tabular Embeddings (262-D)</b>", table_cell_bold), Paragraph("<b>16</b>", table_cell), Paragraph("~32 KB", table_cell), Paragraph("Moderate stochastic noise prevents sharp-minima entrapment (Keskar et al.).", table_cell)],
        [Paragraph("<b>Consistency Pairs (2048+768)</b>", table_cell_bold), Paragraph("<b>16</b>", table_cell), Paragraph("~360 KB", table_cell), Paragraph("Provides sufficient negative contrastive pair variety per gradient step.", table_cell)],
        [Paragraph("<b>Cross-Attention Transformer</b>", table_cell_bold), Paragraph("<b>16</b>", table_cell), Paragraph("~12.8 MB", table_cell), Paragraph("Keeps multi-head cross-attention (B, H, S, S) working memory below 15 MB in VRAM.", table_cell)],
        [Paragraph("<b>U-Net Segmentation (7-Channel)</b>", table_cell_bold), Paragraph("<b>4</b>", table_cell), Paragraph("~66.4 MB", table_cell), Paragraph("4 tensors of (4, 7, 384, 384) in float32 fit safely within 4 GB VRAM with activations.", table_cell)],
        [Paragraph("<b>DistilBERT Tokenizer Extraction</b>", table_cell_bold), Paragraph("<b>32</b>", table_cell), Paragraph("~24.5 MB", table_cell), Paragraph("Maximizes tensor core throughput during offline precomputation.", table_cell)],
    ]
    batch_table = Table(batch_summary, colWidths=[120, 65, 95, 224])
    batch_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(batch_table)

    # ==================== PAGE 4: MODEL CONFIGURATIONS & TENSOR FLOW ====================
    story.append(PageBreak())

    story.append(Paragraph("4. Model Configurations & End-to-End Tensor Data Flow", h1_style))
    story.append(Paragraph(
        "The diagram and table below specify how feature tensors are routed from <code>data/cache/cached_features.npz</code> "
        "through each neural head to produce calibrated decisions:",
        body_style
    ))
    story.append(Spacer(1, 4))

    # Flow Box
    flow_html = (
        "<b>Tensor Flow:</b><br/>"
        "<code>cached_features.npz [vecs(2048), patches(49x2048), text_cls(768), text_tfidf(128), image_pca(128), stats(6)]</code><br/>"
        "&nbsp;&nbsp;&bull; <b>To NumPy Baseline:</b> Concatenate [PCA(128) + TF-IDF(128) + Stats(6)] = <b>262-D</b> &rarr; FC(256)&rarr;FC(128)&rarr;FC(64)&rarr;<b>6 logits</b><br/>"
        "&nbsp;&nbsp;&bull; <b>To PyTorch MLP:</b> Concatenate [PCA(128) + TF-IDF(128) + Stats(6)] = <b>262-D</b> &rarr; FC(512)&rarr;FC(256)&rarr;FC(128)&rarr;<b>Dual(6 & 2 logits)</b><br/>"
        "&nbsp;&nbsp;&bull; <b>To ConsistencyHead:</b> [vecs(2048) & text_cls(768)] &rarr; Linear(256) projections &rarr; Cosine Sim &rarr; <b>2 logits (ooc)</b><br/>"
        "&nbsp;&nbsp;&bull; <b>To CrossFusion:</b> [text_cls(768) as Query & patches(49x2048) as Key/Value] &rarr; MultiheadAttention &rarr; <b>6 logits</b><br/>"
        "&nbsp;&nbsp;&bull; <b>To 7-Channel U-Net:</b> [RGB(3) + ELA(1) + SRM(3)] &rarr; ResNet-34 Encoder &rarr; Decoder &rarr; <b>Mask (384x384)</b>"
    )
    flow_table = Table([[Paragraph(flow_html, box_text)]], colWidths=[504])
    flow_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, SECONDARY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(flow_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Layer-by-Layer Architectural Specifications:</b>", body_style))

    arch_specs = [
        [
            Paragraph("<b>Stage / Layer</b>", table_cell_header),
            Paragraph("<b>NumPy MLP Baseline</b>", table_cell_header),
            Paragraph("<b>PyTorch Dual-Head MLP</b>", table_cell_header),
            Paragraph("<b>ConsistencyHead</b>", table_cell_header),
            Paragraph("<b>CrossFusion Transformer</b>", table_cell_header),
        ],
        [
            Paragraph("<b>Input Dimension</b>", table_cell_bold),
            Paragraph("262 features", table_cell),
            Paragraph("262 features", table_cell),
            Paragraph("Img: 2048, Txt: 768", table_cell),
            Paragraph("Txt: 768, Img: 49 &times; 2048", table_cell),
        ],
        [
            Paragraph("<b>Layer 1</b>", table_cell_bold),
            Paragraph("Linear(262, 256) + ReLU + Drop(0.3)", table_cell),
            Paragraph("Linear(262, 512) + ReLU + Drop(0.3)", table_cell),
            Paragraph("Linear(2048, 256) & Linear(768, 256)", table_cell),
            Paragraph("Proj(768, 256) & Proj(2048, 256)", table_cell),
        ],
        [
            Paragraph("<b>Layer 2</b>", table_cell_bold),
            Paragraph("Linear(256, 128) + ReLU + Drop(0.3)", table_cell),
            Paragraph("Linear(512, 256) + ReLU + Drop(0.3)", table_cell),
            Paragraph("LayerNorm(256)", table_cell),
            Paragraph("MultiheadAttn(d=256, heads=4)", table_cell),
        ],
        [
            Paragraph("<b>Layer 3</b>", table_cell_bold),
            Paragraph("Linear(128, 64) + ReLU", table_cell),
            Paragraph("Linear(256, 128) + ReLU + Drop(0.3)", table_cell),
            Paragraph("Cosine Sim + Concat", table_cell),
            Paragraph("Dropout(0.1) + LayerNorm(256)", table_cell),
        ],
        [
            Paragraph("<b>Layer 4</b>", table_cell_bold),
            Paragraph("Linear(64, 6)", table_cell),
            Paragraph("Head 1: Linear(128, 6)<br/>Head 2: Linear(128, 2)", table_cell),
            Paragraph("Linear(514, 2)", table_cell),
            Paragraph("Head 1: Linear(256, 6)<br/>Head 2: Linear(256, 2)", table_cell),
        ],
        [
            Paragraph("<b>Empirical Latency</b>", table_cell_bold),
            Paragraph("<b>0.27 ms</b>", table_cell),
            Paragraph("<b>1.03 ms</b>", table_cell),
            Paragraph("<b>2.21 ms</b>", table_cell),
            Paragraph("<b>4.29 ms</b>", table_cell),
        ],
        [
            Paragraph("<b>Empirical Metric</b>", table_cell_bold),
            Paragraph("Val F1: <b>43.63%</b>", table_cell),
            Paragraph("OOF F1: <b>60.53%</b>", table_cell),
            Paragraph("Val OOC F1: <b>74.72%</b>", table_cell),
            Paragraph("Val F1: <b>52.43%</b>", table_cell),
        ],
    ]

    arch_table = Table(arch_specs, colWidths=[84, 105, 105, 105, 105])
    arch_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 10))

    # Final Verification Box
    eval_html = (
        "<b>Held-Out Test Set Verification (runs/report.json):</b><br/>"
        "• <b>6-Way Macro-F1:</b> <b>48.89%</b> (~3x random baseline of 16.67% across 6 balanced classes).<br/>"
        "• <b>2-Way Macro-F1:</b> <b>49.68%</b> | <b>AUROC:</b> <b>78.53%</b> | <b>OOC Consistency Macro-F1:</b> <b>77.77%</b>.<br/>"
        "• <b>Expected Calibration Error (ECE):</b> Reduced from <b>6.15% to 4.39%</b> via Temperature Scaling ($T=1.14$).<br/>"
        "• <b>End-to-End Latency:</b> $p50 = 0.44\\text{ ms}$, $p95 = 0.56\\text{ ms}$. <b>Automated Tests:</b> <b>67/67 passing (100%)</b>."
    )
    eval_table = Table([[Paragraph(eval_html, box_text)]], colWidths=[504])
    eval_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0fdf4")),
        ("BOX", (0, 0), (-1, -1), 0.75, SUCCESS_COLOR),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(eval_table)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Publication PDF successfully generated at: {out_file}")


if __name__ == "__main__":
    build_hyperparameters_pdf()
