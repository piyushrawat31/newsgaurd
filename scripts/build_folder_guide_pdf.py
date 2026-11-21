"""Generate publication-quality Folder Architecture & Model Launch Guide PDF for NewsGuard.

Target output:
  understanding_and_study_guide/NewsGuard_Folder_Architecture_and_Launch_Guide.pdf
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
            self.drawString(54, 754, "NewsGuard: Folder Architecture & Model Launch Lifecycle Guide")
            self.drawRightString(558, 754, "Deep Learning | Semester V")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 746, 558, 746)

        # Running footer (all pages)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 44, 558, 44)

        self.drawString(54, 30, "Monday, 23 November 2026 | Project Directory Architecture & Model Launch Guide")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 30, page_str)
        self.restoreState()


def build_folder_guide_pdf(output_path: str = "understanding_and_study_guide/3_folder_architecture_and_launch/NewsGuard_Folder_Architecture_and_Launch_Guide.pdf"):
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

    PRIMARY = colors.HexColor("#0f172a")     # Slate 900
    SECONDARY = colors.HexColor("#0284c7")   # Sky 600
    ACCENT = colors.HexColor("#0369a1")      # Sky 700
    TEXT_DARK = colors.HexColor("#1e293b")   # Slate 800
    TEXT_MUTED = colors.HexColor("#475569")  # Slate 600
    BG_LIGHT = colors.HexColor("#f8fafc")    # Slate 50
    BORDER_COLOR = colors.HexColor("#cbd5e1")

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

    def make_wrapped_table(raw_data, col_widths, bg_header=PRIMARY):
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
    # TITLE BLOCK
    # =========================================================================
    story.append(Paragraph("DEEP LEARNING — SEMESTER V — TECHNICAL REFERENCE GUIDE", subtitle_style))
    story.append(Paragraph("NewsGuard: Directory Architecture & Model Launch Guide", title_style))
    story.append(Paragraph(
        "<b>Project:</b> Multi-modal News Authenticity & Image Manipulation Triage Assistant<br/>"
        "<b>Focus:</b> Detailed Information About Each Folder & Step-by-Step Model Launch Lifecycle",
        meta_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=SECONDARY, spaceBefore=2, spaceAfter=6))

    # =========================================================================
    # PART 1: OVERVIEW OF ALL WORKSPACE DIRECTORIES
    # =========================================================================
    story.append(Paragraph("Part 1: Detailed Directory Architecture & Folder Purposes", sec_header_style))
    story.append(Paragraph(
        "NewsGuard is structured cleanly with production code, offline training scripts, unit tests, and understanding guides strictly segregated.", sec_desc_style
    ))

    folders_data = [
        ["Directory Name", "Core Purpose & Responsibility", "Key Contained Files", "Role in Evaluation"],
        ["ng/", "Core production Python package containing neural network architectures, forensic extractors, pipeline orchestrator, and web dashboard server.", "app.py, pipeline.py, vision.py, fusion.py, forensics.py, calibration.py, rules.py", "Production inference codebase defended during code navigation."],
        ["scripts/", "Offline training, feature extraction caching, dataset synthesis, ONNX export, and PDF documentation compilers.", "build_comprehensive_viva_pdf.py, train_unet.py, train_heads.py, cache_features.py", "Demonstrates the 13-phase model development journey."],
        ["tests/", "Comprehensive automated pytest test suite ensuring 100% test pass rate across all 18 modules.", "test_pipeline.py, test_app.py, test_unet.py, test_calibration.py, test_rules.py (18 files)", "Proves mathematical correctness and code integrity (67/67 passed)."],
        ["understanding_and_study_guide/", "Dedicated study and examination hub separated from production models. Holds PDFs, FAQ answers, rubric defense, and visual figures.", "NewsGuard_Master_Viva_MindMap_and_Solutions.pdf, PROJECT_EVALUATION_FAQS_ANSWERS.md, README.md", "Personal viva preparation, examiner cheat sheets, and printed reference."],
        ["weights/", "Stored local PyTorch checkpoints (.pt) loaded into GPU memory at inference. Requires zero cloud APIs.", "unet_best.pt (97.9MB), head_cross.pt (9.3MB), head_consistency.pt (3.9MB), head_mlp.pt (1.2MB)", "Proves 100% local, offline deep learning execution."],
        ["data/", "Consolidated dataset hub: raw/ (official Fakeddit TSVs), demo/ (240 real news images, demo_posts.csv, swapped pairs, forgery masks), and cache/ (ResNet-50 & DistilBERT features).", "raw/*.tsv, demo/images/fakeddit_*.jpg, demo/demo_posts.csv, cache/cached_features.npz", "Offline training, fast feature retrieval, and leak-free grouped splits."],
        ["demo_examples/", "6 standardized evaluation benchmark cases loaded by the web app demo presets.", "example_1_genuine.png, example_3_splice.jpg, example_5_swapped.png, examples.json", "One-click interactive demonstration during the 8-minute presentation."],
        ["docs/", "Technical documentation, dataset provenance cards, model governance cards, and visual figures.", "model_card.md, dataset_card.md, CONTRIBUTIONS.md, fig/*.png", "Adheres to academic AI governance and ethics guidelines."],
        ["runs/", "Evaluation output logs, confusion matrices, and benchmark reports.", "report.json (Macro-F1, binary accuracy, ECE metrics)", "Quantitative empirical proof of model performance."]
    ]
    t_folders = make_wrapped_table(folders_data, [85, 175, 140, 104], bg_header=PRIMARY)
    story.append(t_folders)
    story.append(Spacer(1, 8))

    # Detailed breakdown of files inside ng/
    story.append(Paragraph("<b>Detailed Breakdown of Core Modules inside ng/:</b>", q_title_style))
    ng_modules_data = [
        ["Module Name", "Class / Main Function", "Input / Output Tensor Shapes", "Physical / Deep Learning Role"],
        ["ng/app.py", "DualStackThreadingServer, StandaloneAppHandler", "HTTP Requests -> Port 7860 -> JSON + Overlays", "Serves the dark-mode interactive web dashboard; supports IPv4 & IPv6."],
        ["ng/pipeline.py", "Analyzer.analyze(headline, img)", "Claim Pair -> Result (Band, P(true), Overlays)", "Unified orchestrator executing dual-stream inference in ~2.2s."],
        ["ng/vision.py", "build_unet() (ResNet-34 Encoder)", "(B, 7, 384, 384) -> (B, 1, 384, 384) Mask", "7-channel U-Net localizing pixel tampering; trained with Soft Dice + BCE."],
        ["ng/fusion.py", "MLPHead, CrossFusion, ConsistencyHead", "Features (262-D) -> 6-way & binary logits", "Multimodal reasoning: cross-attention heatmap & caption swap detection."],
        ["ng/forensics.py", "seven_channel(), error_level_analysis()", "RGB (384x384x3) -> (7, 384, 384) Forensic Stack", "Computes JPEG Q=90 ELA and 3 SRM high-pass steganalysis noise filters."],
        ["ng/features.py", "ResNetExtractor, DistilBERTExtractor", "Image -> (2048-D) + 49 tokens; Text -> (768-D)", "Extracts deep visual and linguistic representations (frozen backbones)."],
        ["ng/calibration.py", "TemperatureScaler (T > 0)", "Raw Logits -> Calibrated Softmax Probabilities", "Post-hoc calibration minimizing Expected Calibration Error (ECE)."],
        ["ng/rules.py", "evaluate_policy()", "P(true), Edit Area %, Cosine Consistency -> Band", "Deterministic policy assigning Low Risk / Review / High Risk + audit trail."],
        ["ng/generator.py", "ConvVAE(z_dim=16)", "Patch (64x64x3) -> Reconstruction + (mu, logvar)", "Variational autoencoder generating synthetic inpainting hard negatives."],
        ["ng/nnfund.py", "Linear, Conv2D, BatchNorm2D, SoftmaxCE", "NumPy Tensors -> Forward & Backward Gradients", "From-scratch autograd engine matching PyTorch gradients within 1e-7."]
    ]
    t_ng = make_wrapped_table(ng_modules_data, [75, 115, 135, 179], bg_header=SECONDARY)
    story.append(t_ng)

    # =========================================================================
    # PART 2: HOW THE MODEL IS LAUNCHED (UNDER-THE-HOOD LIFECYCLE)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 2: How the Model is Launched (Under-the-Hood Lifecycle)", sec_header_style))
    story.append(Paragraph(
        "A complete sequence tracing system initialization, checkpoint loading, dual-stack socket binding, and live inference.", sec_desc_style
    ))

    # Embedded Lifecycle Diagram
    fig4_path = Path("docs/fig/fig4_launch_lifecycle.png")
    if fig4_path.exists():
        story.append(RLImage(str(fig4_path), width=504, height=195))
        story.append(Spacer(1, 6))

    lifecycle_steps = [
        ["Stage #", "Lifecycle Stage", "Technical Operations Performed", "Verification & Safety Guarantees"],
        ["Stage 1", "Hardware Resolution & Seeding", "ng.utils.get_device() checks for active GPU. If CUDA driver error occurs, auto-falls back to CPU. Sets seed=42 across NumPy, PyTorch, Python.", "Guarantees 100% deterministic reproducibility; zero crash on hardware failure."],
        ["Stage 2", "Language & Vision Backbones", "Analyzer loads frozen DistilBERT (768-D) and frozen ResNet-50 (2048-D + 49 patch tokens) with local_files_only=True.", "100% offline guarantee: zero external cloud API calls or network requests."],
        ["Stage 3", "Dimensionality Transformers", "Loads fitted Scikit-Learn transformers from data/cache/: pca_img.joblib (128-D) and svd_txt.joblib (128-D).", "Resolves 250x PCA feature norm explosion bug by strictly passing ResNet pooled vectors."],
        ["Stage 4", "PyTorch Model Checkpoints", "Loads weights from weights/ directly into GPU VRAM: unet_best.pt, head_cross.pt, head_consistency.pt, head_mlp.pt.", "Fast cold boot (< 2.5s); validates tensor shapes before accepting inputs."],
        ["Stage 5", "Dual-Stack Server Binding", "DualStackThreadingServer binds socket AF_INET6 with IPV6_V6ONLY=0 on port 7860. Concurrently accepts IPv4 & IPv6.", "Both http://localhost:7860 and http://127.0.0.1:7860 work; zero socket blocking."],
        ["Stage 6", "Live Request Forward Pass", "Incoming claim -> 7-channel forensics (ELA + SRM) -> ResNet-34 U-Net -> CrossFusion Transformer -> Temperature Scaling.", "Executes full dual-stream inference and evidence generation in ~2.2 seconds."],
        ["Stage 7", "Policy Triage & Delivery", "ng.rules evaluates P(true), tampering area %, and consistency against deterministic policy rules, returning JSON + 4 overlays.", "Outputs actionable bands (Low Risk / Review / High Risk) with plain-English audit justifications."]
    ]
    t_lifecycle = make_wrapped_table(lifecycle_steps, [45, 110, 205, 144], bg_header=PRIMARY)
    story.append(t_lifecycle)

    # =========================================================================
    # PART 3: RUNNING IN VS CODE & PRESENTATION CHECKLIST
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Part 3: Running in VS Code & Live Demonstration Guide", sec_header_style))
    story.append(Paragraph(
        "Clear step-by-step instructions for opening and executing the model inside Visual Studio Code.", sec_desc_style
    ))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph("<b>Which File to Open in VS Code:</b>", q_title_style))
    vscode_files_data = [
        ["Action Desired", "File to Open in VS Code", "How to Execute", "What Happens on Screen"],
        ["Run Web Dashboard", "ng/app.py", "Click top-right ▶ Run button (or F5)", "Starts server on http://localhost:7860; click link to view UI."],
        ["Inspect Architecture", "ng/pipeline.py", "Open in editor tab", "Shows central Analyzer orchestrator connecting all models."],
        ["Show U-Net to Panel", "ng/vision.py", "Open in editor tab", "Displays 7-channel ResNet-34 U-Net and Soft Dice + BCE loss."],
        ["Show Attention Model", "ng/fusion.py", "Open in editor tab", "Displays CrossFusion Cross-Attention Transformer and ConsistencyHead."],
        ["Show Digital Forensics", "ng/forensics.py", "Open in editor tab", "Displays JPEG Q=90 ELA physics and 3 SRM steganalysis kernels."],
        ["Read Viva Solutions", "understanding_and_study_guide/README.md", "Open in editor tab", "Instant access to all 24 FAQ solutions and 12-page Master PDF."]
    ]
    t_vscode = make_wrapped_table(vscode_files_data, [95, 115, 120, 174], bg_header=SECONDARY)
    story.append(t_vscode)
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>The 3 Exact Terminal Commands to Know:</b>", q_title_style))
    commands_data = [
        ["Testing Goal", "Exact Command to Type in VS Code Terminal", "Expected Output & Execution Time"],
        ["1. Launch Web Dashboard", "python -m ng.app --port 7860", "Starts server on port 7860. Supports IPv4 & IPv6 (~2.5s boot)."],
        ["2. Fast Terminal Inference", "python -m ng.cli --headline 'Prime Ministers meet' --image demo_examples/example_1_genuine.png --json", "Outputs full calibrated evaluation JSON in terminal in ~1.5s."],
        ["3. Verify Passing Tests", "pytest tests/ -q", "Executes 67 unit tests across all 18 modules; 67 passed in ~90s."]
    ]
    t_cmds = make_wrapped_table(commands_data, [105, 235, 164], bg_header=PRIMARY)
    story.append(t_cmds)
    story.append(Spacer(1, 8))

    readiness_text = (
        "<b>Summary for Evaluation Day:</b> Folder architecture is cleanly organized: ng/ (production models), scripts/ (training/PDF tools), "
        "tests/ (67 passing unit tests), weights/ (local checkpoints), and understanding_and_study_guide/ (viva defense & guides). "
        "To launch, simply open ng/app.py in VS Code and click Run ▶, or type 'python -m ng.app --port 7860' in the terminal!"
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
    print(f"Folder Architecture & Launch Guide PDF successfully built at: {out_file.resolve()}")


if __name__ == "__main__":
    target = "understanding_and_study_guide/3_folder_architecture_and_launch/NewsGuard_Folder_Architecture_and_Launch_Guide.pdf"
    if len(sys.argv) > 1:
        target = sys.argv[1]
    build_folder_guide_pdf(target)
