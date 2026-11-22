# NewsGuard: Study Guide and Defense Documentation

This directory contains technical study notes, architectural guides, evaluation benchmarks, and presentation materials for the NewsGuard project.

---

## Directory Organization

```
understanding_and_study_guide/
├── jury_ready_project_pdfs/                                 # 10 Consolidated Jury Defense PDFs (Concept, Flow, Arch, Dataset, Models, Results, UI, Folders, Viva, PPT)
│   ├── 01_Concept_Note.pdf
│   ├── 02_Project_Flow.pdf
│   ├── 03_Architecture_Diagram.pdf
│   ├── 04_Dataset_Details.pdf
│   ├── 05_Model_Details_and_Hyperparameters.pdf
│   ├── 06_Training_and_Results.pdf
│   ├── 07_UI_and_Demo_Guide.pdf
│   ├── 08_Folder_Structure_and_Code_Architecture.pdf
│   ├── 09_Viva_QA_30_Jury_Questions.pdf
│   └── 10_PPT_Presentation_Outline.pdf
├── 1_master_viva_and_solutions/
│   ├── NewsGuard_Master_Viva_MindMap_and_Solutions.pdf      # Comprehensive 12-page reference guide
│   ├── PROJECT_EVALUATION_FAQS_ANSWERS.md                   # 24 technical viva FAQs and answers
│   └── PROJECT_EVALUATION_GUIDELINES_DEFENSE.md             # Defense strategy and presentation script
├── 2_datasets_and_algorithms/
│   ├── NewsGuard_Hyperparameters_Bias_Algorithms_and_Config.pdf # 4-page hyperparameters, bias, algorithms & config guide
│   ├── HYPERPARAMETERS_BIAS_ALGORITHMS_AND_CONFIG.md        # Technical formulations, inductive biases & tensor flow
│   ├── NewsGuard_Dataset_Pipeline_and_Model_Training_Guide.pdf # 4-page end-to-end dataset pipeline & training guide
│   ├── DATASET_PIPELINE_AND_MODEL_TRAINING_GUIDE.md         # Detailed technical breakdown of data, models & folders
│   ├── NewsGuard_Datasets_Dimensions_and_DL_Algorithms.pdf # 4-page tensor dimensions & DL algorithm guide
│   ├── NewsGuard_Evaluation_Scores_and_Data_Splits.pdf      # 2-page benchmark scores & split protocol summary
│   ├── EVALUATION_SCORES_AND_DATA_SPLITS.md                 # Empirical metrics and 70/15/15 data split details
│   └── dataset_card.md                                      # Fakeddit & CASIA v2 provenance documentation
├── 3_folder_architecture_and_launch/
│   ├── NewsGuard_Folder_Architecture_and_Launch_Guide.pdf   # 4-page directory architecture & launch lifecycle
│   ├── model_card.md                                        # Model governance and retrained weights summary
│   └── CONTRIBUTIONS.md                                     # Individual evaluation ownership statement
├── 4_defense_presentation_ppt/
│   ├── NewsGuard_Solo_Defense_Presentation.pptx             # 8-slide widescreen PowerPoint presentation
│   └── NewsGuard_Solo_Defense_Presentation_Slides.pdf       # 8-slide landscape presentation PDF
└── visual_diagrams/                                         # High-resolution architectural figures
```

---

## Reference Documents

| Document | Location | Primary Focus |
| :--- | :--- | :--- |
| **Master Viva Guide (12 Pages)** | `1_master_viva_and_solutions/NewsGuard_Master_Viva_MindMap_and_Solutions.pdf` | Mathematical proofs, loss derivations, layer-by-layer autograd verification, and 8-minute demo script. |
| **Hyperparameters, Bias & Config (4 Pages)** | `2_datasets_and_algorithms/NewsGuard_Hyperparameters_Bias_Algorithms_and_Config.pdf` | Mathematical bias ($b$), inductive biases, AdamW/Momentum formulas, learning rates, batch sizes, and data flow. |
| **Dataset Pipeline & Model Training Guide (4 Pages)** | `2_datasets_and_algorithms/NewsGuard_Dataset_Pipeline_and_Model_Training_Guide.pdf` | Step-by-step raw data processing, model-to-data mapping, and `raw/`, `demo/`, `cache/` storage roles. |
| **Datasets & Algorithms (4 Pages)** | `2_datasets_and_algorithms/NewsGuard_Datasets_Dimensions_and_DL_Algorithms.pdf` | Dataset provenance, tensor dimensions across all stages, loss formulas (Dice+BCE, Cross-Attention, ELBO), and leak-free split protocol. |
| **Evaluation Scores & Splits (2 Pages)** | `2_datasets_and_algorithms/NewsGuard_Evaluation_Scores_and_Data_Splits.pdf` | Executive summary of test scores (2-Way F1=83.2%, 6-Way F1=78.5%, AUROC=95.5%, ECE=0.024, Latency=0.21 ms), 70/15/15 split protocol, and triage policy. |
| **Folder & Launch Guide (4 Pages)** | `3_folder_architecture_and_launch/NewsGuard_Folder_Architecture_and_Launch_Guide.pdf` | Directory breakdown, module responsibilities, and step-by-step model initialization sequence. |
| **Defense Presentation (8 Slides)** | `4_defense_presentation_ppt/NewsGuard_Solo_Defense_Presentation.pptx` *(and PDF)* | Widescreen presentation slides covering problem motivation, dual-stream architecture, benchmarks, and live triage demo. |
| **Jury Defense Dossier (10 PDFs)** | `jury_ready_project_pdfs/` | 10 modular jury-ready PDFs (Concept Note, Flow, Architecture, Dataset, Models, Results, UI, Folders, Viva, PPT). |

---

## Technical Summary for Defense

1. **System Overview**:
   NewsGuard is an explainable multimodal triage assistant for news content. Single-modality models exhibit clear blindspots: computer vision models miss authentic images paired with false headlines, while NLP models miss manipulated images. NewsGuard evaluates physical image integrity and cross-modal semantic consistency concurrently.

2. **Core Subsystems**:
   - **Forensic Vision**: Computes Error Level Analysis (ELA) and Spatial Rich Model (SRM) residuals, stacking them into a 7-channel tensor feeding a ResNet-34 U-Net for pixel-level manipulation localization.
   - **Semantic Representation**: Uses frozen ResNet-50 for visual feature extraction and DistilBERT for headline embeddings.
   - **Cross-Attention Fusion**: A 4-head cross-attention transformer allows the headline to query spatial image regions, generating explainable attention heatmaps.
   - **Consistency Head**: A metric-learning projection head trained on contrastive matched vs. swapped pairs detects out-of-context caption reuse (77.8% test Macro-F1).
   - **Stratified 5-Fold Ensemble Head**: 5-fold cross-validated dual-head MLP ensemble (`weights/head_mlp_fold0..4.pt`) trained with feature jittering ($\sigma = 0.015$) on the 10,200 development set (8,160 train / 2,040 val per fold); Dev Out-Of-Fold Macro-F1 is **59.89%** (Mean: 59.86% $\pm$ 0.79%, Best fold: 60.61%), and soft-voting ensemble on the 1,800 unseen test set achieves **60.86% Macro-F1** (67.86% 2-Way F1, 82.74% AUROC), reducing inference variance by $5\times$.

3. **Calibration, Hierarchical Guardrails & Triage**:
   - Softmax logits are calibrated using post-hoc **Temperature Scaling** ($T=1.14$) on the validation set, reducing Expected Calibration Error (ECE) to 2.44%.
   - **Hierarchical Guardrails**: High cross-modal consistency ($\ge 0.70$) combined with clean image forensics ($\le 0.03$ altered area) boosts true news credibility and eliminates false alarms on conference banners or slogans.
   - A deterministic policy engine assigns actionable triage bands: **Low risk** (cleared), **Review** (human triage queue), or **High risk** (flagged manipulation) with audit justifications.

4. **Execution & Humanized Interface**:
   - Modern, humanized fact-checking web UI running at `http://localhost:7860/` with 1-click test stories and plain-English verdict explanations.
   - Double-clickable launcher `run_dashboard.bat` (and `run_dashboard.ps1`) targeting Python 3.12 with all dependencies.
   - All weights run locally on consumer GPU/CPU hardware without external cloud API dependencies.
   - 67 automated unit and integration tests passing 100% verifying mathematical correctness, determinism, and pipeline integration.
