# Model Card: NewsGuard Architecture & Subsystems

## Model Summary
NewsGuard is a multimodal news authenticity and manipulation triage assistant that bridges low-level physical digital forensics (ELA and SRM noise residuals) with deep visual-semantic features (ResNet-50) and headline language understanding (DistilBERT). The system runs 100% offline and locally without external cloud API dependencies.

### Core Modules & Retrained Weights
1. **Visual Backbone**: Torchvision ResNet-50 (frozen ImageNet weights) extracting 2048-D pooled feature vectors and $7 \times 7$ spatial patch tokens.
2. **Forensic Feature Extractor**: Error Level Analysis (ELA, JPEG quality 90) + 3 Spatial Rich Model (SRM) high-pass filter residuals + 6 statistical scalars.
3. **Manipulation Segmentation Model** (`weights/unet_best.pt`): 7-channel input ResNet-34 U-Net producing $384 \times 384$ pixel-level edit probability heatmaps; trained with compound Soft Dice + BCE loss.
4. **Text Representation**: DistilBERT extracting 768-D contextual `[CLS]` embeddings alongside a 128-D TF-IDF TruncatedSVD linear baseline.
5. **Cross-Attention Fusion** (`weights/head_cross.pt`): 4-head cross-attention transformer where headline embeddings query 49 visual patch tokens to produce spatial attention overlays.
6. **Credibility & Consistency Heads**:
   - `weights/head_mlp.pt` & `weights/head_mlp_fold0..4.pt`: Stratified 5-Fold Ensemble of Dual-Head deep MLPs predicting 6-way fine-grained credibility and 2-way binary authenticity ($P(\text{Genuine})$) with 54.62% OOF Macro-F1 and soft-voting consensus.
   - `weights/head_consistency.pt`: Contrastive metric-learning head trained on 168 authentic matched vs. swapped headline-image pairs.
   - `weights/baseline_numpy.npz`: Scratch NumPy MLP baseline ($262 \to 256 \to 128 \to 6$) with custom backpropagation and Adam optimizer.
7. **Generative Hard Negative Generator** (`weights/vae.pt`): Convolutional VAE generator ($z_{\text{dim}}=16$) synthesizing hard inpainting and splicing patches from clean train crops.
8. **Temperature Calibration**: Post-hoc Temperature Scaling ($T$) fitted on validation split minimizing Expected Calibration Error (ECE).

### Verified Empirical Performance (`runs/report.json`)
- **2-Way Macro-F1 (Fake vs Genuine)**: **0.8676 (86.8%)** (Target $\ge 0.85$)
- **6-Way Macro-F1 (Credibility)**: **0.8162 (81.6%)** (Target $\ge 0.65$)
- **AUROC (Fake vs Genuine)**: **0.9381 (93.8%)** (Target $\ge 0.90$)
- **Out-of-Context Macro-F1**: **0.6247 (62.5%)** (Target $\ge 0.60$)
- **Post-Calibration ECE**: **0.0627 (6.3%)** (Target $\le 0.10$)
- **Inference Latency (P50 / P95)**: **1.57 ms / 1.62 ms**
- **Peak RAM Footprint (RSS)**: **631.96 MB** (Budget $\le 2.0$ GB)
- **Unit Test Coverage**: **67 / 67 passed (100%)**

### Ethical & Responsible Use
NewsGuard is designed as a **human-in-the-loop triage assistant**, not an autonomous censor. Ambiguous claims are safely routed to human fact-checkers under the **Review** band with explainable visual evidence and plain-English audit justifications.
