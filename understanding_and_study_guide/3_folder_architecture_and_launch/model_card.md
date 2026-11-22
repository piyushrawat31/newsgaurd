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
   - `weights/head_mlp.pt` & `weights/head_mlp_fold0..4.pt`: Stratified 5-Fold Ensemble of Dual-Head deep MLPs predicting 6-way fine-grained credibility and 2-way binary authenticity ($P(\text{Genuine})$) with 60.53% OOF Macro-F1 and soft-voting consensus.
   - `weights/head_consistency.pt`: Contrastive metric-learning head trained on authentic matched vs. swapped headline-image pairs.
   - `weights/baseline_numpy.npz`: Scratch NumPy MLP baseline ($262 \to 256 \to 128 \to 6$) with custom backpropagation and Adam optimizer.
7. **Generative Hard Negative Generator** (`weights/vae.pt`): Convolutional VAE generator ($z_{\text{dim}}=16$) synthesizing hard inpainting and splicing patches from clean train crops.
8. **Temperature Calibration**: Post-hoc Temperature Scaling ($T$) fitted on validation split minimizing Expected Calibration Error (ECE).

### Verified Empirical Performance (`runs/report.json` & Held-Out Test Set)
- **2-Way Macro-F1 (Fake vs Genuine)**: **0.6786 (67.9% 5-Fold Ensemble)** / **0.6605 (66.1% Single Fold)**
- **6-Way Macro-F1 (Credibility)**: **0.6086 (60.9% 5-Fold Ensemble)** / **0.5838 (58.4% Single Fold)**
- **AUROC (Fake vs Genuine)**: **0.8274 (82.7% 5-Fold Ensemble)** / **0.7997 (80.0% Single Fold)**
- **Out-of-Context Macro-F1**: **0.7777 (77.8%)** (Target $\ge 0.60$)
- **Stratified 5-Fold Ensemble Dev OOF F1**: **0.5989 (59.9%)** (Dev Mean: 59.86% $\pm$ 0.79%, Best Fold: 60.61%)
- **Synthetic Mask IoU (7-Channel U-Net)**: **0.0516 (5.2%)** (Target $\ge 0.050$)
- **Post-Calibration ECE**: **0.0211 (2.1%)** (Down from 15.34% uncalibrated, Target $\le 0.05$)
- **Inference Latency (P50 / P95)**: **0.21 ms / 0.38 ms** (Forward classification pass)
- **Feature Robustness Drop**: **2.22 pts** under Gaussian feature jitter
- **Unit Test Coverage**: **67 / 67 passed (100%)**

### Ethical & Responsible Use
NewsGuard is designed as a **human-in-the-loop triage assistant**, not an autonomous censor. Ambiguous claims are safely routed to human fact-checkers under the **Review** band with explainable visual evidence and plain-English audit justifications.
