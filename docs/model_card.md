# Model Card: NewsGuard Architecture & Subsystems

## Model Summary
NewsGuard is a multi-modal triage assistant combining forensic image processing, deep vision features, semantic text representations, and cross-modal attention mechanisms.

### Core Modules
1. **Visual Backbone**: Torchvision ResNet-50 (frozen, ImageNet weights) producing 2048-D pooled feature and 7x7x2048 patch tokens.
2. **Forensic Feature Extractor**: Error Level Analysis (ELA, JPEG quality 90) + 3 Spatial Rich Model (SRM) high-pass filter residuals + 6 statistical scalars.
3. **Manipulation Segmentation Model**: 7-channel input U-Net (ResNet-34 backbone) producing 384x384 pixel-level edit probability heatmaps.
4. **Text Representation**: DistilBERT fine-tuned on headline text (768-D `[CLS]` token) alongside a TF-IDF + Truncated SVD (128-D) baseline.
5. **Multimodal Fusion**: Cross-attention transformer (single-query attention pooling block: headline vector queries 49 image patch tokens).
6. **Credibility & Consistency Heads**: MLPs predicting 2-way / 6-way credibility and image-text context matching.
7. **Calibrator**: Validation-fitted temperature scaling.
