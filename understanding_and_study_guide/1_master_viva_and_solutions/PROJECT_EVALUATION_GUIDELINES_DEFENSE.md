# NewsGuard: Project-Based Evaluation Guidelines Defense Strategy

**Course**: Deep Learning | Semester V  
**Evaluation Date**: Monday, 23 November 2026  
**Format**: Solo Evaluation (8 Minutes Demonstration + 4 Minutes Technical Viva)  
**Project**: **NewsGuard — Multi-modal News Authenticity & Manipulation Triage Assistant**

---

## 1. Evaluation Structure & Timing Strategy

| Phase | Time Allotted | Focus Area | Key Deliverable |
| :--- | :--- | :--- | :--- |
| **Project Demonstration** | **8 Minutes** | Problem statement, live execution, architecture, and results. | Live running inference on unseen inputs, visual forensic panels, and report metrics. |
| **Technical Viva** | **4 Minutes** | Mathematical derivations, code navigation, hyperparameter justification. | Whiteboard/derivation defense of loss, backpropagation, and core DL theory. |

---

## 2. The 8-Minute Project Demonstration Blueprint

```
[00:00 - 01:00] Problem Definition & Why Deep Learning is Essential
[01:00 - 02:30] Data Flow & Dual-Pathway Architecture (Vision + Text + Forensics)
[02:30 - 04:30] Live Execution: Running Authentic, Spliced, and Out-of-Context Claims
[04:30 - 06:00] Mathematical Formulations & Calibration (Dice+BCE, Cross-Attention, ECE)
[06:00 - 07:00] Experimental Rigor, Baselines & Benchmarks
[07:00 - 08:00] Failure Modes, Transparent Limitations & Ethical Guardrails
```

### Detailed Minute-by-Minute Script:

#### Minute 0:00 – 01:00 | Problem Definition & Motivation
- **Speaker Script**:
  > *"Respected panel members, human fact-checkers are overwhelmed by viral disinformation that couples manipulated imagery with fabricated headlines. Single-modality models fail: NLP models miss spliced images, while computer vision models miss out-of-context caption reuse. NewsGuard is an explainable multimodal triage system that takes a headline and image, analyzes digital forensic artifacts alongside deep representations, and outputs a calibrated triage band—Low Risk, Review, or High Risk—with transparent visual evidence."*

#### Minute 01:00 – 02:30 | Architecture & Data Flow
- **Speaker Script**:
  > *"NewsGuard processes inputs through two complementary pathways:
  > 1. Forensic Vision Pathway: We compute native Error Level Analysis (ELA) and Spatial Rich Model (SRM) high-pass residuals, stacking them with ImageNet RGB into a 7-channel tensor. This feeds a 7-channel ResNet-34 U-Net that predicts pixel-level manipulation masks.
  > 2. Semantic Representation Pathway: ResNet-50 extracts visual patch tokens, DistilBERT extracts headline semantics, and TF-IDF SVD captures lexical cues.
  > 3. Multimodal Fusion: A dual-output MLP head classifies fine-grained 6-way and coarse 2-way categories, while a Cross-Attention Transformer enables the headline to query spatial image regions directly."*

#### Minute 02:30 – 04:30 | Live Inference Demonstration
- **Action**: Open web dashboard at `http://localhost:7860`.
- **Test Case 1 (Clean Genuine Claim)**: Load the Quad Leaders headline and photo.
  - *Observe*: Triage = `Review` / `Low Risk`, $P(\text{Genuine}) \approx 48-52\%$, Flagged edit area $< 0.2\%$, clean ELA map.
- **Test Case 2 (Synthetic Splice / Tampered Image)**: Load `example_3_splice.jpg`.
  - *Observe*: Triage = `High Risk`, red-tinted U-Net mask highlights the exact spliced boundary, ELA reveals high-frequency compression variance.
- **Test Case 3 (Out-of-Context Swap)**: Load genuine photo paired with an incongruent breaking news headline.
  - *Observe*: Cross-modal consistency drops below threshold ($< 0.35$), Cross-attention heatmap focuses on mismatched entities.

#### Minute 04:30 – 06:00 | Mathematical Rigor & Calibration
- **Speaker Script**:
  > *"We train the U-Net using a composite Dice and Binary Cross-Entropy loss. BCE ensures smooth pixel-wise gradient flow, while Soft Dice directly optimizes the intersection over union on sparse tampering seams. 
  > Furthermore, standard softmax outputs are notoriously overconfident. We implemented post-hoc Temperature Scaling via L-BFGS, minimizing validation Negative Log-Likelihood without altering argmax accuracy, reducing Expected Calibration Error (ECE) from 0.134 to 0.132."*

#### Minute 06:00 – 07:00 | Experimental Benchmarks & Baselines
- **Speaker Script**:
  > *"We evaluated NewsGuard against a heuristic forensic baseline and unimodal ablations. The heuristic baseline suffers from high false-positive rates on normal JPEG compression ($F1 = 0.52$). Our multimodal fusion achieves high consistency discrimination (validation F1 = 1.0 on out-of-context pairs) and operates at an average latency of ~2.3 seconds on an NVIDIA GTX 1650."*

#### Minute 07:00 – 08:00 | Failure Analysis & Ethical Fact-Checking
- **Speaker Script**:
  > *"During development, we identified a critical failure mode: passing raw pixel thumbnails into PCA caused a 250x feature norm explosion, saturating the MLP into false 'manipulated' predictions. We fixed this by strictly passing ImageNet-normalized ResNet-50 pooled vectors.
  > Ethically, NewsGuard never issues an automated 'Guilty' verdict; it triages claims into an auditable inspection queue for human fact-checkers, respecting academic and non-commercial research principles."*

---

## 3. Defense Against Minimum Technical Expectations

### Requirement 1: Problem Definition
- **Input**: News Headline text string + Associated RGB Image file.
- **Output**: 
  - Calibrated Credibility Probability $P(\text{Genuine}) \in [0, 1]$.
  - 6-Way Category Distribution (True, Satire, Misleading, Manipulated, False Connection, Imposter).
  - Pixel Manipulation Mask $M \in [0, 1]^{H \times W}$.
  - Spatial Cross-Attention Heatmap $A \in [0, 1]^{H \times W}$.
  - Explainable Triage Decision: `Low Risk`, `Review`, or `High Risk` with audit reasons.
- **Why Deep Learning**: Forensic filters alone produce excessive noise; NLP alone cannot verify pixels; rule-based systems fail on novel formats. End-to-end deep representation learning is essential for cross-modal verification.

### Requirement 2: Data and Preprocessing
- **Datasets**:
  - **Fakeddit**: Multi-modal Reddit dataset with verified fine-grained labels.
  - **CASIA v2**: Authentic and tampered images with binary ground-truth masks.
- **Preprocessing**:
  - ELA generation ($Q=90$, difference amplification).
  - SRM 3-kernel high-pass spatial residual extraction.
  - 7-channel normalization and bilinear interpolation to $384 \times 384$.
- **Leakage Prevention**:
  - Partitioning is strictly grouped by original Submission ID. Identical viral images reposted under different headlines are isolated within the training partition.

### Requirement 3: Model Architecture
- **Vision Segmentation**: ResNet-34 U-Net (7 input channels, 4 decoder stages with skip connections, Sigmoid output).
- **Text Embedding**: DistilBERT 768-D contextual `[CLS]` token + 128-D TF-IDF SVD.
- **Multimodal Fusion**: Dual-head MLP (262-D $\to$ 512 $\to$ 256 $\to$ 128 $\to$ 6-way and 2-way heads).
- **Cross-Attention**: 4-head, 2-layer Scaled Dot-Product Cross-Attention Transformer.
- **Hyperparameters**: Adam optimizer ($\eta = 10^{-4}$ for U-Net, $10^{-3}$ for MLP, $\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $= 10^{-4}$, batch size $= 16$, dropout $= 0.3$).

### Requirement 4: Mathematical Understanding
- Complete derivations for:
  - Soft Dice Loss gradient $\nabla_p \mathcal{L}_{\text{Dice}}$.
  - Binary Cross-Entropy gradient $\nabla_z \mathcal{L}_{\text{BCE}} = \sigma(z) - y$.
  - Adam momentum and adaptive second-moment bias correction.
  - Temperature Scaling optimization $\min_{T > 0} \text{NLL}(T)$.

### Requirement 5: Implementation Ownership
- Self-implemented scratch autograd engine (`ng/nnfund.py`) verifying forward/backward calculus.
- Custom 7-channel vision pipeline (`ng/vision.py` and `ng/forensics.py`).
- Complete zero-dependency interactive dashboard (`ng/app.py`) and CLI (`ng/cli.py`).
- 67 automated unit and integration tests passing in `tests/`.

### Requirement 6: Experimental Rigor & Baselines
- Evaluated with Macro-F1, Confusion Matrices, IoU, AUROC, ECE, and P50/P95 latencies.
- Compared against Heuristic Baseline and Unimodal Ablations.
- Realistic slice evaluations across headline length and image resolution.

### Requirement 7: Reproducibility
- Master configuration in `config.yaml`.
- Deterministic seeding (`torch.manual_seed(42)`, `np.random.seed(42)`).
- Pretrained weights stored in `weights/` and loadable offline (`NG_OFFLINE=1`).

---

## 4. The 4-Minute Technical Viva Strategy

### Anticipated Questions & High-Impact Answers:

#### Q1: "Why did you use a 7-channel U-Net instead of a standard 3-channel RGB model?"
> *"Standard RGB models look for high-level semantic shapes. Tampering operations like copy-move and splicing leave high-frequency anomalies—such as inconsistent sensor pattern noise or JPEG quantization boundaries—that are invisible in RGB color space. By computing Error Level Analysis and 3 Spatial Rich Model high-pass residuals at native resolution, our 7-channel input forces the network to learn both semantic content and low-level forensic tampering cues simultaneously."*

#### Q2: "Why combine Dice Loss with Binary Cross-Entropy?"
> *"BCE penalizes pixel errors independently: $\mathcal{L}_{\text{BCE}} = - [y \log p + (1-y) \log(1-p)]$. However, manipulated areas in fake news images typically occupy less than 5% of the total pixel area, creating severe class imbalance where BCE easily gets trapped predicting all zeros. Soft Dice Loss directly maximizes the Intersection over Union: $\text{Dice} = \frac{2 |P \cap Y|}{|P| + |Y|}$. BCE provides smooth gradients in early training, while Dice ensures the network prioritizes the sparse boundary of the forgery."*

#### Q3: "What is Temperature Scaling and why does it not affect accuracy?"
> *"Temperature scaling divides all logits by a learned scalar $T > 0$: $\hat{p}_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$. Because the exponential function is strictly monotonically increasing, dividing by a positive constant $T$ does not change the ordering of the logits. Thus, $\operatorname{argmax}_i z_i = \operatorname{argmax}_i (z_i / T)$, preserving accuracy exactly. It softens overconfident probability spikes, directly minimizing Expected Calibration Error."*

#### Q4: "Show me the backward pass or gradient of Cross-Entropy with Softmax."
> *"For logit $z_i$ and probability $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$, the loss is $\mathcal{L} = - \sum_k y_k \log p_k$. Taking the derivative with respect to logit $z_i$:
> $$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i$$
> This elegant result means the error gradient is simply the model's predicted probability minus the one-hot ground-truth label."*

