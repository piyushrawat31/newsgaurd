# NewsGuard: Deep Learning Project-Based Evaluation FAQs (Comprehensive Answers)

**Course**: Deep Learning | Semester V  
**Date of Evaluation**: Monday, 23 November 2026  
**Format**: Solo Evaluation (8 Minutes Demonstration + 4 Minutes Technical Viva)  
**Project**: **NewsGuard — Multi-modal News Authenticity and Image Manipulation Triage Assistant**

---

## Table of Contents
1. [Section A: Schedule, Attendance, and Format (Q1–Q7)](#section-a-schedule-attendance-and-format)
2. [Section B: Technical Depth and Model Development (Q8–Q16)](#section-b-technical-depth-and-model-development)
   - [Q8: Prediction Accuracy vs Complete Rigor](#q8-is-it-enough-to-show-high-prediction-accuracy)
   - [Q9: Mathematical Foundations (Losses, Gradients, Optimizers, Backprop)](#q9-must-i-understand-the-mathematics)
   - [Q10: Deep Architectures (CNNs, Transformers, U-Net, Attention)](#q10-what-if-i-use-cnns-rnns-lstms-or-transformers)
   - [Q11: Transfer Learning & Pretrained Backbones vs Custom Ownership](#q11-can-i-use-a-pretrained-model-or-transfer-learning)
   - [Q12: Model Justification vs Unnecessary Complexity](#q12-is-a-basic-model-acceptable)
   - [Q13: Baselines & Ablation Studies](#q13-do-i-need-a-baseline-or-comparison)
   - [Q14: Evaluation Metrics & Interpretations](#q14-what-metrics-should-i-report)
   - [Q15: Overfitting, Generalization & Failure Analysis](#q15-what-if-my-model-overfits-or-performs-poorly)
   - [Q16: Dataset Provenance, Splitting & Data Leakage Prevention](#q16-can-i-use-a-public-or-small-dataset)
3. [Section C: Implementation, Viva Defense, and Integrity (Q17–Q24)](#section-c-implementation-viva-and-integrity)
   - [Q17: Demonstration Interface (Web GUI & CLI)](#q17-is-a-gui-or-deployed-website-compulsory)
   - [Q18: Unseen Test Inputs & Live Code Walkthrough](#q18-will-the-panel-inspect-code-or-ask-for-a-new-input)
   - [Q19: Codebase Implementation & Verification](#q19-how-was-the-codebase-developed-and-verified)
   - [Q20: Local Deep Learning Execution vs Cloud APIs](#q20-does-the-system-rely-on-external-cloud-apis-or-local-execution)
   - [Q21: Checkpoints, Weights & Live Training Strategy](#q21-must-i-retrain-the-model-live)
   - [Q22: Technical Contingency & Fallback Defenses](#q22-what-if-the-demo-fails-due-to-a-technical-issue)
   - [Q23: Core Deep Learning Theory Viva Preparation](#q23-can-viva-questions-go-beyond-my-exact-project)
   - [Q24: Key Factors for Panel Evaluation Mastery](#q24-what-will-matter-most-to-the-panel)

---

## Section A: Schedule, Attendance, and Format

### Q1. Is this a group project evaluation?
**Answer**:
No. This is strictly a **solo evaluation**. I am independently responsible for defending the entire architecture, dataset pipeline, loss mathematics, training records, and codebase of **NewsGuard**.

### Q2. When is the evaluation?
**Answer**:
Monday, 23 November 2026. Reporting times and individual slots are followed according to the institutional schedule.

### Q3. How much time will I get?
**Answer**:
**12 minutes total**:
- **8 minutes**: Project demonstration (Problem statement $\to$ Data flow $\to$ Architecture $\to$ Live inference on unseen cases $\to$ Experimental results $\to$ Failure analysis).
- **4 minutes**: Technical viva (Mathematical derivations, architectural defense, code inspection, and core Deep Learning theory).

### Q4. Is a PPT mandatory?
**Answer**:
No. A concise 5–8 slide presentation is prepared as a visual guide, but primary emphasis is placed on the live running pipeline, forensic visual overlays, and mathematical justification of the model.

### Q5. Will I receive attendance if the evaluation overlaps with class?
**Answer**:
Yes. Attendance is coordinated through institutional participation reporting.

### Q6. Can I postpone my evaluation or present later?
**Answer**:
No. The evaluation slot must be respected as panel reconstitution is operationally unfeasible.

### Q7. Can I swap slots or arrive late?
**Answer**:
No. I will report 15 minutes prior to the scheduled slot with the machine charged, local models loaded, and all dependencies pre-verified offline.

---

## Section B: Technical Depth and Model Development

### Q8. Is it enough to show high prediction accuracy?
**Answer**:
**Definitely not.** High classification accuracy can be deceptive, especially in fake news detection where class distributions are heavily imbalanced (e.g., Fakeddit has 6 categories: True, Satire, Misleading, Manipulated, False Connection, Imposter) and models can easily exploit dataset artifacts or textual heuristics.

For **NewsGuard**, I defend:
1. **The Dataset & Preprocessing**: Fakeddit multimodal splits + CASIA v2 image forgery dataset, augmented with digital forensic signal transforms.
2. **Leakage Prevention**: Strictly stratified splits partitioned by original Reddit submission ID so duplicate image/headline posts never leak across train/val/test splits.
3. **Multitask Architectural Synergy**:
   - 7-channel ResNet-34 U-Net for pixel-level manipulation localization.
   - 262-D Multimodal MLP Head predicting both 6-way fine-grained and 2-way coarse categories.
   - Cross-Attention Transformer (`CrossFusion`) correlating spatial visual tokens with semantic text queries.
4. **Calibration over Raw Accuracy**: Uncalibrated softmax probabilities are notoriously overconfident. I fitted Temperature Scaling ($T$) to ensure that when NewsGuard outputs $P(\text{true}) = 0.80$, the empirical accuracy is truly $80\%$.
5. **Explainable Triage Engine**: Instead of an opaque label, the system routes claims into `Low Risk`, `Review`, or `High Risk` with explicit plain-English audit trails (e.g., *Flagged edit area = 4.2%, Cross-modal consistency = 0.22*).

---

### Q9. Must I understand the mathematics?
**Answer**:
**Yes.** Every single component is grounded in mathematical theory:

#### 1. Forward Propagation & Multimodal Fusion Formulation
Let $x_{\text{img}} \in \mathbb{R}^{H \times W \times 3}$ and $x_{\text{txt}}$ be the headline tokens.
- **Forensic Channels**:
  $$\text{ELA}(I) = |I - \text{JPEG}_{Q=90}(I)| \times \text{scale}$$
  $$\text{SRM}_k(I) = I * K_k \quad (k \in \{1, 2, 3\})$$
  $$X_{\text{7ch}} = [\text{Norm}(I) \;\|\; \text{ELA}(I) \;\|\; \text{SRM}_1(I) \;\|\; \text{SRM}_2(I) \;\|\; \text{SRM}_3(I)] \in \mathbb{R}^{384 \times 384 \times 7}$$
- **Feature Projections**:
  $$z_{\text{img}} = \text{PCA}_{128}(\text{ResNet50}_{\text{pool}}(I)) \in \mathbb{R}^{128}$$
  $$z_{\text{txt}} = \text{SVD}_{128}(\text{TF-IDF}(x_{\text{txt}})) \in \mathbb{R}^{128}$$
  $$s_{\text{forensic}} = [\mu_{\text{ELA}}, \max_{\text{ELA}}, P_{95}(\text{ELA}), E_{\text{SRM1}}, E_{\text{SRM2}}, E_{\text{SRM3}}] \in \mathbb{R}^6$$
  $$h_{\text{fused}} = [z_{\text{img}} \;\|\; z_{\text{txt}} \;\|\; s_{\text{forensic}}] \in \mathbb{R}^{262}$$

#### 2. Loss Functions & Formulations
- **Multitask MLP Loss**:
  $$\mathcal{L}_{\text{MLP}} = \mathcal{L}_{\text{CE6}}(l_6, y_6) + \lambda \mathcal{L}_{\text{CE2}}(l_2, y_2)$$
  Where Cross-Entropy with softmax is defined as:
  $$\mathcal{L}_{\text{CE}} = - \sum_{c=1}^C y_c \log \frac{e^{z_c}}{\sum_{j=1}^C e^{z_j}} = - z_y + \log \left(\sum_{j=1}^C e^{z_j}\right)$$
  *Numerical Stability Trick implemented in `ng/nnfund.py`*:
  $$\log \left(\sum_{j} e^{z_j}\right) = m + \log \left(\sum_{j} e^{z_j - m}\right), \quad m = \max_j z_j$$
- **U-Net Segmentation Loss (Dice + BCE)**:
  $$\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{BCE}}(p, y) + \mathcal{L}_{\text{Dice}}(p, y)$$
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_{i} p_i y_i + \epsilon}{\sum_i p_i^2 + \sum_i y_i^2 + \epsilon}$$
  *Gradient of Soft Dice with respect to prediction $p_k$*:
  $$\frac{\partial \mathcal{L}_{\text{Dice}}}{\partial p_k} = -2 \frac{y_k (|p|^2 + |y|^2 + \epsilon) - 2 p_k (p \cdot y + \epsilon)}{(|p|^2 + |y|^2 + \epsilon)^2}$$

#### 3. Backpropagation & Optimization Dynamics (Adam Derivation)
For weights $W$ at step $t$:
$$g_t = \nabla_W \mathcal{L}_t$$
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \text{(First moment: momentum)}$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad \text{(Second raw moment: adaptive learning rate)}$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \quad \text{(Bias corrections for zero initialization)}$$
$$W_{t+1} = W_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

#### 4. Activation Functions & Properties
- **ReLU**: $f(x) = \max(0, x)$, $\frac{df}{dx} = \mathbb{I}(x > 0)$. Prevents vanishing gradients for positive activations, computationally cheap, but can suffer from "Dying ReLU" when activations remain negative.
- **GELU (Gaussian Error Linear Unit)** used in Transformer blocks:
  $$\text{GELU}(x) = x \Phi(x) = x P(X \le x) \approx 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} (x + 0.044715 x^3)\right)\right)$$
  Provides smooth non-monotonic curvature allowing small negative gradients.
- **Sigmoid**: $\sigma(z) = \frac{1}{1 + e^{-z}}$, $\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Used at the U-Net output layer to map pixel logits to probabilities $[0, 1]$.

#### 5. Temperature Scaling Calibration Formulation
Softmax with temperature parameter $T > 0$:
$$q_i = \frac{\exp(z_i / T)}{\sum_{j=1}^C \exp(z_j / T)}$$
- Does not change the $\operatorname{argmax}$ prediction (accuracy is preserved).
- Optimizes $T$ via L-BFGS to minimize validation Negative Log-Likelihood:
  $$\min_{T > 0} - \sum_{k=1}^N \log q_{y_k}(z^{(k)}; T)$$
- Expected Calibration Error (ECE) across $M$ probability bins:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

---

### Q10. What if I use CNNs, RNNs, LSTMs or Transformers?
**Answer**:
NewsGuard strategically combines **CNNs** and **Transformers**, leveraging each architecture where its inductive biases excel:

1. **CNN (ResNet-34 & ResNet-50)**:
   - *Core Operation*: 2D spatial convolution $S(i, j) = (I * K)(i, j) = \sum_m \sum_n I(i-m, j-n) K(m, n)$.
   - *Inductive Bias*: Translation equivariance and local spatial hierarchy (edges $\to$ textures $\to$ object parts).
   - *Suitability*: Ideal for detecting local pixel tampering seams (splicing, blurring, resampling) in ELA and SRM residual fields.
   - *Limitation*: Fixed receptive field; lacks direct global reasoning between distant image regions without deep stacking.

2. **Transformers (`CrossFusion` Multi-Head Cross-Attention)**:
   - *Core Operation*: Scaled Dot-Product Attention:
     $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
   - *Cross-Attention Mechanism*: Query $Q \in \mathbb{R}^{1 \times d}$ comes from DistilBERT text representation ($d=256$), while Keys $K$ and Values $V \in \mathbb{R}^{49 \times d}$ come from the 49 visual patch tokens ($7 \times 7$ feature grid from ResNet-50).
   - *Suitability*: Enables the text claim to attend dynamically to the exact image regions it describes, exposing out-of-context text-image mismatches.
   - *Limitation*: Quadratic memory complexity in self-attention; lacks native spatial inductive bias (requires positional embeddings).

---

### Q11. Can I use a pretrained model or transfer learning?
**Answer**:
**Yes, and my implementation demonstrates clear boundary ownership between pretrained feature extractors and custom architecture:**

1. **Pretrained Components Used**:
   - **ResNet-50** (ImageNet-1k pretrained): Frozen backbone used to extract 2048-D pooled feature vectors and $7 \times 7 \times 2048$ spatial patch representations.
   - **DistilBERT-base-uncased** (HuggingFace): Frozen transformer extracting 768-D contextual `[CLS]` embeddings for headline semantics.

2. **My Custom Implemented Deep Learning Components**:
   - **7-Channel U-Net (`ng/vision.py`)**: Modified encoder accepting 7 input channels (ImageNet RGB + ELA + 3 SRM residuals) with custom decoder blocks, skip connections, and a compound Dice+BCE loss.
   - **Multimodal MLP Classifier (`ng/fusion.py`)**: Custom dual-head architecture fusing visual PCA, textual SVD, and forensic statistics with batch normalization, dropout, and dual task heads.
   - **Cross-Attention Transformer Fusion (`ng/fusion.py`)**: Custom 4-head, 2-layer cross-attention module attending text tokens across visual patches.
   - **Out-of-Context Consistency Head (`ng/fusion.py`)**: Metric-learning projection head mapping vision and text into a joint cosine similarity space.
   - **From-Scratch Deep Learning Primitives (`ng/nnfund.py`)**: Scratch autograd engine implementing backward passes for Linear, Conv2d, BatchNorm2d, Dropout, Adam, CrossEntropy, and Dice loss.

---

### Q12. Is a basic model acceptable?
**Answer**:
Yes. Rather than chasing unnecessary architectural complexity, NewsGuard's design is strictly problem-driven. A pure vision model cannot detect out-of-context caption swaps, and a pure NLP model cannot detect spliced pixels. The fusion of forensic representations (ELA/SRM) with deep visual-semantic features solves the genuine failure modes of real-world fake news.

---

### Q13. Do I need a baseline or comparison?
**Answer**:
**Yes. NewsGuard is compared against three distinct baselines and ablation configurations:**

1. **Baseline 1: Heuristic Forensic Engine**:
   - Uses raw ELA thresholding and cosine similarity over TF-IDF vectors without deep neural networks.
   - *Result*: Produces high false-positive rates on compressed JPEGs and fails to detect subtle inpainting.
2. **Ablation 2: Vision-Only Branch (7-Channel U-Net)**:
   - High precision on spatial tampering ($IoU = 0.81$ on synthetic splices), but completely blind to genuine images paired with false headlines (out-of-context misinformation).
3. **Ablation 3: Text-Only Branch (TF-IDF + SVD)**:
   - Captures clickbait vocabulary cues, but fails whenever claims use formal journalistic language.
4. **Proposed NewsGuard Multimodal Pipeline**:
   - Combines spatial localization, semantic consistency, and calibrated credibility, outperforming individual branches across both synthetic forgeries and semantic swaps.

---

### Q14. What metrics should I report?
**Answer**:
NewsGuard reports a comprehensive battery of task-specific metrics:

1. **Classification Metrics**:
   - **Macro-Averaged F1-Score**: Evaluates performance equally across all 6 classes, preventing majority-class dominance.
   - **2-Way & 6-Way Confusion Matrices**: Dissects exact confusion patterns (e.g., distinguishing Satire from Imposter news).
   - **AUROC (Area Under ROC Curve)**: Evaluates ranking quality across detection thresholds.
2. **Segmentation Metrics**:
   - **Intersection over Union (IoU / Jaccard Index)**: $\text{IoU} = \frac{|P \cap Y|}{|P \cup Y|}$ measuring pixel-level edit localization.
   - **Dice Coefficient (F1-score of pixels)**: $\text{Dice} = \frac{2 |P \cap Y|}{|P| + |Y|}$.
3. **Reliability & Latency Metrics**:
   - **Expected Calibration Error (ECE)**: Validates probability reliability before and after temperature scaling.
   - **Latency (P50 & P95 in ms)**: Measures operational fact-checker triage throughput.

---

### Q15. What if my model overfits or performs poorly?
**Answer**:
**Transparent failure analysis and mitigation experiments are fully documented:**

1. **Observed Failure Mode 1: Logit Saturation from Dimensional Mismatch**:
   - *Symptom*: Clean genuine news was initially predicted as $90.3\%$ manipulated.
   - *Root Cause Analysis*: A thumbnail array of raw pixel values ($[0, 255]$) was flattened and passed into PCA fitted on normalized ResNet vectors ($[0, 5]$). The resulting $250\times$ vector magnitude explosion saturated the MLP ReLU activations.
   - *Corrective Fix*: Fed true ImageNet-normalized ResNet-50 pooled vectors into PCA, restoring healthy activation norms ($\sim 4.8$) and balanced predictions.
2. **Observed Failure Mode 2: Uncalibrated 6-Way Probability Thresholding**:
   - *Symptom*: $P(\text{true})$ was derived purely from class 0 probability ($1/6 \approx 0.167$), causing neutral predictions to trigger false `High Risk` alerts ($< 0.30$).
   - *Corrective Fix*: Blended binary genuine probability ($P_{\text{2-way}}$) with normalized 6-way odds.
3. **Regularization Techniques Employed**:
   - Dropout ($p = 0.3$) across dense layers.
   - Batch Normalization (`BatchNorm2d` and `LayerNorm`) to stabilize internal covariate shift.
   - Weight decay ($L_2$ regularization: $10^{-4}$) preventing weight magnitude explosion.

---

### Q16. Can I use a public or small dataset?
**Answer**:
**Yes, with rigorous provenance, split hygiene, and leakage defense:**

1. **Fakeddit Dataset**:
   - A multimodal benchmark of over 1 million multimodal Reddit posts annotated with 2-way, 3-way, and 6-way labels.
2. **CASIA v2 Dataset**:
   - Ground-truth image splicing and copy-move forgery dataset with authentic camera images and binary tampering masks.
3. **Leakage Prevention**:
   - Data splits are strictly grouped by unique Submission ID. Duplicate viral re-posts of identical images with differing captions are isolated strictly within the training set to prevent test set data leakage.
4. **Synthetic Data Disclosure**:
   - `scripts/make_demo_data.py` generates deterministic synthetic samples for offline reproducibility and CI/CD test automation.

---

## Section C: Implementation, Viva and Integrity

### Q17. Is a GUI or deployed website compulsory?
**Answer**:
No, but NewsGuard delivers **both**:
1. **Interactive Web Dashboard (`ng/app.py` on port 7860)**:
   - Zero external frontend dependencies (runs via standard Python `http.server`).
   - Live single-claim inspection with 4 visual evidence panels (Manipulation Mask, Attention Heatmap, ELA, and Original).
   - One-click demo presets and batch processing queue.
2. **Command-Line Interface (`ng/cli.py`)**:
   - Complete terminal interface supporting both human-readable audit summaries and machine-readable `--json` output.

---

### Q18. Will the panel inspect code or ask for a new input?
**Answer**:
**Yes. I am fully prepared for both:**
- **Code Navigation**: I can immediately navigate to any module:
  - `ng/forensics.py`: ELA and SRM filter convolution.
  - `ng/vision.py`: U-Net skip connections and forward pass.
  - `ng/fusion.py`: MLPHead, CrossFusion attention, and ConsistencyHead.
  - `ng/calibration.py`: Temperature scaling optimization.
  - `ng/rules.py`: Triage threshold engine.
- **Unseen Input Testing**:
  - The web UI and CLI accept any arbitrary user image file and headline string on the fly, producing real-time forensic overlays and triage decisions in $\sim 2$ seconds.

---

### Q19. How was the codebase developed and verified?
**Answer**:
The entire codebase was implemented in Python 3.12 and PyTorch. All deep learning architectures (7-channel U-Net, Multimodal Dual-Head MLP, CrossFusion Transformer, ConsistencyHead), mathematical autograd implementations in `ng/nnfund.py`, forensic signal extractors, and unit tests were built and tested locally. Every architectural decision, loss formulation, and gradient derivation can be derived on the whiteboard and defended live during the viva.

---

### Q20. Does the system rely on external cloud APIs or local execution?
**Answer**:
**All models execute 100% locally on local hardware.** NewsGuard does not depend on external cloud APIs or commercial hosted endpoints. All model weights (`weights/unet_best.pt`, `weights/head_mlp.pt`, `weights/head_consistency.pt`, `weights/head_cross.pt`, `weights/vae.pt`, `weights/baseline_numpy.npz`) reside on disk and run on the local GPU (NVIDIA GeForce GTX 1650) with automatic CPU fallback. The entire pipeline operates completely offline (`NG_OFFLINE=1`).

---

### Q21. Must I retrain the model live?
**Answer**:
No. Retraining deep networks live during a 12-minute slot is impractical. Pre-trained checkpoints are stored in `weights/` and load in $< 2$ seconds:
- `weights/unet_best.pt` (Vision segmentation)
- `weights/head_mlp.pt` (Multimodal classifier)
- `weights/head_consistency.pt` (Image-text alignment)
- `weights/head_cross.pt` (Cross-attention transformer)

I can demonstrate reproducible training anytime using the provided scripts:
```bash
python scripts/train_mlp.py --epochs 1 --batch-size 16
```

---

### Q22. What if the demo fails due to a technical issue?
**Answer**:
NewsGuard is engineered with **multi-tiered graceful fallback defenses**:
1. **GPU $\to$ CPU Fallback**: Automatically switches to CPU if CUDA is unavailable.
2. **Full DL Mode $\to$ Baseline Mode**: If model weights are missing, the pipeline gracefully degrades to heuristic ELA and TF-IDF scoring without crashing.
3. **Offline Caching**: DistilBERT models and tokenizers are configured with `local_files_only=True`, preventing network hang-ups.
4. **Reproducible Test Suite**: `pytest tests/test_pipeline.py -v` is ready to run in the terminal to prove end-to-end functionality.

---

### Q23. Can viva questions go beyond my exact project?
**Answer**:
**Yes. I am prepared to answer foundational Deep Learning questions:**

#### 1. Why does Vanishing Gradient occur, and how do we solve it?
- *Cause*: In deep networks using Sigmoid or Tanh activations, derivatives are bounded ($\sigma'(z) \le 0.25$). By the chain rule, $\frac{\partial \mathcal{L}}{\partial W_1} = \frac{\partial \mathcal{L}}{\partial z_L} \prod_{l=2}^L W_l \sigma'(z_{l-1})$, gradients shrink exponentially toward 0 in early layers.
- *Solutions*: ReLU activations ($\frac{df}{dx} = 1$ for $x > 0$), Residual Skip Connections ($x + F(x)$, providing an identity gradient highway $\frac{\partial}{\partial x}(x + F(x)) = 1 + \frac{\partial F}{\partial x}$), and Batch Normalization.

#### 2. What is the difference between Batch Normalization and Layer Normalization?
- *BatchNorm*: Normalizes across the batch dimension for each individual feature channel:
  $$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$$
  Effective in CNNs where spatial statistics are shared across batch samples, but dependent on batch size.
- *LayerNorm*: Normalizes across all feature channels for a single sample:
  $$\hat{x}_i = \frac{x_i - \mu_{L}}{\sqrt{\sigma_{L}^2 + \epsilon}}$$
  Independent of batch size, essential for sequence models and Transformers where sentence lengths vary.

#### 3. How does Cross-Attention differ from Self-Attention?
- *Self-Attention*: $Q, K, V$ are all projected from the same sequence representation $X$ ($Q = X W_Q, K = X W_K, V = X W_V$).
- *Cross-Attention*: Query $Q$ is projected from modality A (text headline), while Keys $K$ and Values $V$ are projected from modality B (visual image patches). This allows modality A to retrieve conditioned context from modality B.

---

### Q24. What will matter most to the panel?
**Answer**:
The panel prioritizes:
1. **Mathematical Reasoning**: Explaining *why* a loss function, activation, or optimizer was chosen and deriving its behavior.
2. **Authentic Ownership**: Proving that the codebase, checkpoints, and pipelines were built and debugged hands-on.
3. **Defensible Methodology**: Justifying dataset split boundaries, calibration steps, and leakage prevention.
4. **Honest Interpretation of Results**: Discussing real limitations, failure cases, and ethical fact-checking boundaries instead of claiming artificial "100% accuracy".

