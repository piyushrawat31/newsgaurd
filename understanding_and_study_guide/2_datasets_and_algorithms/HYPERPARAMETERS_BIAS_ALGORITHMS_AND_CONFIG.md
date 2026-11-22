# NewsGuard: Hyperparameters, Bias, Algorithms & Model Configurations Guide

---

## Executive Summary

This guide provides an exhaustive mathematical and architectural reference for the NewsGuard deep learning system. It answers:
1. **Hyperparameters**: Exact values for learning rates, batch sizes, weight decay, epochs, and dropout across every model, with empirical selection rationales.
2. **Bias**: Mathematical parameter bias ($b \in \mathbb{R}^d$), structural inductive bias (CNN translation invariance, transformer relational attention), and sociological/dataset bias mitigation via inverse-frequency class weighting.
3. **Batch Size Strategy**: The trade-offs of gradient noise, GPU memory allocation, and generalization dynamics across tabular, sequence, and visual segmentation workloads.
4. **Algorithms & Loss Formulations**: Exact equations for Momentum SGD, AdamW, L-BFGS temperature calibration, Dual Multi-Task Cross-Entropy, Dice+BCE, and VAE ELBO.
5. **Model Configurations & Data Flow**: Exact layer dimensions, activation functions, tensor transformations, and end-to-end data pipelines from `cached_features.npz` to final triage verdicts.

---

## 1. Master Hyperparameter Specification & Empirical Rationale

| Model Architecture | Parameter | Value | Selection & Empirical Rationale |
| :--- | :--- | :---: | :--- |
| **NumPy Baseline MLP** | Learning Rate ($\eta$) | $1.0 \times 10^{-2}$ | Higher initial rate required for vanilla Momentum SGD to traverse flat saddle points in 262-D space. |
| | Momentum ($\beta$) | $0.90$ | Exponentially smoothes gradient oscillations across mini-batches, accelerating valley descent. |
| | Weight Decay ($\lambda$) | $1.0 \times 10^{-4}$ | $L_2$ regularization preventing weight explosion without suppressing linear discriminability. |
| | Epochs ($E$) | $20$ | Convergence reached at epoch 14; 20 epochs ensures full stabilization with zero overfitting. |
| | Batch Size ($B$) | $16$ | Delivers 105 gradient updates per epoch on 1,680 train samples, optimizing stochastic gradient noise. |
| **PyTorch Dual-Head MLP** | Learning Rate ($\eta$) | $1.0 \times 10^{-3}$ | Standard AdamW rate; adaptive second-moment estimation scales coordinate-wise learning steps safely. |
| | Weight Decay ($\lambda$) | $1.0 \times 10^{-4}$ | Decoupled weight decay penalizes large weights directly without interfering with gradient moments. |
| | Dropout ($p$) | $0.35$ | Injected after hidden layers (512, 256, 128); prevents co-adaptation of features on tabular projections. |
| | Epochs ($E$) | $25$ | Cosine Annealing learning rate scheduler decays learning rate smoothly over 25 epochs. |
| | Batch Size ($B$) | $32$ | High gradient frequency balances training speed and gradient variance across 8,160 fold train samples (255 updates/epoch). |
| | Cross-Validation ($K$) | $5$ Folds | Stratified 5-Fold CV partitions 10,200 dev samples into 5 balanced folds (8,160 train / 2,040 val) strictly preserving 1,800 held-out test samples. |
| | Feature Jittering ($\sigma$) | $0.015$ | Gaussian feature perturbation added during training to prevent memorization of proper nouns. |
| | Ensemble Aggregation | Soft Voting | Averages softmax probabilities across all 5 fold heads: $\bar{P}(y=c \mid x) = \frac{1}{5}\sum_{k=0}^4 P_k(y=c \mid x)$. |
| **ConsistencyHead** | Learning Rate ($\eta$) | $1.0 \times 10^{-3}$ | Optimal for 256-D linear projection layers mapping ResNet (2048) and DistilBERT (768) embeddings. |
| | Metric Dimension ($d$) | $256$ | Compact shared embedding bottleneck balancing cross-modal expressiveness and dot-product stability. |
| | Epochs ($E$) | $15$ | Fast convergence on 1,680 contrastive pairs; validation Macro-F1 reaches 74.7% by epoch 11. |
| | Batch Size ($B$) | $16$ | Provides 105 positive/negative contrastive updates per epoch. |
| **CrossFusion Transformer** | Learning Rate ($\eta$) | $1.0 \times 10^{-4}$ | Lower learning rate prevents destructive updates to multi-head cross-attention projections ($W_Q, W_K, W_V$). |
| | Attention Heads ($H$) | $4$ | Allows 4 parallel representation subspaces ($d_k = 64$) for diverse multimodal alignments. |
| | Transformer Layers ($L$) | $2$ | Sufficient relational depth without inducing gradient vanishing on moderate dataset scales. |
| | Epochs ($E$) | $15$ | Stabilizes cross-attention weights smoothly across 1,680 train samples. |
| | Batch Size ($B$) | $16$ | Balances GPU memory consumption with stable attention softmax gradients. |
| **7-Channel U-Net** | Learning Rate ($\eta$) | $1.0 \times 10^{-3}$ | Cosine Annealing learning rate schedule ($T_{\max} = E$) decays learning rate to $10^{-5}$ at final step. |
| | Image Resolution | $384 \times 384$ | Retains high-frequency ELA and SRM compression artifacts lost under aggressive downsampling. |
| | Batch Size ($B$) | $4$ | Maximum batch capacity for $384 \times 384 \times 7$ tensors fitting comfortably inside 4 GB VRAM. |
| | Loss Function | Dice + BCE | Balanced combination ($1.0 \cdot \text{BCE} + 1.0 \cdot \text{Dice}$) overcoming foreground pixel sparsity. |
| **Calibration (Post-Hoc)** | Temperature ($T$) | $1.14$ | Fitted via L-BFGS on validation logits; scales overconfident softmax distributions to match true accuracy. |

---

## 2. Bias: Mathematical, Structural & Algorithmic Mitigations

### 2.1 Mathematical Parameter Bias ($b \in \mathbb{R}^d$)
In every fully connected layer:
$$\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$$
* **Initialization**: Weight matrices $\mathbf{W} \sim \mathcal{N}\left(0, \sqrt{\frac{2}{d_{\text{in}}}}\right)$ (Kaiming / He normal), while bias vectors $\mathbf{b} = \mathbf{0}$.
* **Gradient Update**: $\frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$, allowing the affine hyperplane to shift freely away from the origin without requiring zero-centered input features.

### 2.2 Structural Inductive Biases
Different deep learning architectures enforce distinct inductive priors:
1. **ResNet-50 (Convolutional Prior)**: Enforces **spatial locality** and **translation equivariance** ($f(g(x)) = g(f(x))$). Pixel neighborhoods are assumed to share local statistics regardless of spatial coordinates.
2. **DistilBERT (Sequence Prior)**: Enforces **contextual permutation sensitivity** through positional encodings, allowing bidirectional attention across all token pairs without locality limits.
3. **CrossFusion (Relational Prior)**: Enforces that visual regions are interpreted strictly conditioned on the textual query headline:
   $$\text{Attention}(\mathbf{Q}_{\text{text}}, \mathbf{K}_{\text{image}}, \mathbf{V}_{\text{image}}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$
4. **7-Channel U-Net (Hierarchical Scale Prior)**: Uses encoder-decoder skip connections to combine fine-grained localized edge residuals (SRM/ELA) with global semantic context.

### 2.3 Dataset & Class Bias Mitigation via Inverse-Frequency Weighting
Raw media intelligence datasets suffer from natural skew toward pristine news. NewsGuard mitigates class bias through **Balanced Inverse-Frequency Weighting**:

$$w_c = \frac{N}{C \cdot N_c}, \quad \bar{w}_c = \frac{w_c}{\frac{1}{C}\sum_{j=0}^{C-1} w_j}$$

Where $N$ is total training samples ($1,680$), $C = 6$ classes, and $N_c = 280$ samples per class in our balanced dataset ($w_c = 1.0$). In imbalanced ablation runs, the loss function scales dynamically:

$$\mathcal{L}_{\text{balanced}} = -\frac{1}{B} \sum_{i=1}^B w_{y_i} \log p(y_i \mid \mathbf{x}_i)$$

---

## 3. Batch Size Strategy & Memory Dynamics

| Modality & Stage | Batch Size ($B$) | Tensor Memory per Batch | Hardware Allocation | Optimization Dynamic |
| :--- | :---: | :---: | :--- | :--- |
| **Tabular Embeddings (262-D)** | **16** | $\approx 32\text{ KB}$ | CPU / GPU Shared | Moderate stochastic noise prevents sharp-minima entrapment (Keskar et al., 2016). |
| **Consistency Pairs (2048+768)** | **16** | $\approx 360\text{ KB}$ | NVIDIA GTX 1650 (4 GB) | Sufficient negative contrastive variety per gradient step. |
| **Cross-Attention Patches** | **16** | $\approx 12.8\text{ MB}$ | NVIDIA GTX 1650 (4 GB) | Keeps cross-attention $(B, H, S, S)$ matrix below 15 MB in VRAM. |
| **U-Net Segmentation (7-Channel)** | **4** | $\approx 66.4\text{ MB}$ | NVIDIA GTX 1650 (4 GB) | 4 tensors of $(4, 7, 384, 384)$ in float32 fit safely within 4 GB VRAM with activations. |
| **DistilBERT Tokenizer Extraction** | **32** | $\approx 24.5\text{ MB}$ | NVIDIA GTX 1650 (4 GB) | Maximizes tensor core throughput during offline precomputation. |

---

## 4. Optimization Algorithms & Loss Formulations

### 4.1 Momentum Stochastic Gradient Descent (NumPy Baseline)
Velocity vector $\mathbf{v}_t$ tracks past gradient directions with momentum decay $\beta = 0.90$:
$$\mathbf{v}_{t+1} = \beta \mathbf{v}_t + \nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}_t) + \lambda \mathbf{w}_t$$
$$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \mathbf{v}_{t+1}$$

### 4.2 Decoupled Weight Decay AdamW (PyTorch Heads)
Maintains first moment $\mathbf{m}_t$ and uncentered second moment $\mathbf{v}_t$:
$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$$
$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
$$\mathbf{w}_t = \mathbf{w}_{t-1} - \eta_t \left( \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda \mathbf{w}_{t-1} \right)$$
*Hyperparameters*: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\lambda = 10^{-4}$.

### 4.3 Multi-Task Dual Cross-Entropy Loss
The PyTorch MLPHead optimizes fine-grained authenticity and coarse binary credibility simultaneously:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{6-way}} + 0.5 \cdot \mathcal{L}_{\text{2-way}}$$
$$\mathcal{L}_{\text{6-way}} = -\sum_{c=0}^5 w_c \, y_c \log p_c, \quad \mathcal{L}_{\text{2-way}} = -\sum_{k=0}^1 w_k \, y_k \log p_k$$

### 4.4 U-Net Dice + Binary Cross-Entropy Loss
Visual forgery regions represent small foreground pixel areas ($2\% - 20\%$). Vanilla BCE suffers from severe class imbalance. NewsGuard fuses BCE with Dice loss:
$$\mathcal{L}_{\text{DiceBCE}} = \mathcal{L}_{\text{BCE}}(P, G) + \mathcal{L}_{\text{Dice}}(P, G)$$
$$\mathcal{L}_{\text{Dice}}(P, G) = 1 - \frac{2 \sum_{i,j} P_{ij} G_{ij} + \epsilon}{\sum_{i,j} P_{ij} + \sum_{i,j} G_{ij} + \epsilon}$$

### 4.5 Post-Hoc Temperature Scaling (L-BFGS)
To guarantee calibrated confidence estimates, raw logits $\mathbf{z}$ are divided by scalar $T > 0$:
$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
$T$ is optimized on the validation set via L-BFGS to minimize negative log-likelihood:
$$T^* = \arg\min_T -\sum_{k=1}^{N_{\text{val}}} \log \left( \text{softmax}\left(\frac{\mathbf{z}_k}{T}\right)_{y_k} \right)$$
*Empirical Result*: NewsGuard achieves $T = 1.14$, reducing Expected Calibration Error (ECE) from **6.15% to 4.39%**.

---

## 5. Model Configurations & End-to-End Tensor Data Flow

```
Raw Cache: [vecs (2048), patches (49x2048), text_cls (768), text_tfidf (128), image_pca (128), stats (6)]
                               │
            ┌──────────────────┼──────────────────┬──────────────────┐
            ▼                  ▼                  ▼                  ▼
      [NumPy MLP]        [PyTorch MLP]     [ConsistencyHead]   [CrossFusion]
      (262-D Vector)     (262-D Vector)     (2048-D + 768-D)    (768 & 49x2048)
            │                  │                  │                  │
         FC(256)            FC(512)            Proj(256)           Proj(256)
         ReLU/Drop          ReLU/Drop             │               4-Head Attn
         FC(128)            FC(256)          Dot Product          FeedForward
         ReLU/Drop          ReLU/Drop             │                  │
         FC(64)             FC(128)          Cosine Sim           LayerNorm
         Linear(6)       Dual[Lin(6),Lin(2)]  Linear(2)           Linear(6)
            │                  │                  │                  │
            ▼                  ▼                  ▼                  ▼
       Logits (6)         Logits (6 & 2)      Logits (2)         Logits (6)
```

### Layer Dimensions Summary Table

| Stage | NumPy MLP (`baseline_numpy.npz`) | PyTorch MLP 5-Fold (`head_mlp_fold0..4.pt`) | ConsistencyHead (`head_consistency.pt`) | CrossFusion (`head_cross.pt`) |
| :--- | :--- | :--- | :--- | :--- |
| **Input Layer** | $262$ features | $262$ features | Img: $2048$, Txt: $768$ | Txt: $768$, Img: $49 \times 2048$ |
| **Hidden Block 1** | Linear(262, 256) + ReLU + Drop(0.3) | Linear(262, 512) + ReLU + Drop(0.35) | Linear(2048, 256) & Linear(768, 256) | MultiheadAttn($d=256$, heads=4) |
| **Hidden Block 2** | Linear(256, 128) + ReLU + Drop(0.3) | Linear(512, 256) + ReLU + Drop(0.35) | LayerNorm(256) | Dropout(0.1) + LayerNorm(256) |
| **Hidden Block 3** | Linear(128, 64) + ReLU | Linear(256, 128) + ReLU + Drop(0.35) | Cosine Sim + Concat | Linear(256, 512) + ReLU + Linear(512, 256) |
| **Output Layer** | Linear(64, 6) | Head 1: Linear(128, 6)<br/>Head 2: Linear(128, 2) | Linear(514, 2) | Head 1: Linear(256, 6)<br/>Head 2: Linear(256, 2) |
| **Macro-F1 (OOF/Val)** | **43.63%** | **60.53% (5-Fold Ensemble OOF)** | **74.72%** | **52.43%** |
| **Forward Latency**| **0.27 ms** | **1.03 ms** (single) / **4.8 ms** (5-fold) | **2.21 ms** | **4.29 ms** |
