# CRP-GS Training Loss

Also called: CRP-GS Loss

## Overview
The CRP-GS Training Loss is a composite objective function for optimizing 3D Gaussian Splatting models with explicit bitrate constraints [S1]. It jointly minimizes rendering distortion (SSIM and L1) and the estimated coding cost of anchor features, enabling rate-distortion optimization [S1]. It differs from standard Gaussian Splatting losses by explicitly incorporating an entropy-based rate term and mask regularization to control the number of active anchors, building on the masked entropy framework of [Training Loss Function with Masked Entropy](19080-training-loss-function-with-masked-entropy.md) [S1].

## How it works
The method optimizes the parameters of Gaussian anchors (position, scale, rotation, color, opacity) and a global hash grid [S1]. The loss function balances visual fidelity against the compressed size of the individual features [S1].

**Inputs and Outputs:**
*   **Inputs:** Rendered image $\hat{I}$, ground truth image $I$, set of $N$ Gaussian anchors. Each anchor $i$ has a shared feature $f_s$ (from hash grid), an individual feature $f_i$, a scale vector $l$ (6 components), and an offset vector $o$ ($3K$ components) [S1].
*   **Outputs:** Scalar loss value $\mathcal{L}$ and gradients for all trainable parameters [S1].

**Data Structures:**
*   **Anchor Features:**
    *   $f_i$: Individual feature vector of dimension $D_i$. In the reference implementation, $D_i = 30$ (derived from a 50-D total anchor feature with 40% shared ratio, leaving 60% individual) [S1].
    *   $l$: Scale vector, dimension 6 [S1].
    *   $o$: Offset vector, dimension $3K$ [S1].
*   **Quantization:**
    *   The features are quantized before entropy estimation [S1].
    *   Quantization step for $f_i$: $\Delta_{f} = 1.0$ [S1].
    *   Quantization step for $l$: $\Delta_{l} = 0.001$ [S1].
    *   Quantization step for $o$: $\Delta_{o} = 0.2$ [S1].
    *   Quantized values are denoted with a hat, e.g., $\hat{\mathbf{z}}$ [S1].

**Parameters:**
*   $\lambda_m$: Mask regularization weight. Typical value: $5 \times 10^{-4}$ [S1].
*   $\lambda_e$: Entropy regularization weight. Range: $1 \times 10^{-4}$ to $4 \times 10^{-3}$ [S1].
    *   Low rate (high compression): $\lambda_e = 4 \times 10^{-3}$ [S1].
    *   High rate (high fidelity): $\lambda_e = 1 \times 10^{-4}$ [S1].
*   $N$: Number of Gaussian anchors [S1].
*   $D_i$: Dimensionality of the individual feature $f_i$ [S1].
*   $K$: Parameter related to the offset dimension size ($3K$) [S1].

**Formulas:**
The total loss is defined as [S1]:
$$
\mathcal{L} = \mathcal{L}_{\text{Scaffold}} + \lambda_m \mathcal{L}_m + \lambda_e \frac{\mathcal{L}_{\text{entropy}} + \mathcal{L}_{\text{hash}}}{N(D_i + 6 + 3K)}
$$

1.  **Distortion Term ($\mathcal{L}_{\text{Scaffold}}$):**
    Combines SSIM and L1 fidelity terms with a scaling regularizer, following the Scaffold-GS approach [S1].
2.  **Mask Regularization ($\mathcal{L}_m$):**
    Controls the mass (number) of active Gaussian anchors [S1].
3.  **Entropy Loss ($\mathcal{L}_{\text{entropy}}$):**
    Estimates the bit cost by summing the negative log-likelihoods of the quantized elements [S1]:
    $$
    \mathcal{L}_{\text{entropy}} = \sum_{i=1}^N \sum_{\mathbf{z}_i \in \{\mathbf{f}_i, \mathbf{l}_i, \mathbf{o}_i\}} \sum_{j=1}^{D_{\mathbf{z}}} \left( -\log_2 p(\hat{\mathbf{z}}_{i,j}) \right)
    $$
    Where:
    *   $\mathbf{z}_i$ iterates over the individual feature $\mathbf{f}_i$, scale $\mathbf{l}_i$, and offset $\mathbf{o}_i$ [S1].
    *   $\hat{\mathbf{z}}_{i,j}$ is the $j$-th quantized element of attribute $\mathbf{z}_i$ [S1].
    *   $D_{\mathbf{z}}$ is the dimensionality of the attribute: $D_i$ for $\mathbf{f}_i$, 6 for $\mathbf{l}_i$, and $3K$ for $\mathbf{o}_i$ [S1].
    *   $p(\cdot)$ is the probability density function (PDF) predicted by the entropy model for the quantized value [S1].
4.  **Hash Loss ($\mathcal{L}_{\text{hash}}$):**
    Loss associated with the binary hash grid used to generate the shared feature $f_s$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def crp_gs_training_loss(rendered, target, anchors, hash_grid, lambda_m, lambda_e):
    """
    Computes the CRP-GS training loss.
    """
    N = anchors["N"]
    f_i = anchors["f_i"]
    l = anchors["l"]
    o = anchors["o"]
    D_i = len(f_i[0])
    K = len(o[0]) / 3.0

    # 1. Distortion term: SSIM + L1 + scale regularizer (Scaffold-GS style) [G]
    l_scaffold = compute_scaffold_loss(rendered, target, anchors)

    # 2. Mask regularization: controls anchor mass [S1]
    l_m = sum(anchors["mask"]) / len(anchors["mask"])

    # 3. Entropy loss: sum of negative log-likelihoods over quantized elements [S1]
    f_i_q = [[round(v / 1.0) * 1.0 for v in row] for row in f_i]
    l_q = [[round(v / 0.001) * 0.001 for v in row] for row in l]
    o_q = [[round(v / 0.2) * 0.2 for v in row] for row in o]

    log_p_f = entropy_model(f_i_q)
    log_p_l = entropy_model(l_q)
    log_p_o = entropy_model(o_q)

    l_entropy = -sum(sum(row) for row in log_p_f) - sum(sum(row) for row in log_p_l) - sum(sum(row) for row in log_p_o)

    # 4. Hash loss: associated with binary hash grid [S1]
    # Exact formulation not given in the sources [G].
    l_hash = 0.0

    # 5. Normalization factor [S1]
    norm = N * (D_i + 6 + 3 * K)

    # 6. Total loss [S1]
    loss = l_scaffold + lambda_m * l_m + lambda_e * (l_entropy + l_hash) / norm
    return loss

def compute_scaffold_loss(rendered, target, anchors):
    # L1 loss
    h, w, c = len(rendered), len(rendered[0]), 3
    l1 = sum(abs(rendered[y][x][k] - target[y][x][k]) for y in range(h) for x in range(w) for k in range(c)) / (h * w * c)
    # SSIM and scale regularizer follow standard implementations [G]
    return l1 + 0.0
```

**Edge Cases and Pitfalls:**
*   **Quantization Precision:** The quantization steps are small for scale ($0.001$) and large for individual features ($1.0$) [S1].
*   **Normalization:** The denominator $N(D_i + 6 + 3K)$ must be computed correctly. If $N=0$ (no anchors), division by zero occurs [G].
*   **Entropy Model Accuracy:** The loss relies on accurate probability predictions $p(\hat{\mathbf{z}}_{i,j})$ [S1].
*   **Hash Grid Integration:** The shared feature $f_s$ is not entropy-coded directly but influences the individual features [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The loss computation involves summing over all $N$ anchors and their feature dimensions, with entropy model inference scaling with $N \times (D_i + 6 + 3K)$ [G].
*   **Memory Complexity:** Not given in the sources. Requires storing gradients for all anchor parameters and the hash grid [G].
*   **Performance:** The method allows trading off between bitrate and reconstruction quality via $\lambda_e$. Low $\lambda_e$ ($10^{-4}$) yields high fidelity but higher bitrate; high $\lambda_e$ ($4 \times 10^{-3}$) yields lower bitrate but reduced fidelity [S1].
*   **Strengths:** Explicit rate control, efficient feature encoding via cross-representation priors, joint optimization of geometry and compression [S1].
*   **Limitations:** Requires a trained entropy model. Sensitive to hyperparameter $\lambda_e$. Computationally more expensive than standard Gaussian Splatting due to entropy estimation [G].

## Background
The CRP-GS Training Loss was introduced in the paper "Compressing 3D Gaussian Splatting via Cross-Representation Priors" [S1]. It extends the Gaussian Splatting framework by integrating a compression module that uses a global hash grid for shared features and entropy coding for individual features [S1]. The method aims to reduce the storage and transmission costs of 3D Gaussian Splatting models while maintaining high visual quality [S1]. It builds on the Scaffold-GS regularization techniques and the masked entropy framework [S1].

## Sources
[S1] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26
