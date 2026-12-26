# Training Loss Function with Masked Entropy
Also called: FCGS Loss
## Overview
This method defines the training objective for compressible 3D Gaussian Splatting, balancing image reconstruction fidelity against the bit consumption of encoded Gaussian attributes [S1, unofficial]. It distinguishes itself by integrating a binary mask $m$ directly into the bit-cost calculation, allowing gradients to backpropagate through both the Masked Entropy Module (MEM) path and the direct quantization path simultaneously [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered image $\hat{I}$, ground truth image $I$, set of $N_g$ Gaussians, geometry attributes $f^{geo}$, color attributes $f^{col}$, binary mask $m$ (same dimension as color attributes), and hyperparameter $\lambda_g$ [S1, unofficial].
*   **Outputs:** Scalar loss value $L$ [S1, unofficial].

**Data Structures:**
*   $N_g$: Integer count of Gaussians [S1, unofficial].
*   $f^{gau}$: Attribute vector of dimension 56 (geometry + color) [S1, unofficial].
*   $m_i$: Binary scalar (0 or 1) for Gaussian $i$'s color attributes [S1, unofficial].
*   $bit_i^{geo}$: Scalar bit consumption for Gaussian $i$'s geometry attributes [S1, unofficial].
*   $bit_i^{col}$: Scalar bit consumption for Gaussian $i$'s color attributes [S1, unofficial].

**Formulas:**
The total loss is defined as:
$$ L = L_{fidelity}(I, \hat{I}) + \lambda_g \sum_{i=1}^{N_g} \frac{1}{N_g \times 56} \left( bit_i^{geo} + m_i bit_i^{col|_{m_i=1}} + (1 - m_i) bit_i^{col|_{m_i=0}} \right) $$
Where:
*   $L_{fidelity}$ combines Mean Squared Error (MSE) and Structural Similarity Index (SSIM) metrics to evaluate reconstruction quality [S1, unofficial].
*   $bit_i^{col|_{m_i=1}}$ is the bit cost if color is processed via MEM [S1, unofficial].
*   $bit_i^{col|_{m_i=0}}$ is the bit cost if color is directly quantized [S1, unofficial].
*   The term $\frac{1}{N_g \times 56}$ normalizes the bit cost by the total number of attribute parameters [S1, unofficial].

**Steps:**
1. Render the scene from the current Gaussian parameters to obtain $\hat{I}$ [G].
2. Compute $L_{fidelity}(I, \hat{I})$ using MSE and SSIM metrics [S1, unofficial].
3. For each Gaussian $i$:
   a. Encode $f^{geo}$ attributes using Arithmetic Encoding (AE) [S1, unofficial].
   b. Encode Gaussian coordinates $\mu_g$ using 16-bit quantization and lossless GPCC encoding [S1, unofficial].
   c. Forward $f^{col}_i$ through both the MEM path and the direct quantization path [S1, unofficial].
   d. Compute $bit_i^{col|_{m_i=1}}$ from the MEM path output and $bit_i^{col|_{m_i=0}}$ from the direct quantization output [S1, unofficial].
   e. Calculate the weighted bit cost: $m_i bit_i^{col|_{m_i=1}} + (1 - m_i) bit_i^{col|_{m_i=0}}$ [S1, unofficial].
4. Sum the weighted bit costs across all $N_g$ Gaussians and normalize by $N_g \times 56$ [S1, unofficial].
5. Combine with fidelity loss: $L = L_{fidelity} + \lambda_g \times (\text{normalized bit cost})$ [S1, unofficial].
6. Backpropagate gradients through the entire computation graph, including the mask-weighted bit terms [S1, unofficial].

**Parameters:**
*   $\lambda_g$: Trade-off hyperparameter between fidelity and entropy [S1, unofficial]. Value not given in the sources.
*   $N_g$: Number of Gaussians [S1, unofficial].
*   56: Dimension of $f^{gau}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The mask $m$ must be binary and encoded using AE based on the occurrence frequency of 1 [S1, unofficial].
*   Degenerate input (e.g., empty scene) results in $N_g=0$, requiring a guard to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def training_loss_with_masked_entropy(I_gt, I_pred, gaussians, lambda_g):
    """
    Compute the FCGS Loss.
    I_gt: Ground truth image tensor.
    I_pred: Rendered image tensor.
    gaussians: List/dict of Gaussian attributes including f_geo, f_col, and mask m.
    lambda_g: Hyperparameter for bit cost weighting.
    """
    # 1. Fidelity Loss
    mse_loss = mean_squared_error(I_gt, I_pred)
    ssim_loss = 1.0 - ssim_index(I_gt, I_pred)
    L_fidelity = mse_loss + ssim_loss

    N_g = len(gaussians)
    if N_g == 0:
        return L_fidelity

    total_bit_cost = 0.0

    # 2. Bit Cost Calculation
    for i in range(N_g):
        g = gaussians[i]
        
        # Geometry bit cost
        bit_geo = compute_bit_cost(g.f_geo)
        
        # Color bit costs for both paths
        mem_output = forward_mem(g.f_col)
        bit_col_mem = compute_bit_cost(mem_output)
        
        direct_output = direct_quantize(g.f_col)
        bit_col_direct = compute_bit_cost(direct_output)
        
        # Masked combination
        m_i = g.mask
        weighted_bit_col = m_i * bit_col_mem + (1 - m_i) * bit_col_direct
        
        total_bit_cost += bit_geo + weighted_bit_col

    # 3. Normalize and Combine
    # 56 is the dimension of f_gau (geometry + color attributes)
    normalization_factor = N_g * 56
    normalized_bit_cost = total_bit_cost / normalization_factor
    
    L = L_fidelity + lambda_g * normalized_bit_cost
    
    return L

def mean_squared_error(a, b):
    return sum((a - b)**2) / a.numel()

def ssim_index(a, b):
    # Standard SSIM implementation not provided in source [G]
    return 1.0

def compute_bit_cost(tensor):
    # Exact entropy coding routine not provided in source [G]
    return tensor.numel() * 8

def forward_mem(tensor):
    # MEM forward pass not provided in source [G]
    return tensor

def direct_quantize(tensor):
    # Direct quantization routine not provided in source [G]
    return tensor
```
## Subtopics

### [CRP-GS Training Loss](24335-crp-gs-training-loss.md)
The CRP-GS Training Loss is a composite objective function for optimizing 3D Gaussian Splatting models with explicit bitrate constraints. It jointly minimizes rendering distortion (SSIM and L1) and the estimated coding cost of anchor features, enabling rate-distortion optimization. It differs from standard Gaussian Splatting losses by explicitly incorporating an entropy-based rate term and mask regularization to control the number of active anchors, building on the masked entropy framework of [Training Loss Function with Masked Entropy](19080-training-loss-function-with-masked-entropy.md).

## Operating characteristics
*   **Time Complexity:** Dominated by rendering and the dual-path forward pass for color attributes (MEM and direct quantization) for all Gaussians [S1, unofficial].
*   **Memory Complexity:** Requires storing intermediate outputs for both MEM and direct paths for all Gaussians to compute gradients [S1, unofficial].
*   **Strengths:** Enables end-to-end optimization of compression-aware Gaussian representations by providing gradients for both coding paths [S1, unofficial].
*   **Limitations:** Relies on accurate bit cost estimation (e.g., via Arithmetic Encoding or GMM context models) which can be computationally expensive [S1, unofficial].
*   **When to use:** When training compressible 3D Gaussian Splatting models where bitrate is a critical constraint [S1, unofficial].
*   **When not to use:** When real-time training speed is prioritized over compression efficiency, or when differentiable entropy estimation is not available [G].
## Background
Originated in "Fast Feedforward 3D Gaussian Splatting Compression" (2024) [S1, unofficial]. The method addresses the need for efficient storage and transmission of 3D Gaussian fields by jointly optimizing visual quality and bit rate [S1, unofficial]. It incorporates arithmetic encoding and context models for entropy estimation [S1, unofficial].
## Sources
[S1] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)
