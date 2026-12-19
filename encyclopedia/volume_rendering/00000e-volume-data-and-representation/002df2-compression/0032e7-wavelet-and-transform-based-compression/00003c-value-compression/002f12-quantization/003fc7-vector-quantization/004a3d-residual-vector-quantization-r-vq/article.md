# Residual Vector Quantization (R-VQ)

Also called: Geometry Codebook (R-VQ), R-VQ, Residual Vector Quantization for Scale and Rotation

## Overview
Residual Vector Quantization (R-VQ) for Scale and Rotation is a lossy compression method that represents the geometric attributes (rotation quaternions and scale vectors) of 3D Gaussians using a learned codebook structure [S1]. It solves the problem of high storage and memory overhead in 3D Gaussian Splatting by replacing continuous attribute vectors with discrete indices from a multi-stage codebook [S1]. It differs from standard [Vector Quantization](907-vector-quantization.md) by cascading multiple codebooks to reduce quantization error, and from [Hierarchical Vector Quantization](827-hierarchical-vector-quantization.md) by using a fixed residual structure where each stage corrects the error of the previous one [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ Gaussians, each with a rotation vector $r_n \in \mathbb{R}^4$ (quaternion) and a scale vector $s_n \in \mathbb{R}^3$ [S1].
*   **Output:** For each Gaussian $n$, a sequence of indices $i_n^1, \dots, i_n^L$ where $i_n^l \in \{0, \dots, C-1\}$, and the codebooks $Z^l \in \mathbb{R}^{C \times 4}$ for $l=1,\dots,L$ [S1].

**Data Structures:**
*   **Codebook $Z^l$:** A matrix of shape $C \times 4$ containing $C$ prototype vectors of dimension 4 [S1].
*   **Indices $i^l$:** A vector of length $N$ storing the selected index for each Gaussian at stage $l$ [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize codebooks $Z^l$ for $l=1,\dots,L$ using K-means clustering on the input data [S1].
2.  **Quantization (Inference):** For each Gaussian $n$ and each stage $l=1,\dots,L$:
    a. Compute the residual vector $e_n^{l-1} = r_n - \hat{r}_n^{l-1}$, where $\hat{r}_n^0 = \mathbf{0}$ [S1].
    b. Find the index $i_n^l$ that minimizes the squared Euclidean distance between the codebook entry and the residual:
       $$ i_n^l = \text{argmin}_k || Z^l[k] - (r_n - \hat{r}_n^{l-1}) ||_2^2 $$
    c. Update the accumulated reconstruction $\hat{r}_n^l$:
       $$ \hat{r}_n^l = \hat{r}_n^{l-1} + Z^l[i_n^l] $$
3.  **Training:**
    a. Compute the reconstruction $\hat{r}_n^L$ using the final stage [S1].
    b. Calculate the training loss $L_r$ for rotation (and $L_s$ for scale):
       $$ L_r = \frac{1}{NC} \sum_{n=1}^N \sum_{k=1}^K || \text{sg}[r_n - \hat{r}_n^{k-1}] - Z^k[i_n^k] ||_2^2 $$
       where $\text{sg}[\cdot]$ is the stop-gradient operator, preventing gradients from flowing through the quantized output to the previous stages [S1].
    c. Update codebook parameters using gradient descent on $L_r$ and $L_s$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def residual_vector_quantization(input_vectors, codebooks, num_stages):
    """
    Performs inference for Residual Vector Quantization.
    Args:
        input_vectors: List of N vectors, each of length 4.
        codebooks: List of L lists, each containing C vectors of length 4.
        num_stages: Integer L, the number of quantization stages.
    Returns:
        reconstructed_vectors: List of N vectors of length 4.
        indices: List of L lists, each containing N indices.
    """
    N = len(input_vectors)
    C = len(codebooks[0])
    accumulated = [[0.0] * 4 for _ in range(N)]
    indices = []
    for l in range(num_stages):
        Z_l = codebooks[l]
        stage_indices = []
        for n in range(N):
            residual = [input_vectors[n][d] - accumulated[n][d] for d in range(4)]
            best_k = 0
            best_dist = sum((residual[d] - Z_l[0][d]) ** 2 for d in range(4))
            for k in range(1, C):
                dist = sum((residual[d] - Z_l[k][d]) ** 2 for d in range(4))
                if dist < best_dist:
                    best_dist = dist
                    best_k = k
            stage_indices.append(best_k)
            selected_code = Z_l[best_k]
            accumulated[n] = [accumulated[n][d] + selected_code[d] for d in range(4)]
        indices.append(stage_indices)
    return accumulated, indices

def train_residual_vector_quantization(input_vectors, codebooks, num_stages, learning_rate):
    """
    Performs one step of training for R-VQ codebooks.
    Note: In practice, this is only done for the last K iterations [S1].
    """
    N = len(input_vectors)
    C = len(codebooks[0])
    accumulated = [[0.0] * 4 for _ in range(N)]
    total_loss = 0.0
    for k in range(num_stages):
        Z_k = codebooks[k]
        stage_loss = 0.0
        for n in range(N):
            residual = [input_vectors[n][d] - accumulated[n][d] for d in range(4)]
            best_k = 0
            best_dist = sum((residual[d] - Z_k[0][d]) ** 2 for d in range(4))
            for idx in range(1, C):
                dist = sum((residual[d] - Z_k[idx][d]) ** 2 for d in range(4))
                if dist < best_dist:
                    best_dist = dist
                    best_k = idx
            selected_code = Z_k[best_k]
            stage_loss += sum((residual[d] - selected_code[d]) ** 2 for d in range(4))
            accumulated[n] = [accumulated[n][d] + selected_code[d] for d in range(4)]
        total_loss += stage_loss / (N * C)
    # Backpropagate to update codebooks
    # (Standard gradient descent update omitted for brevity; applies to Z_k parameters)
    for Z_k in codebooks:
        for c in range(len(Z_k)):
            Z_k[c] = [Z_k[c][d] - learning_rate * grad for d, grad in enumerate(Z_k[c].grad)]
    return total_loss
```

**Parameters:**
*   $L$: Number of stages. Not given in the sources.
*   $C$: Codebook size. Not given in the sources.
*   $K$: Number of training iterations for R-VQ. Set to 1000 (last 1K iterations) [S1].
*   $\lambda_m$: Hyperparameter for masking loss regularization. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Masking Interaction:** The R-VQ is applied to scale $s$ before masking [S1]. The mask $M_n$ is generated from a parameter $m_n$ using a straight-through estimator [S1].
*   **Training Stability:** To avoid heavy computation and ensure fast training, R-VQ codebooks are initialized with K-means and trained only during the last 1000 iterations of the total training process [S1]. During other iterations, $L_r$ and $L_s$ are set to zero [S1].

## Subtopics

### [Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery](18666-adaptive-residual-vector-quantization-arq-with-context-guide.md)
Adaptive Residual Vector Quantization (ARQ) with Context-Guided Recovery is a compression method for 3D Gaussian Splatting (3DGS) that compresses high-dimensional anchor features using three-stage residual vector quantization (RVQ) with per-anchor adaptive depth, recovers features using spatial context, and refines quantized offsets and scaling using an attribute adapter. It builds on [Residual Vector Quantization (R-VQ)](12711-residual-vector-quantization-r-vq.md) by allowing each anchor to select its own quantization depth (1, 2, or 3 stages) based on a local rate-distortion cost, rather than using a fixed depth for all anchors. It differs from [Two-Stage Vector Quantization (VQ) for SH-AC](19632-two-stage-vector-quantization-vq-for-sh-ac.md) by applying adaptive depth selection and context-guided refinement to the full anchor feature set (including offsets and scaling) rather than separating coarse and fine quantization for Spherical Harmonic coefficients alone.

## Operating characteristics
*   **Storage Reduction:** On Mip-NeRF 360, storage reduced from 746 MB to 48.8 MB (Ours) and 29.1 MB (Ours+PP) [S1]. On Tanks&Temples, storage reduced from 411 MB to 39.4 MB (Ours) and 20.9 MB (Ours+PP) [S1].
*   **Performance:** On Mip-NeRF 360, training time reduced from 19m 22s to 17m 51s, and FPS increased from 154 to 254 [S1].
*   **Complexity:** The method exploits limited variations in geometric attributes [S1]. The complexity of quantization is $O(N \cdot L \cdot C)$ per step [S1].
*   **Strengths:** Significant storage reduction, faster rendering speed, comparable visual quality (PSNR) to original 3DGS [S1].
*   **Limitations:** Requires careful initialization (K-means) and limited training window for codebooks to avoid heavy computation [S1].

## Background
Originated in "Compact 3D Gaussian Representation for Radiance Field" (CVPR 2024) [S1]. The method addresses the high parameter count of 3D Gaussian Splatting, specifically the 48 parameters per Gaussian for Spherical Harmonics and the geometric attributes [S1]. It builds on [Vector Quantization](907-vector-quantization.md) [S1].

## Sources
[S1] Compact 3D Gaussian Representation for Radiance Field, https://doi.org/10.1109/cvpr52733.2024.02052, fetched 2026-10-26
