# CP Decomposition
Also called: CAN-DECOMP, CANDECOMP Decomposition, CANDECOMP/PARAFAC, CP Model, Canonical Polyadic Decomposition, PARAFAC

## Overview
CP Decomposition is a tensor factorization technique that decomposes a high-dimensional tensor into a sum of rank-one components, where each component is the outer product of vectors corresponding to each mode of the tensor [S1, unofficial][S2][S6]. In volume rendering and radiance fields, it represents 4D volumes (3D space plus time or appearance channels) using compact vectors per axis, reducing memory footprint compared to explicit grids [S3][S7, unofficial]. Unlike the Tucker model, which uses a core tensor and factor matrices, CP uses only vectors, making it more compact but often requiring a higher rank $R$ for complex scenes, increasing computational costs [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A target tensor $\mathcal{T}$ of order $N$ (e.g., $N=3$ for static 3D features, $N=4$ for dynamic 4D radiance fields) with dimensions $I_1 \times I_2 \times \dots \times I_N$ [S2]. In radiance field applications, this represents a feature grid where one dimension encodes density ($\sigma$) and others encode appearance channels ($c$) or time ($t$) [S2][S3].
*   **Output:** A set of factor vectors $\mathbf{v}_r^n \in \mathbb{R}^{I_n}$ for each mode $n=1,\dots,N$ and component $r=1,\dots,R$, and optionally a weight vector $\boldsymbol{\lambda} \in \mathbb{R}^R$ [S1, unofficial]. The rank $R$ is a hyperparameter controlling the number of components [S2].

**Data Structures:**
The decomposition stores $N$ sets of factor vectors [S2]. For a 3D tensor, these are $\mathbf{v}_r^1 \in \mathbb{R}^I$, $\mathbf{v}_r^2 \in \mathbb{R}^J$, and $\mathbf{v}_r^3 \in \mathbb{R}^K$ for each component $r$ [S2]. The superscripts denote the modes of each factor [S2]. If weights $\lambda_r$ are used, they can be arranged as the super-diagonal of a Tucker core tensor with $R$ diagonal values, while the rest of the core tensor is zero [S1, unofficial].

**Formulas:**
The CP decomposition approximates the tensor $\mathcal{T}$ as:
$$ \mathcal{T} \approx \sum_{r=1}^R \lambda_r \cdot \mathbf{v}_r^{(1)} \circ \mathbf{v}_r^{(2)} \circ \dots \circ \mathbf{v}_r^{(N)} $$
where $\circ$ denotes the outer product [S1, unofficial].
In the unweighted form commonly used in radiance fields (where weights are absorbed into the vectors):
$$ \mathcal{T}_{i_1, i_2, \dots, i_N} = \sum_{r=1}^R v_{i_1, r}^{(1)} v_{i_2, r}^{(2)} \dots v_{i_N, r}^{(N)} $$
For a 3D tensor $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$:
$$ \mathcal{T}_{ijk} = \sum_{r=1}^R \mathbf{v}_{r,i}^1 \mathbf{v}_{r,j}^2 \mathbf{v}_{r,k}^3 $$
where $i, j, k$ are indices of the three modes, and $\mathbf{v}_{r,i}^1$ is the $i$-th element of the $r$-th vector in mode 1 [S2][S5, unofficial][S6].
For a 4D radiance field tensor $\mathcal{V}_t$ (spatial X, Y, Z and temporal $t$ or appearance), the decomposition is:
$$ \mathcal{V}_t = \sum_{r=1}^R \mathbf{v}_r^X \circ \mathbf{v}_r^Y \circ \mathbf{v}_r^Z \circ \mathbf{v}_r^T $$
where $\mathbf{v}_r^X, \mathbf{v}_r^Y, \mathbf{v}_r^Z$ are spatial feature vectors and $\mathbf{v}_r^T$ is the temporal/appearance component [S3].

**Parameters:**
*   $R$: The number of components (rank). Typical values in experiments range from 48 to 384 for radiance fields [S3]. Increasing $R$ increases expression capacity and training time [S2].
*   In TensoRF-CP, the total number of parameters for a grid of size $I=J=K$ with $P$ appearance channels is $3KR + P R_c$, where $R = R_\sigma + R_c$ is the total components per mode, $R_\sigma$ for density, and $R_c$ for appearance [S2].

**Steps:**
1.  **Initialization:** Initialize factor vectors $\mathbf{v}_r^n$ with random values or using higher-order singular value decomposition (HOSVD) [G].
2.  **Optimization:** Minimize the reconstruction error $\|\mathcal{T} - \hat{\mathcal{T}}\|^2$ using gradient descent [S2]. In radiance field reconstruction, the "tensor" is not known explicitly; instead, the factors are optimized to minimize the rendering loss (e.g., L2 loss between rendered and ground truth images) [S2][S6].
3.  **Evaluation:** To evaluate a point in the tensor space, compute the sum of products of the interpolated factor vectors at that point [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def init_factors(tensor_shape, rank):
    """Initialize CP decomposition factors with random values."""
    factors = []
    for dim in tensor_shape:
        # Standard normal initialization for each factor vector (dim x rank)
        factor = [[random.gauss(0, 1) for _ in range(rank)] for _ in range(dim)]
        factors.append(factor)
    return factors

def evaluate_cp_point(factors, indices, rank):
    """Evaluate the CP decomposition at specific indices."""
    value = 0.0
    for r in range(rank):
        product = 1.0
        for n, idx in enumerate(indices):
            product *= factors[n][idx][r]
        value += product
    return value
```

**Edge Cases and Pitfalls:**
CP decomposition can require many components to model complex scenes due to high compactness, leading to high computational costs in radiance field reconstruction [S2][S7, unofficial]. The optimization is a challenging problem; algorithms only work well in practice [S5, unofficial]. While CP is unique under certain constraints, permutation freedom and scaling remain possible [S1, unofficial].

## Subtopics

### [Vector-Matrix (VM) Decomposition](3452-vector-matrix-vm-decomposition.md)
A variant that relaxes low-rank constraints for two modes, using vector-matrix outer products instead of pure vector outer products. It reduces the required number of components $R$ compared to CP for the same expression capacity, at the cost of larger per-component size. Choose VM when CP requires too many components for complex scenes, leading to high computational costs.

### Decomposed 4D Motion Field
A compact representation for modeling large and topology-varying deformations in 4D space-time, replacing a dense 5D motion feature tensor to reduce storage and optimization cost [S9]. It factorizes the motion feature field tensor $\mathcal{T}$ of size $H \times W \times D \times T \times C_T$ into a sum of vector and volume outer products across different dimensions: $\mathcal{T} = \sum_{r=1}^{R_1} \tau_r^4 \circ \mathcal{V}_r^{1,2,3} \circ b_r^4 + \sum_{r=1}^{R_2} \tau_r^3 \circ \mathcal{V}_r^{1,2,4} \circ b_r^3 + \sum_{r=1}^{R_3} \tau_r^2 \circ \mathcal{V}_r^{1,3,4} \circ b_r^2 + \sum_{r=1}^{R_4} \tau_r^1 \circ \mathcal{V}_r^{2,3,4} \circ b_r^1$, where $\tau_r^l$ are 1-D vectors, $b_r^l$ are feature bases, and $\mathcal{V}_r^{i,j,k}$ are 3-D volumes encompassing dimensions $i, j, k$ [S9].

## Operating characteristics
**Time and Memory Complexity:**
*   **Space:** Reduces space complexity from $O(n^3)$ (for a dense grid of resolution $n$) to $O(n \cdot R)$ or $O(n)$ if $R$ is considered constant relative to $n$ [S2][S4][S6]. For a 300x300x300 grid with $P=27$ channels, CP with $R=192$ uses 360K parameters, achieving a 0.048% compression rate compared to 756M parameters in a dense grid [S2].
*   **Time:** Reconstruction quality improves with more iterations, but higher $R$ increases training time [S2]. TensoRF with CP achieves reconstruction in less than 30 minutes with a model size < 4MB [S5, unofficial][S7, unofficial].

**Performance:**
*   On the D-NeRF dataset with $R=384$, CP Decomposition achieves PSNR 30.302, SSIM 0.959, LPIPS 0.059, and Training Time 13m 06s [S3].
*   On Synthetic-NeRF, VM-48 outperforms CP-384 in PSNR (32.39 vs 31.56) and SSIM (0.957 vs 0.949) with significantly fewer components [S2].

**Strengths and Limitations:**
*   **Strengths:** Extremely compact memory footprint; no neural networks required for feature storage; fast reconstruction compared to MLP-based NeRF [S2][S7, unofficial].
*   **Limitations:** High compactness can require many components ($R$) to model complex scenes, leading to high computational costs in training and potential overfitting if $R$ is too large [S2][S7, unofficial]. Unlike Tucker, CP often requires larger factor matrices ($R_n \approx I_n$) to represent the dataset effectively [S1, unofficial].

## Background
CP Decomposition is a special case of the Tucker model [S1, unofficial]. It was adapted for radiance field modeling by TensoRF [S2][S7, unofficial] to compress 3D/4D feature grids.

## Sources
[S1] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S2] TensoRF: Tensorial Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_20, fetched 2026-10-26
[S3] HexPlane: A Fast Representation for Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.00021, fetched 2026-10-26
[S4] Plenoptic PNG: Real-Time Neural Radiance Fields in 150 KB, https://doi.org/10.1109/3dv66043.2025.00051, fetched 2026-10-26
[S5] PDF Analysis of Tensor Approximation for Compression-Domain Volume ..., https://www.ifi.uzh.ch/vmml/publications/analysistensorapproximationtalk/tensorapproximation.pdf, fetched 2026-10-29 (unofficial)
[S6] TensoRF: Tensorial Radiance Fields - GitHub Pages, https://apchenstu.github.io/TensoRF/, fetched 2026-10-29
[S7] PDF TensoRF: Tensorial Radiance Fields - ECVA, https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136920332.pdf, fetched 2026-10-29 (unofficial)
[S8] Tensorial Radiance Fields - TensoRF, https://www.cvlibs.net/publications/Chen2022ECCV.pdf, fetched 2026-10-29 (unofficial)
[S9] Efficient EndoNeRF reconstruction and its application for data-driven surgical simulation., https://doi.org/10.1007/s11548-024-03114-1, fetched 2026-10-26
