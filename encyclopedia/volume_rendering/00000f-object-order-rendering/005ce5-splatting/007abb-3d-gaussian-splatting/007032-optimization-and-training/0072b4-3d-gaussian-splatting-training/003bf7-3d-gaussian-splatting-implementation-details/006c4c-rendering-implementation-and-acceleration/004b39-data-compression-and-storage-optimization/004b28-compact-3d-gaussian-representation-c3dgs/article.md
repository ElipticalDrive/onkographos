# Compact 3D Gaussian Representation (C3DGS)
Also called: Compact 3D Gaussian Representation for Radiance Field, Compact3DGS

## Overview
Compact 3D Gaussian Representation (C3DGS) compresses 3D Gaussian Splatting (3DGS) scenes by reducing the number of Gaussian primitives and encoding their attributes into compact representations, addressing the high memory and storage requirements of large scenes [S1, S2]. It sets itself apart from standard 3DGS by exploiting spatial redundancy: instead of storing per-Gaussian attributes, it uses a grid-based neural field for view-dependent colors and a codebook for geometric attributes, combined with a learnable volume-based mask to prune redundant Gaussians [S1, S2]. Unlike sibling methods that rely on global significance scoring [S2] or 2D grid organization [S2], C3DGS integrates pruning and attribute compression directly into the training loop using binary masks and shared representations [S1, S2].

## How it works
**Inputs and Outputs:**
- **Input:** A set of 3D Gaussians $\{G_i\}$ initialized from Structure-from-Motion (SfM) points [G]. Initial attributes include position $\mathbf{p}_i \in \mathbb{R}^3$ [G], rotation $\mathbf{q}_i \in \mathbb{R}^4$ (unit quaternion) [G], scale $\mathbf{s}_i \in \mathbb{R}^3$ [G], opacity $\alpha_i \in [0, 1]$ [G], and spherical harmonics (SH) coefficients $\mathbf{c}_i$ for view-dependent color [G].
- **Output:** A pruned set of active Gaussians, a hash grid for color, a codebook for geometry, and binary masks for pruning [S1, S2].

**Data Structures:**
1.  **Gaussian Attributes:**
    -   Position $\mathbf{p}_i \in \mathbb{R}^3$ [G]
    -   Rotation $\mathbf{q}_i \in \mathbb{R}^4$ (unit quaternion) [G]
    -   Scale $\mathbf{s}_i \in \mathbb{R}^3$ [G]
    -   Opacity $\alpha_i \in [0, 1]$ [G]
    -   **Mask** $m_i \in \{0, 1\}$: A learnable binary mask indicating if Gaussian $i$ is active [S1, S2].
    -   **Color Index** $k_i \in \{1, \dots, N_c\}$: Index into the hash grid [S1, S2].
    -   **Geometry Index** $g_i \in \{1, \dots, N_g\}$: Index into the geometric codebook [S1, S2].
2.  **Hash Grid (Instant-NGP):** A hash-based multi-resolution grid storing features for view-dependent color [S1].
3.  **Geometric Codebook:** A lookup table of size $N_g$ storing representative rotation $\mathbf{Q}_{code}$ and scale $\mathbf{S}_{code}$ vectors [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize Gaussians from SfM points [G]. Initialize the hash grid with random features [G]. Initialize the geometric codebook with random or k-means clustered initial scales/rotations [G]. Initialize mask parameters $m_i$ as learnable variables [S1, S2].
2.  **Volume-Based Masking (Pruning):** Compute a volume metric for each Gaussian based on its opacity $\alpha_i$ and scale $\mathbf{s}_i$ [S2]. Apply a threshold or learnable loss to update the binary mask $m_i$ [S2]. Gaussians with low contribution (low mask value) are pruned [S1, S2]. The sources describe this as a "volume-based masking strategy" that iteratively eliminates Gaussians based on mask values during training [S2].
3.  **Attribute Compression:**
    -   **Color:** For each active Gaussian $i$, query the hash grid at position $\mathbf{p}_i$ to retrieve a feature vector [S1]. Decode this feature vector to obtain the SH coefficients $\mathbf{c}_i$ [G]. This avoids storing $\mathbf{c}_i$ per Gaussian [S1].
    -   **Geometry:** Retrieve the rotation $\mathbf{Q}_{code}[g_i]$ and scale $\mathbf{S}_{code}[g_i]$ from the geometric codebook using the index $g_i$ [S1]. The index $g_i$ is stored per Gaussian instead of the full rotation and scale vectors [S1].
4.  **Rendering:** Render the scene using the standard 3DGS splatting algorithm, but only for Gaussians where $m_i = 1$ [S2]. Use the compressed attributes from steps 3a and 3b [S1, S2].
5.  **Optimization:** Minimize the reconstruction loss (e.g., L1 + SSIM) between rendered and ground truth images [G]. Update all parameters: Gaussian positions, rotations, scales, opacities, hash grid features, codebook entries, and mask parameters [S1, S2].
6.  **Post-Processing (Optional):** Apply quantization to the hash grid features and codebook indices [S2]. Apply entropy coding to the stored indices and masks for final storage compression [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    def __init__(self, p, q, s, alpha, c_idx, g_idx, m):
        self.p = p          # (3,) position
        self.q = q          # (4,) unit quaternion
        self.s = s          # (3,) scale
        self.alpha = alpha  # scalar opacity
        self.c_idx = c_idx  # int color grid index
        self.g_idx = g_idx  # int geometry codebook index
        self.m = m          # scalar learnable mask

class SGD:
    def __init__(self, lr):
        self.lr = lr
    def step(self, params, grad):
        for p, g in zip(params, grad):
            p -= self.lr * g

def init_gaussians(sfm_points):
    # Standard 3DGS initialization [G]
    return [Gaussian(p, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.1, 0.1]), 0.5, i, i, 1.0) for i, p in enumerate(sfm_points)]

def init_hash_grid(levels, size, dim):
    return np.random.randn(levels, size, dim)

def init_codebook(size):
    q = np.random.randn(size, 4)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    s = np.abs(np.random.randn(size, 3))
    return q, s

def init_masks(n):
    return np.ones(n)

def sample_sh(features, view_dir):
    # Standard SH evaluation from grid features [G]
    return np.dot(features, view_dir)

def alpha_blend(target, src_color, src_alpha):
    # Standard alpha compositing [G]
    return target * (1.0 - src_alpha) + src_color * src_alpha

def compute_l1_gradient(pred, target):
    # Gradient of mean absolute error [G]
    return (pred - target) / pred.size

def forward(gaussians, grid, codebook_q, codebook_s, cam):
    active = [g for g in gaussians if g.m > 0.5]
    pixels = np.zeros((cam.h, cam.w, 3))
    for g in active:
        sh = sample_sh(grid[g.c_idx], cam.view_dir)
        q, s = codebook_q[g.g_idx], codebook_s[g.g_idx]
        # Standard 3DGS projection: compute 2D covariance, screen-space rasterization, alpha blending [G]
        color = sh
        pixels = alpha_blend(pixels, color, g.alpha)
    return pixels

def step(pred, target, params, optimizer):
    grad = compute_l1_gradient(pred, target)
    optimizer.step(params, grad)
```

**Parameters:**
-   **Grid Type:** Hash-based grid (Instant-NGP) [S1].
-   **Codebook Size:** Small, to minimize overhead [S1]. Exact size not given in sources.
-   **Post-processing:** Quantization and entropy coding [S2].

**Edge Cases and Pitfalls:**
-   **Spatial Redundancy Assumption:** The method relies on neighboring Gaussians sharing similar color attributes to efficiently populate the hash grid [S1].
-   **Mask Updates:** Binary masks are updated iteratively during training to eliminate Gaussians based on their contribution [S2].
-   **Codebook Capacity:** The codebook size must be small enough to avoid significant training overhead while capturing shared geometric patterns [S1].

## Subtopics

### [Optimized Minimal 3D Gaussian Splatting (OMG)](13978-optimized-minimal-3d-gaussian-splatting-omg.md)
Retains per-Gaussian parameterization for geometry to handle sparsity, while using a small neural field and Sub-Vector Quantization (SVQ) for appearance features. Chosen when scene sparsity causes neural field artifacts in C3DGS.

## Operating characteristics
-   **Storage:** Achieves over 25x compression compared to standard 3DGS, with up to 28x on the Deep Blending dataset [S1].
-   **Speed:** Nearly 40% increase in rendering speed on Deep Blending due to reduced Gaussian count [S1].
-   **Quality:** Maintains or improves PSNR compared to 3DGS [S1].
-   **Scaling:** Linear complexity with respect to the number of active Gaussians [S1].
-   **Strengths:** High compression ratio, real-time rendering, high fidelity [S1].
-   **Limitations:** Not given in the sources.

## Background
Introduced to address the high memory and storage requirements of 3DGS in large scenes, C3DGS reduces Gaussian counts via volume-based masking and compresses attributes using a hash grid and codebook [S1, S2]. It builds on the principle of exploiting spatial redundancy in signal compression [S1].

## Sources
[S1] Compact 3D Gaussian Representation for Radiance Field, https://doi.org/10.1109/cvpr52733.2024.02052, fetched 2026-10-26
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
