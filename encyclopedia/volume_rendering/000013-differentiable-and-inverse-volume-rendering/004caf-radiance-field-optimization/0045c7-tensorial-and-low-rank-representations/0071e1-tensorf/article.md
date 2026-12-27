# TensoRF

Also called: TensoIR Scene Representation (TensoRF), TensoRF-CP, TensoRF-VM, TensoRF-based representation, Vector-Matrix factorized tensors

## Overview
TensoRF models a 3D radiance field as a 4D tensor representing a voxel grid with per-voxel multi-channel features, factorizing it into compact low-rank tensor components to achieve efficient feature queries at a low memory footprint [S1][S3, unofficial][S6, S9]. It replaces the sole reliance on MLPs found in NeRF with a grid-based backbone that encodes and reconstructs a scene using two decomposed grids: a geometry grid for density and an appearance grid for color features [S8][S11, unofficial]. Unlike its siblings [TensoRF Reconstruction Optimization](3453-tensorf-reconstruction-optimization.md) and [HexPlane](12007-hexplane.md), TensoRF explicitly decomposes the radiance field into Vector-Matrix (VM) or Canonical Polyadic (CP) factors, allowing for significantly faster reconstruction times and smaller model sizes while maintaining high rendering quality [S2, S6][S11, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view input images with known camera poses.
*   **Outputs:** A factorized tensorial radiance field representation defined by geometry and appearance factors, optimized to minimize rendering loss [S9][S11, unofficial].

**Data Structures:**
The method uses two primary grids:
1.  **Geometry Grid ($G_\sigma$):** A 3D tensor of shape $\mathbb{R}^{I \times J \times K}$ storing scalar density values directly. $I, J, K$ are the resolutions along the X, Y, Z axes [S6][S11, unofficial].
2.  **Appearance Grid ($G_c$):** A 4D tensor of shape $\mathbb{R}^{I \times J \times K \times P}$ storing $P$-dimensional appearance features. $P$ is typically 27 (corresponding to 3rd-order Spherical Harmonics coefficients for RGB) [S6][S11, unofficial].

**Decomposition:**
The parameters are decomposed into mode vectors and matrices [S6][S11, unofficial]. For each component $r$ and mode $m \in \{X, Y, Z\}$:
*   $\mathbf{v}_{r}^m$: 1D vector of length $N_m$ (where $N_X=I, N_Y=J, N_Z=K$).
*   $\mathbf{M}_{r}^{m'}$: 2D matrix of shape $N_{m'} \times N_{m''}$, where $\{m, m', m''\} = \{X, Y, Z\}$.
*   $\mathbf{b}_r$: Feature basis vector of size $P$ (used only in Appearance Grid) [S6][S11, unofficial].

**Query Function:**
The interpolated component value for mode $X$ at location $\mathbf{x}=(x,y,z)$ is:
$$ \mathcal{A}_r^X(\mathbf{x}) = \mathbf{v}_r^X(x) \mathbf{M}_r^{YZ}(y, z) $$
where $\mathbf{v}_r^X(x)$ is linearly interpolated along the X-axis, and $\mathbf{M}_r^{YZ}(y, z)$ is bilinearly interpolated in the YZ plane [S6][S11, unofficial]. Similar formulas apply for modes Y and Z [S6][S11, unofficial].

The density grid value is the sum of interpolated components:
$$ \mathcal{G}_\sigma(\mathbf{x}) = \sum_{r=1}^{R_\sigma} \sum_{m \in XYZ} \mathcal{A}_{\sigma,r}^m(\mathbf{x}) \quad (13) $$

The appearance feature vector is computed by concatenating all interpolated appearance components into a vector of size $3R_c$ and multiplying by a global appearance dictionary $\mathbf{B}$:
$$ \mathcal{G}_c(\mathbf{x}) = \mathbf{B} \left( \bigoplus_{r=1}^{R_c} \bigoplus_{m \in XYZ} \mathcal{A}_{c,r}^m(\mathbf{x}) \right) \quad (14) $$
where $\oplus$ denotes concatenation and $\mathbf{B} \in \mathbb{R}^{P \times 3R_c}$ is formed by stacking all $\mathbf{b}_r$ vectors as columns [S6][S11, unofficial].

The final density $\sigma$ and color $c$ are:
$$ \sigma = \mathcal{G}_\sigma(\mathbf{x}) $$
$$ c = S(\mathcal{G}_c(\mathbf{x}), \mathbf{d}) $$
where $S$ is a decoding function (MLP or Spherical Harmonics) and $\mathbf{d}$ is the viewing direction [S6][S11, unofficial].

Differentiable volume rendering computes pixel color $C$ by marching along a ray, sampling $Q$ points, and accumulating transmittance $\tau_q = \exp(-\sum_{p=1}^{q-1} \sigma_p \Delta_p)$:
$$ C = \sum_{q=1}^Q \tau_q (1 - \exp(-\sigma_q \Delta_q)) c_q \quad (16) $$
where $\sigma_q, c_q$ are density and color at sample $q$, and $\Delta_q$ is the ray step size [S6][S11, unofficial].

**Algorithm:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def linear_interp_1d(vec, coord, size):
    """Linear interpolation of a 1D vector at coordinate coord."""
    coord = torch.clamp(coord, 0, size - 1 - 1e-6)
    i0 = coord.long()
    i1 = torch.clamp(i0 + 1, max=size - 1)
    w = coord - i0.float()
    return vec[i0] * (1 - w) + vec[i1] * w

def bilinear_interp_2d(mat, coord_y, coord_z, H, W):
    """Bilinear interpolation of a 2D matrix at coordinates (y, z)."""
    coord_y = torch.clamp(coord_y, 0, H - 1 - 1e-6)
    coord_z = torch.clamp(coord_z, 0, W - 1 - 1e-6)
    j0 = coord_y.long()
    k0 = coord_z.long()
    j1 = torch.clamp(j0 + 1, max=H - 1)
    k1 = torch.clamp(k0 + 1, max=W - 1)
    w_y = coord_y - j0.float()
    w_z = coord_z - k0.float()
    v00 = mat[j0, k0]
    v01 = mat[j0, k1]
    v10 = mat[j1, k0]
    v11 = mat[j1, k1]
    v0 = v00 * (1 - w_y) + v10 * w_y
    v1 = v01 * (1 - w_y) + v11 * w_y
    return v0 * (1 - w_z) + v1 * w_z

def query_tensoRF(v_sigma_X, M_sigma_YZ, v_sigma_Y, M_sigma_XZ, v_sigma_Z, M_sigma_XY,
                  v_c_X, M_c_YZ, v_c_Y, M_c_XZ, v_c_Z, M_c_XY,
                  B, x, y, z):
    """
    Query density and appearance features at continuous 3D location (x, y, z).
    x, y, z: (B,) float coordinates in [0, N-1]
    v_*, M_*: Tensor factors for density and appearance modes
    B: (P, 3*R_c) global appearance dictionary
    Returns: sigma (B,), features (B, P)
    """
    R_sigma = v_sigma_X.shape[0]
    sigma = torch.zeros(x.shape[0], device=x.device)
    
    for r in range(R_sigma):
        sigma += linear_interp_1d(v_sigma_X[r], x, v_sigma_X.shape[1]) * \
                 bilinear_interp_2d(M_sigma_YZ[r], y, z, M_sigma_YZ.shape[1], M_sigma_YZ.shape[2])
        sigma += linear_interp_1d(v_sigma_Y[r], y, v_sigma_Y.shape[1]) * \
                 bilinear_interp_2d(M_sigma_XZ[r], x, z, M_sigma_XZ.shape[1], M_sigma_XZ.shape[2])
        sigma += linear_interp_1d(v_sigma_Z[r], z, v_sigma_Z.shape[1]) * \
                 bilinear_interp_2d(M_sigma_XY[r], x, y, M_sigma_XY.shape[1], M_sigma_XY.shape[2])
                 
    R_c = v_c_X.shape[0]
    app_features = []
    for r in range(R_c):
        app_features.append(linear_interp_1d(v_c_X[r], x, v_c_X.shape[1]) * \
                            bilinear_interp_2d(M_c_YZ[r], y, z, M_c_YZ.shape[1], M_c_YZ.shape[2]))
        app_features.append(linear_interp_1d(v_c_Y[r], y, v_c_Y.shape[1]) * \
                            bilinear_interp_2d(M_c_XZ[r], x, z, M_c_XZ.shape[1], M_c_XZ.shape[2]))
        app_features.append(linear_interp_1d(v_c_Z[r], z, v_c_Z.shape[1]) * \
                            bilinear_interp_2d(M_c_XY[r], x, y, M_c_XY.shape[1], M_c_XY.shape[2]))
                            
    app_vec = torch.stack(app_features, dim=1)
    G_c = torch.matmul(app_vec, B.T)
    return sigma, G_c

def render_ray(origin, direction, factors, R_sigma, R_c, P, Q, step_size, decoder):
    """
    Differentiable volume rendering for a single ray.
    origin, direction: (3,) float tensors
    decoder: function(features, direction) -> color (B, 3)
    """
    total_transmittance = torch.ones(origin.shape[0], device=origin.device)
    color = torch.zeros(origin.shape[0], 3, device=origin.device)
    
    for q in range(Q):
        t = q * step_size
        pos = origin + t * direction
        x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
        
        sigma, features = query_tensoRF(**factors, x=x, y=y, z=z)
        sigma = torch.clamp(sigma, min=0.0)
        c = decoder(features, direction)
        
        alpha = 1.0 - torch.exp(-sigma * step_size)
        weight = total_transmittance * alpha
        color += weight * c
        total_transmittance *= (1.0 - alpha)
        
        if torch.all(total_transmittance < 1e-4):
            break
    return color
```

**Parameters:**
*   $R_\sigma, R_c$: Number of components for geometry and appearance respectively. Typically $R_\sigma \ll I, J, K$ and $R_c \ll I, J, K$ [S10, S11, unofficial].
*   $P$: Number of features used for the decoding function $S$. Typical value: 27 (3rd-order SH coefficients with RGB channels) [S6][S11, unofficial].
*   $N_0$: Initial low-resolution grid dimension for coarse-to-fine reconstruction. Typical value: 128 [S6][S11, unofficial].
*   Learning rate for tensor factors: 0.02 [S6][S11, unofficial].
*   Learning rate for MLP decoder (if used): 0.001 [S6][S11, unofficial].
*   Batch size: 4096 pixel rays [S6][S11, unofficial].
*   Hardware: Single Tesla V100 GPU (16GB) [S6][S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Coordinate Orientation:** TensoRF is sensitive to the orientation of the coordinate system due to the use of an orthogonal coordinate transformation function [S3, unofficial].
*   **Overfitting:** The factorization can lead to overfitting and local minima issues, resulting in outliers or noises in regions with fewer observations [S6][S11, unofficial].
*   **Sparse Views:** For real datasets with very few input images (e.g., LLFF) or imperfect capture conditions (e.g., Tanks and Temples), TV loss is more efficient than L1 sparsity loss to address these issues [S6][S11, unofficial].

## Subtopics

### [CasCPRF](7415-cascprf.md)
CasCPRF is a multi-scale tensor decomposition radiance field representation that achieves superior compactness compared to TensoRF by employing a cascaded scheme to separate frequencies across multiple hierarchical levels. It approximates a high-order radiance field feature volume using a tree structure inspired by Hierarchical Tucker decomposition, where vectors in higher levels are estimated by multiplying vectors from lower levels. This approach implicitly controls the frequency band of learned contents, separating low spatial/high angular frequency components (coarse scale) from high spatial/low angular frequency components (fine scale) to enable robust and compact scene reconstruction.

### [Simple-TensoRF Augmentation](7596-simple-tensorf-augmentation.md)
Simple-TensoRF Augmentation is a regularization method for [TensoRF](3026-tensorf.md) designed to mitigate overfitting and geometric distortions (such as floaters and incorrect object placement) when training with sparse input views. The method consists of two coupled models: a **Main Model** (standard TensoRF) and an **Augmented Model** (Simple-TensoRF). The Augmented Model is trained with reduced capacity to prevent it from learning complex, noisy artifacts. Its predicted depth is then used to regularize the Main Model. Unlike vanilla TensoRF or simple depth-supervised variants (DS-TensoRF), this approach explicitly constrains the model capacity to force simpler solutions, significantly improving depth estimation accuracy and view-synthesis quality in few-shot scenarios.

### [Generalized Tensorial Radiance Fields (GTensoRF)](8560-generalized-tensorial-radiance-fields-gtensorf.md)
Generalized Tensorial Radiance Fields (GTensoRF) is a framework for simultaneous multi-scene optimization that shifts from per-scene training to generalizable radiance fields using higher-order tensor decomposition. It builds on [TensoRF](3026-tensorf.md) by initializing scene-specific low-rank tensors to enable parallelized learning of multiple environments in a single session, drastically reducing training time while enabling view-consistent 3D editing. Unlike [TensoRF](3026-tensorf.md), which optimizes one scene at a time, GTensoRF handles multiple scenes concurrently.

### [Strivec](11863-strivec.md)
Strivec is a neural scene representation that models a 3D radiance field using sparsely distributed, compactly factorized local tensor feature grids. It solves the inefficiency of global tensor representations by exploiting scene sparsity directly, avoiding the modeling of empty space, while maintaining local smoothness and coherence through tensor factorization. Unlike its parent [TensoRF](3026-tensorf.md), which uses a global tensor with vector-matrix decomposition, Strivec employs a cloud of local tensors decomposed via Canonical Polyadic (CP) decomposition into triple vectors, enabling high-quality reconstruction with significantly fewer parameters.

## Operating characteristics
**Time and Memory Complexity:**
*   **Space Complexity:** Reduced from $O(n^3)$ to $O(n)$ with CP decomposition or $O(n^2)$ with VM decomposition, compared to previous works that directly reconstruct voxels [S9].
*   **Model Size:** TensoRF-CP achieves super compact modeling; the largest model (384 components, 500^3 voxels) requires less than 4MB [S6][S11, unofficial]. TensoRF-VM models are larger but offer better quality; e.g., TensoRF-VM-192 (300^3 voxels) is ~71.8MB [S6][S11, unofficial].

**Measured Performance:**
*   **Hardware:** Single Tesla V100 GPU (16GB) [S6][S11, unofficial].
*   **Synthetic NeRF (300^3 voxels, 30k steps):**
    *   TensoRF-VM-192: PSNR 33.14, SSIM 0.963, Time 17.4m, Size 71.8MB [S6][S11, unofficial].
    *   TensoRF-CP-384: PSNR 31.56, Time 25.2m, Size 3.9MB [S6][S11, unofficial].
*   **Forward-facing (LLFF):**
    *   TensoRF-VM-96: PSNR 26.73, SSIM 0.839, Time 25.43m, Size 179.7MB [S6][S11, unofficial].
*   **Comparison:** TensoRF is significantly faster to train and has lower space complexity than NeRF [S7, S11, unofficial]. It achieves state-of-the-art PSNRs with fewer steps than NeRF (e.g., 15k-30k steps vs 300k steps) [S6][S11, unofficial]. Unlike concurrent works like Plenoxels and Instant-ngp, TensoRF's efficiency gains are obtained using a standard PyTorch implementation without customized CUDA kernels [S9][S11, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Fast reconstruction (minutes vs hours for NeRF), compact model size, high rendering quality, standard implementation [S2, S6, S9][S11, unofficial].
*   **Limitations:** Sensitive to coordinate system orientation [S3, unofficial]. VM decomposition trades memory for visual quality compared to CP [S2, S6]. May require regularization (TV loss) for sparse or imperfect real-world datasets [S6][S11, unofficial].

## Background
TensoRF was presented by Chen et al. in 2022 [S1, S6][S11, unofficial]. It models and reconstructs radiance fields of a scene as a 4D tensor, factorizing it into multiple compact low-rank tensor components using traditional CANDECOMP/PARAFAC decomposition or Vector-Matrix factorization [S4, S6][S11, unofficial]. It was designed to address the computational inefficiency and high memory usage of MLP-based NeRFs and even grid-based methods like Plenoxels [S2][S7, unofficial][S9]. It is implemented using PyTorch and has been evaluated on datasets such as Synthetic NeRF, NSVF, Tanks and Temples, and LLFF [S11, unofficial].

## Sources
[S1] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S4] NeRF-QA: Neural Radiance Fields Quality Assessment Database, https://doi.org/10.1109/qomex58391.2023.10178625, fetched 2026-10-26
[S5] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
[S6] TensoRF: Tensorial Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_20, fetched 2026-10-26
[S7] Low-Cost Neural Radiance Fields, https://doi.org/10.48550/arxiv.2605.09312, fetched 2026-10-26 (unofficial)
[S8] Sharp-NeRF: Grid-based Fast Deblurring Neural Radiance Fields using Sharpness Prior, https://doi.org/10.1109/wacv57701.2024.00367, fetched 2026-10-27
[S9] TensoRF: Tensorial Radiance Fields - GitHub Pages, https://apchenstu.github.io/TensoRF/, fetched 2026-10-29
[S10] PDF TensoRF: Tensorial Radiance Fields - ECVA, https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136920332.pdf, fetched 2026-10-29 (unofficial)
[S11] Tensorial Radiance Fields - TensoRF, https://www.cvlibs.net/publications/Chen2022ECCV.pdf, fetched 2026-10-29 (unofficial)
[S12] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
