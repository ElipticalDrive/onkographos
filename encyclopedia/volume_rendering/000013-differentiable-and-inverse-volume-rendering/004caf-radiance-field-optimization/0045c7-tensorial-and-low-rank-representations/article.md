# Tensorial and Low-Rank Representations

Also called: Tensor Factorization, Low-Rank Radiance Fields

## Overview
Tensorial and Low-Rank Representations replace implicit neural networks with explicit, factorized tensor grids for density and appearance [G]. This family achieves faster training and smaller model sizes than implicit baselines while maintaining high rendering quality [TensoRF](3026-tensorf.md). It sets itself apart from sibling methods like [Strivec](11863-strivec.md) by using global tensor factorization rather than local sparse grids, and from [HexPlane](12007-hexplane.md) by employing full 3D vector-matrix decomposition rather than planar projections [G].

## Shared principles
The core mechanism decomposes high-dimensional radiance field grids into products of lower-dimensional factors, typically using CANDECOMP-PARAFAC (CP) or Vector-Matrix (VM) factorization [G].

**Data Structures:** The method uses two primary grids: a geometry grid $G_\sigma$ storing scalar density values and an appearance grid $G_c$ storing $P$-dimensional appearance features [TensoRF](3026-tensorf.md).

**Decomposition:** Parameters are decomposed into mode vectors and matrices [TensoRF](3026-tensorf.md). For each component $r$ and mode $m \in \{X, Y, Z\}$: $\mathbf{v}_{r}^m$ is a 1D vector of length $N_m$, and $\mathbf{M}_{r}^{m'}$ is a 2D matrix of shape $N_{m'} \times N_{m''}$, where $\{m, m', m''\} = \{X, Y, Z\}$ [TensoRF](3026-tensorf.md).

**Query Function:** The interpolated component value for mode $X$ at location $\mathbf{x}=(x,y,z)$ is $\mathcal{A}_r^X(\mathbf{x}) = \mathbf{v}_r^X(x) \mathbf{M}_r^{YZ}(y, z)$, where $\mathbf{v}_r^X(x)$ is linearly interpolated along the X-axis and $\mathbf{M}_r^{YZ}(y, z)$ is bilinearly interpolated in the YZ plane [TensoRF](3026-tensorf.md). Similar formulas apply for modes Y and Z [TensoRF](3026-tensorf.md).

The density grid value is the sum of interpolated components:
$$ \mathcal{G}_\sigma(\mathbf{x}) = \sum_{r=1}^{R_\sigma} \sum_{m \in XYZ} \mathcal{A}_{\sigma,r}^m(\mathbf{x}) \quad (13) $$

The appearance feature vector is computed by concatenating all interpolated appearance components into a vector of size $3R_c$ and multiplying by a global appearance dictionary $\mathbf{B}$:
$$ \mathcal{G}_c(\mathbf{x}) = \mathbf{B} \left( \bigoplus_{r=1}^{R_c} \bigoplus_{m \in XYZ} \mathcal{A}_{c,r}^m(\mathbf{x}) \right) \quad (14) $$

The final density $\sigma$ and color $c$ are:
$$ \sigma = \mathcal{G}_\sigma(\mathbf{x}) $$
$$ c = S(\mathcal{G}_c(\mathbf{x}), \mathbf{d}) $$
where $S$ is a decoding function (MLP or Spherical Harmonics) and $\mathbf{d}$ is the viewing direction [TensoRF](3026-tensorf.md).

Differentiable volume rendering computes pixel color $C$ by marching along a ray, sampling $Q$ points, and accumulating transmittance $\tau_q = \exp(-\sum_{p=1}^{q-1} \sigma_p \Delta_p)$:
$$ C = \sum_{q=1}^Q \tau_q (1 - \exp(-\sigma_q \Delta_q)) c_q \quad (16) $$
where $\sigma_q, c_q$ are density and color at sample $q$, and $\Delta_q$ is the ray step size [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def linear_interp_1d(vec, coord):
    """Linear interpolation of a 1D vector at coordinate coord."""
    coord = torch.clamp(coord, 0, vec.shape[0] - 1 - 1e-6)
    i0 = coord.long()
    i1 = torch.clamp(i0 + 1, max=vec.shape[0] - 1)
    w = coord - i0.float()
    return vec[i0] * (1 - w) + vec[i1] * w

def bilinear_interp_2d(mat, coord_y, coord_z):
    """Bilinear interpolation of a 2D matrix at coordinates (y, z)."""
    coord_y = torch.clamp(coord_y, 0, mat.shape[0] - 1 - 1e-6)
    coord_z = torch.clamp(coord_z, 0, mat.shape[1] - 1 - 1e-6)
    j0 = coord_y.long()
    k0 = coord_z.long()
    j1 = torch.clamp(j0 + 1, max=mat.shape[0] - 1)
    k1 = torch.clamp(k0 + 1, max=mat.shape[1] - 1)
    w_y = coord_y - j0.float()
    w_z = coord_z - k0.float()
    v00 = mat[j0, k0]
    v01 = mat[j0, k1]
    v10 = mat[j1, k0]
    v11 = mat[j1, k1]
    v0 = v00 * (1 - w_y) + v10 * w_y
    v1 = v01 * (1 - w_y) + v11 * w_y
    return v0 * (1 - w_z) + v1 * w_z

def query_tensorf(x, y, z, 
                  v_sigma_X, M_sigma_YZ, 
                  v_sigma_Y, M_sigma_XZ, 
                  v_sigma_Z, M_sigma_XY,
                  v_c_X, M_c_YZ, 
                  v_c_Y, M_c_XZ, 
                  v_c_Z, M_c_XY,
                  B_mat, decoder_type='mlp'):
    """
    Query tensorial radiance field at coordinates (x, y, z).
    x, y, z: (B,) float coordinates in [0, N-1]
    v_*, M_*: Tensor factors for density and appearance modes
    B_mat: (P, 3*R_c) global appearance dictionary
    Returns: sigma (B,), color (B, 3)
    """
    sigma = torch.zeros(x.shape[0], device=x.device)
    R_sigma = v_sigma_X.shape[1]
    for r in range(R_sigma):
        sigma += linear_interp_1d(v_sigma_X[:, r], x) * bilinear_interp_2d(M_sigma_YZ[:, :, r], y, z)
        sigma += linear_interp_1d(v_sigma_Y[:, r], y) * bilinear_interp_2d(M_sigma_XZ[:, :, r], x, z)
        sigma += linear_interp_1d(v_sigma_Z[:, r], z) * bilinear_interp_2d(M_sigma_XY[:, :, r], x, y)
        
    R_c = v_c_X.shape[1]
    app_features = []
    for r in range(R_c):
        app_features.append(linear_interp_1d(v_c_X[:, r], x) * bilinear_interp_2d(M_c_YZ[:, :, r], y, z))
        app_features.append(linear_interp_1d(v_c_Y[:, r], y) * bilinear_interp_2d(M_c_XZ[:, :, r], x, z))
        app_features.append(linear_interp_1d(v_c_Z[:, r], z) * bilinear_interp_2d(M_c_XY[:, :, r], x, y))
        
    app_vec = torch.stack(app_features, dim=1)
    G_c = app_vec @ B_mat.T
    
    if decoder_type == 'SH':
        color = evaluate_sh(G_c, torch.zeros_like(x)) # Standard SH evaluation [G]
    else:
        color = mlp_decoder(G_c) # Standard 2-layer MLP decoder [G]
    return sigma, color
```

## Subtopics

### [TensoRF](3026-tensorf.md)
TensoRF models a 3D radiance field as a factorized 4D tensor, replacing the implicit MLPs of NeRF with explicit, low-rank tensor grids for density and appearance. It sets itself apart from sibling methods like [Strivec](11863-strivec.md) by using global tensor factorization rather than local sparse grids, and from [HexPlane](12007-hexplane.md) by employing full 3D vector-matrix decomposition rather than planar projections. It achieves significantly faster training and smaller model sizes than implicit NeRF and concurrent explicit methods like Plenoxels, while maintaining high rendering quality.

### [TensoRF Reconstruction Optimization](3453-tensorf-reconstruction-optimization.md)
TensoRF Reconstruction Optimization is the iterative gradient-based procedure used to fit a tensorial radiance field to a set of multi-view images with known camera poses. It minimizes the L2 rendering loss between synthesized and ground-truth pixel colors, distinguishing itself from standard implicit field optimization by enforcing structural regularization (L1 and Total Variation) on low-rank tensor factors and employing a dynamic coarse-to-fine upsampling strategy to mitigate overfitting and local minima.

### [Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields](11498-joint-optimization-of-camera-pose-and-decomposed-low-rank-te.md)
Joint TensoRF is a method for the joint refinement of camera poses and scene geometry represented by decomposed low-rank tensors, using only 2D image supervision. It solves the problem that naive joint optimization on voxel-based radiance fields leads to suboptimal solutions because voxel-based methods lack the spectral bias inherent in MLPs, causing them to overemphasize sharp edges and get trapped in local optima. Unlike [TensoRF](3026-tensorf.md), which assumes known camera poses, this method integrates efficient spectral filtering into the training loop to enable stable pose optimization.

### [Strivec Fast Variant](11867-strivec-fast-variant.md)
The Strivec Fast Variant is a computationally optimized configuration of the Sparse Tri-Vector Radiance Fields (Strivec) method. It addresses the trade-off between rendering quality and computational cost in low-rank tensor volume rendering by reducing the number of scales and Top-K candidates. It sets itself apart from the standard Strivec model by achieving inference speeds comparable to Vector-Matrix (VM) decomposition while maintaining competitive PSNR, effectively bridging the gap between the high quality of CP decomposition and the speed of VM. It builds on [Tensorial and Low-Rank Representations](11617-tensorial-and-low-rank-representations.md).

### [HexPlane](12007-hexplane.md)
HexPlane is an explicit representation for dynamic 3D scenes that decomposes a 4D spacetime grid into six learned feature planes spanning pairs of coordinate axes (e.g., XY, ZT). It solves the memory and data-sparsity challenges of dynamic novel view synthesis by replacing implicit MLPs with a factorized structure that shares information across timesteps, achieving training speeds over 100× faster than implicit baselines like DyNeRF while matching image quality. Unlike [TensoRF](3026-tensorf.md) which uses vector-matrix decomposition for static 3D volumes, HexPlane extends this to 4D by pairing spatial planes with spatio-temporal planes to capture entangled space-time dynamics.

### [Few TensoRF](12481-few-tensorf.md)
Few TensoRF is a 3D reconstruction framework that combines the efficient tensor-based representation of [TensoRF](3026-tensorf.md) with frequency-driven regularization from [FreeNeRF](3027-freenerf.md) to improve stability and reconstruction quality under sparse input views. It addresses the problem of high-frequency artifacts and bias that occur when TensoRF converges too rapidly on high-frequency components during few-shot training. By applying a dynamic frequency mask to tensor components, Few TensoRF forces the model to prioritize low-frequency information in early training stages, enhancing data efficiency without sacrificing the fast training times characteristic of the parent method.

### [LOD Generation](13123-lod-generation.md)
LOD Generation creates multiple levels of detail from a trained finest-resolution radiance field model to reduce resource usage for distant scene blocks while maintaining high-quality rendering from elevated viewpoints. It avoids the prohibitive cost and appearance inconsistency of retraining the entire scene from scratch at lower resolutions. By leveraging the compressibility of rank-residual models, it also enables dynamic LOD adjustment per object to balance rendering quality and storage/performance in composed scenes.

#### Multiresolution Subsampling (Mipmapping)
- [S1, unofficial] A technique to generate lower-resolution representations of subvolume bricks by subsampling the factor matrices before reconstruction, known as mipmapping.
- [S1, unofficial] Construct a lower-resolution reconstruction in the n-th mode by averaging pairs of rows in $U^{(n)}$ to create a downsampled matrix $U^{(n)}_{\downarrow 1}$ with $I_n/2$ rows.
- [S1, unofficial] Repeat averaging to achieve further resolution halving (e.g., $I_n/4$ rows), corresponding to standard mipmapping levels.
- [S1, unofficial] Subsampling is applied to the factor matrices *before* the brick reconstruction, not to the final voxel data.

## Background
The use of tensor approximation for multiresolution volume visualization was introduced by [S1, unofficial]. The method leverages the direct spatial correspondence of factor-matrix rows to spatial dimensions to apply lower-resolution subsampling on factor matrices before brick reconstruction [S1, unofficial]. This allows for view-dependent adaptive LOD rendering by constructing lower-resolution reconstructions in the n-th mode by averaging pairs of rows to get a downsampled matrix [S1, unofficial].

## Sources
[S1] PDF Tensor Approximation Properties for Multiresolution and ... - UZH, https://www.ifi.uzh.ch/dam/jcr:00000000-4c65-90f4-0000-00006dc77a03/TA_Poster.pdf, fetched 2026-10-29 (unofficial)
