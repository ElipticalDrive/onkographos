# GaussianSet Data Structure

Also called: 3D Gaussian Representation, Gaussian Set

## Overview
The GaussianSet is a data structure representing a set of 3D Gaussians, storing means, orientations, scales, opacities, and spherical harmonics coefficients, and computing covariance matrices [S1, unofficial]. It organizes these attributes to support subsequent rasterization [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: Raw checkpoint tensors: `means` (N×3), `quats` (N×4), `scales` (N×3, log-space), `opacities` (N, logit-space), `sh0` (N×3), and `shN` (N×K) [S1, unofficial].
*   **Output**: A structured object containing normalized/decoded attributes and the computed world-space covariance matrices [S1, unofficial].

### Data Structures and Layout
The `GaussianSet` consists of contiguous Float32 Tensor fields [S1, unofficial]:
1.  `means`: Shape (N, 3). The 3D position of each Gaussian.
2.  `quats`: Shape (N, 4). The orientation represented as quaternions [S1, unofficial].
3.  `scales`: Shape (N, 3). The local scaling factors along the principal axes [S1, unofficial].
4.  `opacities`: Shape (N). The scalar opacity of each Gaussian.
5.  `sh_coefficients`: Shape (N, S, 3). Spherical Harmonics coefficients, where N is the number of Gaussians, S is the number of SH bands, and 3 represents RGB channels [S1, unofficial].
6.  `covariances`: Shape (N, 3, 3). The pre-computed world-space covariance matrices [S1, unofficial].

### Processing Steps
To initialize a `GaussianSet` from raw checkpoint data, the following steps are performed [S1, unofficial]:
1.  **Quaternion Normalization**: The raw quaternions are normalized to unit length [S1, unofficial].
    $$ \mathbf{q}_{norm} = \text{normalize}(\mathbf{q}_{raw}) $$
2.  **Scale Exponentiation**: The raw scales, stored in log-space, are exponentiated to obtain positive physical scales [S1, unofficial].
    $$ \mathbf{s} = \exp(\mathbf{s}_{raw}) $$
3.  **Opacity Sigmoiding**: The raw opacities, stored in logit-space, are passed through a sigmoid function to bound them to (0, 1) [S1, unofficial].
    $$ \alpha = \sigma(\alpha_{raw}) = \frac{1}{1 + e^{-\alpha_{raw}}} $$
4.  **SH Concatenation**: The base level ($SH_0$) and higher levels ($SH_N$) coefficients are concatenated along the coefficient dimension [S1, unofficial].
    $$ \mathbf{C}_{SH} = \text{concat}(\mathbf{C}_{SH0}, \mathbf{C}_{SHN}) $$
5.  **Covariance Computation**: The world-space covariance matrix $\Sigma$ is computed from the normalized rotation matrix $R$ and the diagonal scale matrix $S$ [S1, unofficial].
    $$ \Sigma = R S R^T $$
    Where $S$ is the diagonal matrix of squared scales:
    $$ S = \text{diag}(s_x^2, s_y^2, s_z^2) $$
    And $R$ is the $3 \times 3$ rotation matrix derived from the normalized quaternion $\mathbf{q}_{norm}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class GaussianSet:
    def __init__(self, means, quats, scales, opacities, sh_coefficients, covariances):
        self.means = means
        self.quats = quats
        self.scales = scales
        self.opacities = opacities
        self.sh_coefficients = sh_coefficients
        self.covariances = covariances

def initialize_gaussian_set(ckpt):
    # 1. Process Means
    means = ckpt['means']
    
    # 2. Normalize Quaternions
    quats_raw = ckpt['quats']
    quats = torch.nn.functional.normalize(quats_raw, p=2, dim=-1)
    
    # 3. Exponentiate Scales
    scales_raw = ckpt['scales']
    scales = torch.exp(scales_raw)
    
    # 4. Sigmoid Opacities
    opacities_raw = ckpt['opacities']
    opacities = torch.sigmoid(opacities_raw)
    
    # 5. Concatenate SH Coefficients
    sh0 = ckpt['sh0']
    shN = ckpt['shN']
    sh_coefficients = torch.cat([sh0, shN], dim=-2)
    
    # 6. Compute Covariances
    R = quaternion_to_rotation_matrix(quats)
    scales_sq = scales ** 2
    S_diag = torch.zeros(len(scales_sq), 3, 3, device=scales_sq.device)
    S_diag[:, 0, 0] = scales_sq[:, 0]
    S_diag[:, 1, 1] = scales_sq[:, 1]
    S_diag[:, 2, 2] = scales_sq[:, 2]
    covariances = torch.bmm(R, torch.bmm(S_diag, R.transpose(1, 2)))
    
    return GaussianSet(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        sh_coefficients=sh_coefficients,
        covariances=covariances
    )

def quaternion_to_rotation_matrix(quats):
    x, y, z, w = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    x2, y2, z2 = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    r00 = 1 - 2 * (y2 + z2)
    r01 = 2 * (xy - wz)
    r02 = 2 * (xz + wy)
    r10 = 2 * (xy + wz)
    r11 = 1 - 2 * (x2 + z2)
    r12 = 2 * (yz - wx)
    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    r22 = 1 - 2 * (x2 + y2)
    R = torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1)
    ], dim=-2)
    return R
```

### Parameters and Edge Cases
Quaternion order conventions and precision handling are not given in the sources [S1, unofficial]. Degenerate inputs and culling thresholds are not given in the sources [S1, unofficial].

## Subtopics

### [ECoNGS Optimization and Coding](2087-econgs-optimization-and-coding.md)
A scene representation method that transforms time-consuming volume rendering into an efficient process by optimizing neural editable Gaussians and compressing their attributes via neural entropy coding. It solves the problem of large storage and computational costs by extracting multi-view images and point clouds, grouping geometrically similar scenes for joint learning, and compressing anchor attributes to exploit inter-scene redundancy. Unlike standard 3D Gaussian Splatting which stores all attributes explicitly, ECoNGS uses a two-stage optimization process involving anchor attribute optimization and joint context model training, achieving compression with minimal distortion.

### [GaussianList Data Structure and Initialization](2214-gaussianlist-data-structure-and-initialization.md)
A contiguous, column-major data structure that stores the attributes of a set of 3D Gaussians to enable batch processing during differentiable volume rendering. It solves the problem of efficiently managing geometric primitives and their derived covariance matrices for rasterization.

### [Gaussian Property Loading](2221-gaussian-property-loading.md)
The method for ingesting 3D Gaussian Splatting scene data from Polygon File Format (PLY) files and decoding raw vertex properties into the explicit mathematical parameters required by the rasterization pipeline. It solves the problem of converting the standardized, often compressed or logarithmically encoded PLY storage format into the structured `GaussianSet` representation.

### [3D Covariance Computation](2231-3d-covariance-computation.md)
Calculates the $3 \times 3$ covariance matrix $\boldsymbol{\Sigma}$ for a set of 3D Gaussians from their stored rotation (quaternion) and scale parameters. It solves the problem of representing the spatial extent and orientation of each Gaussian in world coordinates, which is required for projecting the Gaussian to 2D screen space for rendering. It sets itself apart from direct optimization of covariance entries by explicitly decoupling rotation and scale into distinct learnable components, ensuring the resulting matrix is always positive semi-definite (PSD) and physically interpretable.

### [3D Gaussian Data Layout](2242-3d-gaussian-data-layout.md)
Defines the memory organization and field types for storing per-primitive attributes within a 3D Gaussian Splatting system. It solves the problem of efficiently mapping high-level Gaussian parameters into a format suitable for GPU-based rasterization and differentiable optimization. It sets itself apart from sibling methods by defining the logical structure and type conversions required before the data is packed or allocated, whereas other methods handle serialization or buffer reservation.

### [3D Gaussian Splatting (3DGS) Preliminaries](2257-3d-gaussian-splatting-3dgs-preliminaries.md)
An explicit scene representation method that models a 3D scene as a collection of anisotropic 3D Gaussian primitives, replacing the implicit neural fields of NeRF with discrete, differentiable volumetric splats. It solves the trade-off between the high visual quality of neural radiance fields and the real-time rendering speeds of traditional rasterization by projecting these 3D Gaussians onto the image plane as 2D ellipses and compositing them via alpha blending. Unlike NeRF, which requires expensive ray marching and network queries, 3DGS enables real-time rendering through GPU-friendly tile-based rasterization. It sets apart from its siblings by using explicit Gaussian ellipsoids parameterized by mean, covariance, opacity, and spherical harmonics, optimized end-to-end from sparse Structure-from-Motion (SfM) point clouds.

### [N-DGS Bounded Cholesky Parameterization](2811-n-dgs-bounded-cholesky-parameterization.md)
A parameterization for the joint covariance of 3D Gaussians that uses bounded Cholesky coefficients multiplied by query diagonal scales to control spatial extent and cross-covariance. It differs from sibling methods by implicitly deriving the regression operator from the ambient joint Cholesky factor, rather than optimizing operational quantities directly.

### [Gaussian-based Representation](5918-gaussian-based-representation.md)
Encodes signals, data, or geometric structures as an explicit, continuous sum of parameterized Gaussian functions. It solves the problem of representing high-dimensional data with a compact, differentiable, and analytically tractable structure. The method offers a local representation where each kernel decays rapidly, enabling closed-form operations for rendering, compression, and analysis.

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are not given in the sources [S1, unofficial].

## Background
Origin, history, development, and usage contexts are not given in the sources [S1, unofficial].

## Sources
[S1] sascha-kirch/splaty, https://github.com/sascha-kirch/splaty, fetched 2026-10-27 (unofficial)
