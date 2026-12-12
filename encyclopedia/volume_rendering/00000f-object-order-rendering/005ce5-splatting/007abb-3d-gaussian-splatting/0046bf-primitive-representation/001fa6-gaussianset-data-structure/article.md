# GaussianSet Data Structure

Also called: 3D Gaussian Representation, Gaussian Set

## Overview
The GaussianSet is a data structure representing a collection of 3D Gaussian primitives, storing their means, orientations, scales, opacities, and spherical harmonics coefficients while computing their covariance matrices [S1, unofficial]. It serves as the input container for a rendering pipeline that projects these primitives to screen space, where a simplified implementation treats them as depth-dependent circles with Gaussian-weighted opacity and alpha blending [S1, unofficial]. It builds on [Primitive Representation](11838-primitive-representation.md) by maintaining discrete, learnable parameters for each primitive [G].

## How it works
The GaussianSet organizes per-primitive attributes into contiguous tensors for batch processing [S1, unofficial]. It serves as the input to the rendering pipeline, where attributes are decoded from their stored formats and transformed into world-space covariance matrices for projection [S1, unofficial].

### Inputs and Outputs
*   **Input**: Raw or checkpointed parameters for $N$ Gaussians, typically loaded from a training checkpoint [S1, unofficial].
*   **Output**: A structured object containing normalized and decoded tensors ready for the rasterization pipeline [S1, unofficial].

### Data Structures and Layout
The GaussianSet consists of the following fields, stored as `Float32` tensors [S1, unofficial]:
1.  `means`: Shape $(N, 3)$. The 3D position $\boldsymbol{\mu}$ of each Gaussian [S1, unofficial].
2.  `quats`: Shape $(N, 4)$. The rotation represented as a quaternion $q = (w, x, y, z)$ [S1, unofficial].
3.  `scales`: Shape $(N, 3)$. The local scale parameters $s_x, s_y, s_z$ [S1, unofficial].
4.  `opacities`: Shape $(N)$. The opacity $\alpha$ of each Gaussian [S1, unofficial].
5.  `sh_coefficients`: Shape $(N, S, 3)$. Spherical Harmonics coefficients for view-dependent color, where $S$ is the number of SH bands [S1, unofficial].
6.  `covariances`: Shape $(N, 3, 3)$. The world-space covariance matrix $\Sigma$ for each Gaussian, computed from `quats` and `scales` [S1, unofficial].

### Numbered Steps for Initialization and Preparation
To prepare a GaussianSet for rendering from raw checkpoint data:
1.  **Normalize Quaternions**: Ensure all quaternions are unit vectors [S1, unofficial].
    $$ q_{normalized} = \frac{q}{\|q\|_2} $$
2.  **Exponentiate Scales**: Convert log-scale parameters to linear scale [S1, unofficial].
    $$ s_{linear} = \exp(s_{log}) $$
3.  **Sigmoid Opacities**: Convert logit opacities to valid probability values [S1, unofficial].
    $$ \alpha = \frac{1}{1 + e^{-\alpha_{logit}}} $$
4.  **Concatenate SH Coefficients**: Combine base and higher-order SH coefficients into a single tensor if stored separately [S1, unofficial].
    $$ SH_{total} = \text{concat}(SH_0, SH_N) $$
5.  **Compute Covariances**: Calculate the world-space covariance matrix for each Gaussian using the rotation matrix $R$ derived from the normalized quaternion and the diagonal scale matrix $S_{diag}$ [S1, unofficial].
    $$ \Sigma = R S_{diag} R^T $$
    where $S_{diag} = \text{diag}(s_x^2, s_y^2, s_z^2)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def prepare_gaussian_set(checkpoint: dict) -> dict:
    """
    Decodes and prepares a GaussianSet from a checkpoint dictionary.
    
    Args:
        checkpoint: Dictionary containing raw learned parameters.
        
    Returns:
        A dictionary representing the GaussianSet with decoded attributes.
    """
    # 1. Decode Means (stored directly)
    means = checkpoint["means"]
    
    # 2. Normalize Quaternions
    quats = checkpoint["quats"]
    quats = torch.nn.functional.normalize(quats, p=2, dim=-1)
    
    # 3. Exponentiate Scales
    scales_log = checkpoint["scales"]
    scales = torch.exp(scales_log)
    
    # 4. Sigmoid Opacities
    opacities_log = checkpoint["opacities"]
    opacities = torch.sigmoid(opacities_log)
    
    # 5. Concatenate SH Coefficients
    sh0 = checkpoint["sh0"]
    shN = checkpoint["shN"]
    sh_coefficients = torch.cat([sh0, shN], dim=-2)
    
    # 6. Compute Covariances
    # Convert quaternions to rotation matrices [G]
    w, x, y, z = torch.unbind(quats, dim=-1)
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    R = torch.zeros((quats.shape[0], 3, 3), device=quats.device)
    R[:, 0, 0] = 1 - 2 * (yy + zz)
    R[:, 0, 1] = 2 * (xy - wz)
    R[:, 0, 2] = 2 * (xz + wy)
    R[:, 1, 0] = 2 * (xy + wz)
    R[:, 1, 1] = 1 - 2 * (xx + zz)
    R[:, 1, 2] = 2 * (yz - wx)
    R[:, 2, 0] = 2 * (xz - wy)
    R[:, 2, 1] = 2 * (yz + wx)
    R[:, 2, 2] = 1 - 2 * (xx + yy)
    
    # Create diagonal scale matrix S_diag = diag(sx^2, sy^2, sz^2)
    scales_sq = scales ** 2
    S_diag = torch.zeros((quats.shape[0], 3, 3), device=quats.device)
    S_diag[:, 0, 0] = scales_sq[:, 0]
    S_diag[:, 1, 1] = scales_sq[:, 1]
    S_diag[:, 2, 2] = scales_sq[:, 2]
    
    # Compute Covariance: Sigma = R * S_diag * R^T
    covariances = torch.bmm(R, torch.bmm(S_diag, R.transpose(1, 2)))
    
    return {
        "means": means,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "sh_coefficients": sh_coefficients,
        "covariances": covariances
    }
```

### Parameters and Edge Cases
*   **Precision**: `Float32` is used for all tensor fields [S1, unofficial].
*   **Degenerate Input**: Quaternions must be normalized to ensure the rotation matrix is orthogonal [S1, unofficial]. Scales are stored in log-space during optimization to guarantee positive values upon exponentiation [S1, unofficial].

## Subtopics

### [ECoNGS Optimization and Coding](2087-econgs-optimization-and-coding.md)
Compresses Gaussian attributes using neural entropy coding to reduce storage and computational costs.

### [GaussianList Data Structure and Initialization](2214-gaussianlist-data-structure-and-initialization.md)
A contiguous, column-major alternative layout for batch processing.

### [Gaussian Property Loading](2221-gaussian-property-loading.md)
Method for ingesting and decoding PLY files into the GaussianSet.

### [3D Covariance Computation](2231-3d-covariance-computation.md)
Detailed algorithm for computing the covariance matrix from quaternions and scales.

### [3D Gaussian Data Layout](2242-3d-gaussian-data-layout.md)
Defines memory organization and type conversions for GPU rasterization.

### [3D Gaussian Splatting (3DGS) Preliminaries](2257-3d-gaussian-splatting-3dgs-preliminaries.md)
Overview of the 3DGS method and its use of explicit Gaussian primitives.

### [N-DGS Bounded Cholesky Parameterization](2811-n-dgs-bounded-cholesky-parameterization.md)
Alternative parameterization for joint covariance using Cholesky factors.

### [Gaussian-based Representation](5918-gaussian-based-representation.md)
General class of representations using sums of Gaussian functions.

## Operating characteristics
*   **Memory Complexity**: Not given in the sources.
*   **Time Complexity**: Not given in the sources.
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.

## Background
The GaussianSet data structure originates from the `splaty` implementation [S1, unofficial]. Not given in the sources.

## Sources
[S1] sascha-kirch/splaty, https://github.com/sascha-kirch/splaty, fetched 2026-10-27 (unofficial)
