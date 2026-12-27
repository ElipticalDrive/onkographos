# Deformation Network (Dynamic)

Also called: Dynamic Deformation Network, Time-dependent Deformation Network

## Overview
The Deformation Network (Dynamic) predicts time-dependent deformations for spatial primitives by warping their canonical positions, scales, opacities, and spherical harmonic coefficients based on a query time $t$ [S1, S2, unofficial]. It sets itself apart from static deformation methods by explicitly conditioning on time, allowing for continuous temporal interpolation of geometry and appearance [S1, S2, unofficial].

## How it works
The method takes canonical Gaussian parameters and a query time to produce deformed parameters [S1, S2, unofficial]. It operates by querying a hidden representation conditioned on spatial and temporal features, then applying learned offsets to the canonical attributes [S1, S2, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `rays_pts_emb`: Canonical position embeddings (typically positional encoded coordinates $\mu$) [S1, S2, unofficial].
    *   `scales_emb`: Canonical scale embeddings [S1, S2, unofficial].
    *   `rotations_emb`: Canonical rotation embeddings [S1, S2, unofficial].
    *   `opacity_emb`: Canonical opacity embeddings [S1, S2, unofficial].
    *   `shs_emb`: Canonical Spherical Harmonics (SH) embeddings [S1, S2, unofficial].
    *   `time_feature`: Temporal feature vector (often derived from time $t$ via positional encoding) [S1, S2, unofficial].
    *   `time_emb`: Additional time embedding (if applicable) [S1, S2, unofficial].
    *   `grid_features`: Optional spatial grid features concatenated with positional encoding if `grid_pe > 1` [S2, unofficial].
*   **Outputs**:
    *   `pts`: Deformed 3D positions [S1, S2, unofficial].
    *   `scales`: Deformed scales [S1, S2, unofficial].
    *   `opacity`: Deformed opacities [S1, S2, unofficial].
    *   `shs`: Deformed Spherical Harmonics coefficients [S1, S2, unofficial].

### Data Structures
The network consists of a shared query backbone and attribute-specific deformation heads [S1, S2, unofficial]:
1.  **Query Network (`query_time`)**: Processes concatenated spatial and temporal features to produce a `hidden` representation [S2, unofficial].
2.  **Mask Network**:
    *   `static_mlp`: Optional MLP to predict a soft mask for static vs. dynamic regions [S1, S2, unofficial].
    *   `empty_voxel`: Optional MLP to predict masks for empty space [S1, S2, unofficial].
3.  **Deformation Heads**:
    *   `pos_deform`: MLP predicting position offset $\Delta \mu$ [S1, S2, unofficial].
    *   `scales_deform`: MLP predicting scale offset $\Delta s$ [S1, S2, unofficial].
    *   `opacity_deform`: MLP predicting opacity offset $\Delta \alpha$ [S1, S2, unofficial].
    *   `shs_deform`: MLP predicting SH coefficient offsets $\Delta C$ [S1, S2, unofficial].

### Steps
1.  **Feature Query**: Concatenate spatial embeddings (optionally with grid features if `grid_pe > 1`) and temporal embeddings. Pass through the `query_time` network to obtain the hidden representation `hidden` [S1, S2, unofficial].
    $$ \text{hidden} = \text{query\_time}(\text{rays\_pts\_emb}, \text{scales\_emb}, \text{rotations\_emb}, \text{time\_feature}, \text{time\_emb}) $$
2.  **Mask Computation**: Determine which regions are dynamic [S1, S2, unofficial].
    *   If `static_mlp` is enabled: $\text{mask} = \text{static\_mlp}(\text{hidden})$ [S1, S2, unofficial].
    *   Else if `empty_voxel` is enabled: $\text{mask} = \text{empty\_voxel}(\text{rays\_pts\_emb}[:, :3])$ [S1, S2, unofficial].
    *   Else: $\text{mask} = \mathbf{1}$ (all dynamic) [S1, S2, unofficial].
3.  **Position Deformation**:
    *   If `no_dx` is false: Compute offset $\Delta \mu = \text{pos\_deform}(\text{hidden})$ [S1, S2, unofficial]. Update positions: $\text{pts} = \text{rays\_pts\_emb}[:, :3] \odot \text{mask} + \Delta \mu$ [S1, S2, unofficial].
    *   If `no_dx` is true: $\text{pts} = \text{rays\_pts\_emb}[:, :3] \odot \text{mask}$ [G].
4.  **Scale Deformation**:
    *   If `no_ds` is false: Compute offset $\Delta s = \text{scales\_deform}(\text{hidden})$ [S1, S2, unofficial]. Update scales: $\text{scales} = \text{scales\_emb}[:, :3] \odot \text{mask} + \Delta s$ [S1, S2, unofficial].
    *   If `no_ds` is true: $\text{scales} = \text{scales\_emb}[:, :3] \odot \text{mask}$ [G].
5.  **Opacity Deformation**:
    *   If `no_do` is false: Compute offset $\Delta \alpha = \text{opacity\_deform}(\text{hidden})$ [S1, S2, unofficial]. Update opacity: $\text{opacity} = \text{opacity\_emb}[:, :1] \odot \text{mask} + \Delta \alpha$ [S1, S2, unofficial].
    *   If `no_do` is true: $\text{opacity} = \text{opacity\_emb}[:, :1] \odot \text{mask}$ [G].
6.  **SH Deformation**:
    *   If `no_dshs` is false: Compute offset $\Delta C = \text{shs\_deform}(\text{hidden})$ [S1, S2, unofficial]. Reshape $\Delta C$ to $[N, 16, 3]$ (assuming 16 SH bands and 3 RGB channels) [S1, S2, unofficial]. Update SHs: $\text{shs} = \text{shs\_emb} \odot \text{mask}.\text{unsqueeze}(-1) + \Delta C$ [S1, S2, unofficial].
    *   If `no_dshs` is true: $\text{shs} = \text{shs\_emb} \odot \text{mask}.\text{unsqueeze}(-1)$ [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def deform_dynamic(hidden, rays_pts_emb, scales_emb, opacity_emb, shs_emb, args):
    """
    Applies time-dependent deformation to canonical Gaussian parameters.
    
    Args:
        hidden: Tensor of shape [N, D_hidden], output of query_time network.
        rays_pts_emb: Tensor of shape [N, 3] or [N, D_pos], canonical positions/features.
        scales_emb: Tensor of shape [N, 3], canonical scales.
        opacity_emb: Tensor of shape [N, 1], canonical opacities.
        shs_emb: Tensor of shape [N, K], canonical SH coefficients.
        args: Object containing boolean flags: static_mlp, empty_voxel, no_dx, no_ds, no_do, no_dshs.
              and callable attributes: static_mlp, empty_voxel, pos_deform, scales_deform, 
              opacity_deform, shs_deform.
        
    Returns:
        pts: Deformed positions [N, 3].
        scales: Deformed scales [N, 3].
        opacity: Deformed opacities [N, 1].
        shs: Deformed SH coefficients [N, K].
    """
    # 1. Compute Mask
    if args.static_mlp:
        mask = args.static_mlp(hidden)
    elif args.empty_voxel:
        # Assuming empty_voxel takes raw 3D coordinates
        mask = args.empty_voxel(rays_pts_emb[:, :3])
    else:
        # Standard tensor operation: create a tensor of ones matching the shape of opacity_emb[:, 0], then add a trailing dimension
        mask = torch.ones_like(opacity_emb[:, 0]).unsqueeze(-1)
    
    # 2. Position Deformation
    if not args.no_dx:
        dx = args.pos_deform(hidden)
        pts = rays_pts_emb[:, :3] * mask + dx
    else:
        pts = rays_pts_emb[:, :3] * mask
        
    # 3. Scale Deformation
    if not args.no_ds:
        ds = args.scales_deform(hidden)
        scales = scales_emb[:, :3] * mask + ds
    else:
        scales = scales_emb[:, :3] * mask
        
    # 4. Opacity Deformation
    if not args.no_do:
        do = args.opacity_deform(hidden)
        opacity = opacity_emb[:, :1] * mask + do
    else:
        opacity = opacity_emb[:, :1] * mask
        
    # 5. SH Deformation
    if not args.no_dshs:
        dshs = args.shs_deform(hidden)
        # Reshape to [N, 16, 3] if necessary, assuming standard 3rd order SH
        dshs = dshs.reshape([shs_emb.shape[0], 16, 3])
        shs = shs_emb * mask.unsqueeze(-1) + dshs
    else:
        shs = shs_emb * mask.unsqueeze(-1)
        
    return pts, scales, opacity, shs
```

### Parameters
*   `no_dx`, `no_ds`, `no_do`, `no_dshs`: Boolean flags to disable specific deformation heads [S1, S2, unofficial].
*   `static_mlp`, `empty_voxel`: Boolean flags to enable masking [S1, S2, unofficial].
*   `grid_pe`: Integer indicating if positional encoding is applied to grid features [S2, unofficial].

### Edge Cases and Pitfalls
*   **Precision**: Deformation offsets are additive. If the network outputs large offsets, they may cause numerical instability in rasterization if primitives move significantly outside their expected bounds [G].
*   **Boundaries**: The mask acts as a switch. If the mask is not properly normalized, it may cause artifacts at the boundary between static and dynamic regions [G].
*   **Degenerate Input**: If inputs contain NaNs or Inf, the deformation network will propagate these errors [G].

## Subtopics

### [Surface-Preserving Kernel Adaptation](19023-surface-preserving-kernel-adaptation.md)
Surface-Preserving Kernel Adaptation is a method for updating 3D Gaussian kernels after a deformation field has been applied to their means, ensuring that the kernels maintain their original surface coverage on the deformed geometry. It solves the problem of "spike-like" artifacts that arise when naive local affine transformations are estimated from partial neighborhoods, which fail to represent the transformation of the entire occupancy region. It sets itself apart from prior works that use geometric proxies like bounding scales or splitting by operating in a proxy-free scenario, directly adapting the kernel parameters to preserve the underlying surface manifold.

### [Relative Mesh Deformation Network](20228-relative-mesh-deformation-network.md)
The Relative Mesh Deformation Network (RMD-Net) refines dynamic mesh deformations by learning motion priors from video data. It predicts the relative displacement between a coarse guide mesh and a refined mesh, ensuring the underlying mesh structure accurately drives associated 3D Gaussians. Unlike rigid facet-anchoring methods, it operates within a system that allows Gaussians to roam on the mesh surface, adjusting their logical coordinates in response to mesh changes.

### Non-rigid Deformation Field for CAD Warping
A specific application of the deformation network used in CADSplat to warp canonical CAD shapes onto physical observations [S3, unofficial]. It uses an 8-layer MLP (width 256, ReLU activation) with a skip connection at the middle layer (input injected into layers 5-8) to predict position offsets $\Delta \mu = D_\theta(\gamma(\mu))$ from canonical splat positions $\mu$ [S3, unofficial]. It is enabled between 3,000 and 6,000 iterations to allow gradual "wrapping" of the CAD silhouette onto the observed mask, providing an interpretable record of shape deviations for automated inspection [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [G].
*   **Memory Complexity**: Not given in the sources [G].
*   **Strengths**: Flexible, differentiable, and integrates seamlessly with standard 3DGS pipelines. Supports per-attribute deformation (position, scale, opacity, SH) [S1, S2, unofficial].
*   **Limitations**: Requires training data with temporal correspondence [G]. May struggle with large, non-rigid deformations if the MLP capacity is insufficient or if the temporal sampling is sparse [G].
*   **When to use**: Dynamic scenes with smooth deformations [G].
*   **When not to use**: Scenes with discontinuous, topological changes or extremely high-frequency temporal variations that exceed the network's representational capacity [G].

## Background
The Deformation Network (Dynamic) is a core component of dynamic radiance fields, extending static representations to 4D by introducing time-dependent deformation fields [S1, S2, unofficial]. It is used in CADSplat to warp canonical CAD models onto physical objects [S3, unofficial].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
[S3] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
