# Deformation Network (Dynamic)
## Overview
The Deformation Network (Dynamic) models temporal dynamics in 3D Gaussian Splatting by predicting time-dependent deformations for Gaussian attributes [S1, unofficial]. It sets itself apart from sibling methods like Dynamic Object Embedding by applying explicit displacement fields to the Gaussian parameters rather than relying on static scene embeddings or separate dynamic object tracking [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray-point embeddings `rays_pts_emb` (containing 3D coordinates), pre-computed Gaussian attributes `scales_emb`, `rotations_emb`, `opacity_emb`, and `shs_emb` (Spherical Harmonics coefficients), and time embeddings `time_feature` and `time_emb` [S1, unofficial].
*   **Outputs:** Deformed Gaussian attributes (`means3D_final`, `scales_final`, `opacity_final`, `shs_final`) ready for rasterization [S1, unofficial].

**Data Structures:**
*   `rays_pts_emb`: Tensor of shape $[N, D_{pts}]$, where $N$ is the number of Gaussian points and $D_{pts}$ includes spatial coordinates and embeddings [S1, unofficial].
*   `scales_emb`: Tensor of shape $[N, 3]$ [S1, unofficial].
*   `rotations_emb`: Tensor passed to the time-query network [S1, unofficial].
*   `opacity_emb`: Tensor of shape $[N, 1]$ [S1, unofficial].
*   `shs_emb`: Tensor of shape $[N, 16, 3]$ for degree-2 SH coefficients [S1, unofficial].
*   `time_emb`: Scalar or tensor representing normalized time $t \in [0, 1]$ [G].

**Parameters:**
*   `args.static_mlp`: Boolean flag. If true, uses a static MLP to compute a mask [S1, unofficial].
*   `args.empty_voxel`: Boolean flag. If true, uses empty voxel queries for masking [S1, unofficial].
*   `args.no_dx`: Boolean flag. If false, predicts position deformation [S1, unofficial].
*   `args.no_ds`: Boolean flag. If false, predicts scale deformation [S1, unofficial].
*   `args.no_do`: Boolean flag. If false, predicts opacity deformation [S1, unofficial].
*   `args.no_dshs`: Boolean flag. If false, predicts SH deformation [S1, unofficial].

**Steps:**
1.  **Query Time-Dependent Features:** Compute a hidden representation by passing spatial, scale, rotation, and time embeddings through a time-query network $\Psi_t$ [S1, unofficial].
    $$ \text{hidden} = \Psi_t(\text{rays\_pts\_emb}, \text{scales\_emb}, \text{rotations\_emb}, \text{time\_feature}, \text{time\_emb}) $$
2.  **Compute Mask:** Determine a mask $m$ to distinguish static from dynamic regions or handle empty space [S1, unofficial].
    *   If `args.static_mlp` is true: $m = \text{StaticMLP}(\text{hidden})$ [S1, unofficial].
    *   Else if `args.empty_voxel` is true: $m = \text{empty\_voxel}(\text{rays\_pts\_emb}[:, :3])$ [S1, unofficial].
    *   Else: $m = \mathbf{1}$ (all ones tensor matching the batch dimension of `opacity_emb`, unsqueezed to $[N, 1]$) [S1, unofficial].
3.  **Deform Position:** If `args.no_dx` is false, predict displacement $\Delta x$ and update means [S1, unofficial].
    $$ \Delta x = \text{PosDeform}(\text{hidden}) $$
    $$ \mathbf{c}_{\text{new}} = \mathbf{c}_{\text{old}} \cdot m + \Delta x $$
4.  **Deform Scale:** If `args.no_ds` is false, predict scale change $\Delta s$ and update scales [S1, unofficial].
    $$ \Delta s = \text{ScalesDeform}(\text{hidden}) $$
    $$ \mathbf{s}_{\text{new}} = \mathbf{s}_{\text{old}} \cdot m + \Delta s $$
5.  **Deform Opacity:** If `args.no_do` is false, predict opacity change $\Delta \alpha$ and update opacity [S1, unofficial].
    $$ \Delta \alpha = \text{OpacityDeform}(\text{hidden}) $$
    $$ \alpha_{\text{new}} = \alpha_{\text{old}} \cdot m + \Delta \alpha $$
6.  **Deform SH Coefficients:** If `args.no_dshs` is false, predict SH changes $\Delta \text{SH}$ and update coefficients [S1, unofficial].
    $$ \Delta \text{SH} = \text{SHSDeform}(\text{hidden}).\text{reshape}([N, 16, 3]) $$
    $$ \text{SH}_{\text{new}} = \text{SH}_{\text{old}} \cdot m_{\text{unsqueeze}} + \Delta \text{SH} $$
7.  **Rasterize:** Pass the final deformed attributes to the rasterizer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deform_gaussians(rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, time_feature, time_emb, args):
    # 1. Query time-dependent features
    hidden = query_time(rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb)
    
    # 2. Compute mask for static vs dynamic regions
    if args.static_mlp:
        mask = static_mlp(hidden)
    elif args.empty_voxel:
        mask = empty_voxel(rays_pts_emb[:, :3])
    else:
        mask = torch.ones_like(opacity_emb[:, 0]).unsqueeze(-1)
        
    # 3. Compute position deformation
    if not args.no_dx:
        dx = pos_deform(hidden)
        means3D = rays_pts_emb[:, :3] * mask + dx
    else:
        means3D = rays_pts_emb[:, :3]
        
    # 4. Compute scale deformation
    if not args.no_ds:
        ds = scales_deform(hidden)
        scales = scales_emb[:, :3] * mask + ds
    else:
        scales = scales_emb[:, :3]
        
    # 5. Compute opacity deformation
    if not args.no_do:
        do = opacity_deform(hidden)
        opacity = opacity_emb[:, :1] * mask + do
    else:
        opacity = opacity_emb[:, :1]
        
    # 6. Compute SHS deformation
    if not args.no_dshs:
        dshs = shs_deform(hidden).reshape([shs_emb.shape[0], 16, 3])
        shs = shs_emb * mask.unsqueeze(-1) + dshs
    else:
        shs = shs_emb
        
    # 7. Rasterize
    rendered_image, radii, depth = rasterize_gaussians(
        means3D=means3D,
        shs=shs,
        opacities=opacity,
        scales=scales,
        rotations=rotations_emb
    )
    
    return {
        "render": rendered_image,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth
    }

# Helper definitions representing learned network forward passes [S1, unofficial]
def query_time(pts, scales, rots, time_feat, time_emb):
    # Forward pass through the time-query MLP
    return hidden  # Tensor of shape [N, D_hidden]
def static_mlp(hidden):
    # Forward pass through the static region MLP
    return mask  # Tensor of shape [N, 1]
def empty_voxel(pts):
    # Query empty voxel structure for spatial masking
    return mask  # Tensor of shape [N, 1]
def pos_deform(hidden):
    # Predict position displacement from hidden state
    return dx  # Tensor of shape [N, 3]
def scales_deform(hidden):
    # Predict scale displacement from hidden state
    return ds  # Tensor of shape [N, 3]
def opacity_deform(hidden):
    # Predict opacity displacement from hidden state
    return do  # Tensor of shape [N, 1]
def shs_deform(hidden):
    # Predict SH coefficient displacement from hidden state
    return dshs  # Tensor of shape [N, 48]
def rasterize_gaussians(means3D, shs, opacities, scales, rotations):
    # Standard 3D Gaussian rasterization
    return rendered_image, radii, depth  # Tensor, Tensor, Tensor
def ones_like(tensor):
    return tensor * 0 + 1
```

**Edge Cases and Pitfalls:**
*   **Masking Logic:** The base attributes are multiplied by the mask before adding the deformation offset [S1, unofficial]. If the mask is zero, the base attribute is zeroed and only the deformation offset remains [S1, unofficial].
*   **SH Reshaping:** The SH deformation output must be reshaped to $[N, 16, 3]$ before addition to match input dimensions [S1, unofficial].
*   **Time Normalization:** `time_emb` should be normalized to a consistent range (e.g., $[0, 1]$) across the dataset [G].

## Subtopics

### [Surface-Preserving Kernel Adaptation](19023-surface-preserving-kernel-adaptation.md)
A method for updating 3D Gaussian kernels after a deformation field has been applied to their means, ensuring that the kernels maintain their original surface coverage on the deformed geometry. It solves the problem of "spike-like" artifacts that arise when naive local affine transformations are estimated from partial neighborhoods, which fail to represent the transformation of the entire occupancy region. It sets itself apart from prior works that use geometric proxies like bounding scales or splitting by operating in a proxy-free scenario, directly adapting the kernel parameters to preserve the underlying surface manifold.

### [Relative Mesh Deformation Network](20228-relative-mesh-deformation-network.md)
The Relative Mesh Deformation Network (RMD-Net) refines dynamic mesh deformations by learning motion priors from video data. It predicts the relative displacement between a coarse guide mesh and a refined mesh, ensuring the underlying mesh structure accurately drives associated 3D Gaussians. Unlike rigid facet-anchoring methods, it operates within a system that allows Gaussians to roam on the mesh surface, adjusting their logical coordinates in response to mesh changes.

### Non-rigid Deformation Field for CAD Warping
A learnable non-rigid deformation field that warps the canonical CAD shape onto physical observations to correct shape discrepancies [S2, unofficial]. Choose when anchoring 3D Gaussian primitives to a CAD mesh surface and jointly optimizing the deformation field with 3DGS parameters and camera registration [S2, unofficial]. The network $D_\theta$ is an 8-layer MLP with width 256, ReLU activations, and a skip connection injecting the input into layers 5–8 [S2, unofficial]. It takes canonical splat position $\mu$ through sinusoidal positional encoding $\gamma(\mu)$, predicts offset $\Delta\mu = D_\theta(\gamma(\mu))$, and computes final position $\mu' = \mu + \Delta\mu$ [S2, unofficial]. The deformation network is enabled between 3,000 and 6,000 iterations to allow gradual wrapping of the CAD silhouette onto the observed mask [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of Gaussians $N$ for the deformation network forward pass, plus the standard rasterization cost [S1, unofficial]. The deformation network query is typically a small MLP [G].
*   **Memory Complexity:** Requires storing the deformation network weights and the additional deformation fields for position, scale, opacity, and SH [S1, unofficial]. This increases memory usage compared to static 3DGS [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Allows for continuous time interpolation and smooth animation of Gaussian attributes [G].
*   **Limitations:** Performance depends on the capacity of the deformation network [G].
*   **When to use:** When animating dynamic scenes with continuous motion is required [G].
*   **When not to use:** For static scenes or when computational resources are severely limited [G].

## Background
The implementation details are provided in the unofficial 4DGS repository [S1, unofficial]. It builds on the principles of dynamic 3D Gaussian Splatting, where time is treated as an additional input to predict attribute variations [S1, unofficial].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
