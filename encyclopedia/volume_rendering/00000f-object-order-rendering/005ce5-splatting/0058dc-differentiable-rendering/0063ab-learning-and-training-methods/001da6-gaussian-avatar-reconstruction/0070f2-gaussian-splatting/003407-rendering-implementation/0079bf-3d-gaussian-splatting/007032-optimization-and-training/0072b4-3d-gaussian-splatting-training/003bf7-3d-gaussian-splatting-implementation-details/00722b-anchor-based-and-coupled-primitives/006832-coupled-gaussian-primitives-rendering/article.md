# Coupled Gaussian Primitives Rendering

Also called: Anchor-Coupled Primitive Rendering, CompGS rendering

## Overview
Coupled Gaussian Primitives Rendering is a compact scene representation method that maps a fixed budget of $N$ anchor primitives to a larger set of $M$ coupled Gaussian primitives ($M \gg N$) using a neural network [S1, unofficial]. It solves the trade-off between representation capacity and memory efficiency by storing base anchor attributes and deriving detailed variations on the fly [S1, unofficial]. Unlike sibling methods that augment anchor features with statistical covariances [13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md] or cross-anchor attention [21327-anchor3dgs.md], this method predicts coupled primitives directly from anchor features and applies a coupled mask for visibility [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Anchor primitives: $N$ Gaussians defined by means $\mu_a \in \mathbb{R}^3$, scaling factors $s_a \in \mathbb{R}^3$ (stored as `scaling_factors_before_exp`), rotations $q_a \in \mathbb{R}^4$ (quaternions), reference features $F_{ref} \in \mathbb{R}^{N \times C}$, and residual features $F_{res} \in \mathbb{R}^{N \times K \times D}$ [S1, unofficial].
- Camera parameters: View matrix $V \in \mathbb{R}^{4 \times 4}$, projection matrix $P \in \mathbb{R}^{4 \times 4}$, camera center $c \in \mathbb{R}^3$, image dimensions $H, W$, and field of view tangents $\tan(\theta_x/2), \tan(\theta_y/2)$ [S1, unofficial].
- Network parameters: A neural network $Net$ that maps anchor features to coupled primitive attributes [S1, unofficial].

**Outputs:**
- Rendered image $I \in \mathbb{R}^{3 \times H \times W}$ and metadata including projected means, visibility masks, coupled primitive masks, and compression metrics (bpp) [S1, unofficial].

### Data Structures
The method maintains parameters in a `GaussianParameters` object containing `means` $(N, 3)$, `scales_before_exp` $(N, 6)$, `rotations` $(N, 4)$, `ref_feats` $(N, C)$, `res_feats` $(N, K, D)$, `accumulated_grads` $(N, 1)$, `coupled_denorm` $(N \times K, 1)$, `accumulated_opacities` $(N, 1)$, and `anchor_denorm` $(N, 1)$ [S1, unofficial].
The `RenderSettings` object contains `image_height`, `image_width`, `tanfovx`, `tanfovy`, `viewmatrix`, `projmatrix`, `campos`, and `background_color` (default black) [S1, unofficial].

### Numbered Steps
1. **Rasterizer Initialization:** Initialize rasterizer settings with image dimensions, FOV tangents, background color, scale modifier, view/projection matrices, camera position, `sh_degree=1`, and `prefiltered=False` [S1, unofficial].
2. **Visibility Filtering:** Project anchor means to 2D and compute radii; create a boolean mask `anchor_primitive_visible_mask` where radii $> 0$ [S1, unofficial].
3. **Feature Filtering:** Filter `means`, `scales_before_exp`, `ref_feats`, and `res_feats` using `anchor_primitive_visible_mask` to discard invisible anchors [S1, unofficial].
4. **Primitive Prediction:** Pass filtered anchor attributes, `cam_center`, and a quantization skip flag into $Net$; outputs `gaussian_primitives`, `pred_opacities`, `coupled_primitive_mask`, and `bpp` [S1, unofficial].
5. **Projection:** Initialize `projected_means` as a zero tensor with gradient tracking enabled [S1, unofficial].
6. **Rendering:** Call the differentiable rasterizer with the final coupled primitive attributes (`means`, `scales`, `rotations`, `colors`, `opacities`) and `projected_means` [S1, unofficial].
7. **Clamping:** Clamp the rendered image values to $[0, 1]$ [S1, unofficial].
8. **Output:** Return `RenderResults` containing the image, projected means, visibility masks, opacities, scales, masks, and `bpp` [S1, unofficial].

### Formulas
- **Coupled Primitive Derivation:** Final Gaussian attributes are derived from anchor attributes and network predictions, with denormalization applied via `coupled_denorm` [S1, unofficial].
- **Scaling Exponentiation:** Scales are stored as `scales_before_exp` and exponentiated during rasterization: $s_{final} = \exp(s_{before\_exp})$ [S1, unofficial].
- **Alpha Blending:** For each pixel, colors are accumulated as $C_{out} = \sum_{i \in \text{sorted}} c_i \alpha_i \prod_{j < i} (1 - \alpha_j)$, where primitives are sorted by depth [G].

### Parameters
- `voxel_size`: Size of voxels used for initialization and quantization of means [S1, unofficial].
- `derive_factor`: Number of coupled primitives derived from each anchor primitive ($K$) [S1, unofficial].
- `ref_feats_dim`: Dimension of reference features ($C$) [S1, unofficial].
- `ref_hyper_dim`: Dimension of hyper-priors for reference features [S1, unofficial].
- `res_feats_dim`: Dimension of residual features ($D$) [S1, unofficial].
- `res_hyper_dim`: Dimension of hyper-priors for residual features [S1, unofficial].
- `background_color`: Default black $(0, 0, 0)$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Boundaries:** Invisible anchors must be filtered before prediction to avoid wasted computation [S1, unofficial].
- **Degenerate Input:** If `derive_factor` is 1, the method reduces to standard anchor rendering; if $N=0$, no primitives are rendered [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from dataclasses import dataclass

@dataclass
class RenderSettings:
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    background: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    campos: torch.Tensor
    sh_degree: int
    prefiltered: bool

@dataclass
class RenderResults:
    rendered_img: torch.Tensor
    projected_means: torch.Tensor
    visibility_mask: torch.Tensor
    pred_opacities: torch.Tensor
    scales: torch.Tensor
    anchor_primitive_visible_mask: torch.Tensor
    coupled_primitive_mask: torch.Tensor
    bpp: dict

def visible_filter(means3D: torch.Tensor, scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Compute 2D radii for 3D Gaussians."""
    # Standard projection and radius calculation [G]
    return torch.norm(means3D[:, :2], dim=1) * torch.max(scales, dim=1).values

def rasterizer_forward(means3D: torch.Tensor, means2D: torch.Tensor, scales: torch.Tensor,
                       rotations: torch.Tensor, colors_precomp: torch.Tensor,
                       opacities: torch.Tensor, settings: RenderSettings) -> torch.Tensor:
    """Alpha-blend projected Gaussians sorted by depth."""
    sorted_indices = torch.argsort(means2D[:, 2], descending=True)
    rendered_color = settings.background.clone()
    accumulated_alpha = 0.0
    for idx in sorted_indices:
        alpha = opacities[idx]
        c = colors_precomp[idx]
        rendered_color += c * alpha * (1.0 - accumulated_alpha)
        accumulated_alpha += alpha * (1.0 - accumulated_alpha)
    return rendered_color

def coupled_gaussian_rendering(anchor_means, anchor_scales_before_exp, anchor_rotations,
                               anchor_ref_feats, anchor_res_feats, camera_params,
                               network, voxel_size):
    """Render scene using coupled Gaussian primitives."""
    # 1. Initialize Rasterizer Settings
    settings = RenderSettings(
        image_height=camera_params['H'],
        image_width=camera_params['W'],
        tanfovx=camera_params['tanfovx'],
        tanfovy=camera_params['tanfovy'],
        background=torch.tensor([0.0, 0.0, 0.0]),
        scale_modifier=1.0,
        viewmatrix=camera_params['viewmatrix'],
        projmatrix=camera_params['projmatrix'],
        sh_degree=1,
        prefiltered=False,
        campos=camera_params['campos']
    )

    # 2. Prefilter Invisible Anchors
    radii_pure = visible_filter(
        means3D=anchor_means,
        scales=torch.exp(anchor_scales_before_exp[:, :3]),
        rotations=anchor_rotations
    )
    anchor_primitive_visible_mask = radii_pure > 0

    # 3. Feature Filtering
    valid_means = anchor_means[anchor_primitive_visible_mask]
    valid_scales = anchor_scales_before_exp[anchor_primitive_visible_mask]
    valid_ref_feats = anchor_ref_feats[anchor_primitive_visible_mask]
    valid_res_feats = anchor_res_feats[anchor_primitive_visible_mask]

    # 4. Predict Coupled Primitives
    gaussian_primitives, pred_opacities, coupled_primitive_mask, bpp = network(
        means=valid_means,
        scaling_factors_before_exp=valid_scales,
        ref_feats=valid_ref_feats,
        res_feats=valid_res_feats,
        cam_center=camera_params['campos'],
        skip_quant=False
    )

    # 5. Projection
    projected_means = torch.zeros(gaussian_primitives.means.shape, requires_grad=True)

    # 6. Rendering
    rendered_img = rasterizer_forward(
        means3D=gaussian_primitives.means,
        means2D=projected_means,
        scales=gaussian_primitives.scales,
        rotations=gaussian_primitives.rotations,
        colors_precomp=gaussian_primitives.colors,
        opacities=pred_opacities,
        settings=settings
    )

    # 7. Clamping
    rendered_img = torch.clamp(rendered_img, 0.0, 1.0)

    # 8. Output
    return RenderResults(
        rendered_img=rendered_img,
        projected_means=projected_means,
        visibility_mask=radii_pure > 0,
        pred_opacities=pred_opacities,
        scales=gaussian_primitives.scales,
        anchor_primitive_visible_mask=anchor_primitive_visible_mask,
        coupled_primitive_mask=coupled_primitive_mask,
        bpp=bpp
    )
```

## Subtopics

### [SOGS (Second-Order Anchor for Advanced 3D Gaussian Splatting)](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md)
Uses second-order statistics (covariance) to augment anchor features rather than predicting explicit residual offsets. Choose when feature correlation is more important than explicit geometric variation.

### [Anchor3DGS](21327-anchor3dgs.md)
Applies cross-anchor attention and occlusion-aware aggregation to refine anchor features. Choose when global context and occlusion handling are critical for feature quality.

## Operating characteristics
- **Time Complexity:** Dominated by the neural network inference for primitive prediction and the rasterization step [S1, unofficial].
- **Memory Complexity:** Lower than standard 3DGS because only $N$ anchors are stored explicitly, while $M$ coupled primitives are derived on the fly [S1, unofficial].
- **Performance:** Achieves high compression rates (low bpp) while maintaining visual fidelity [S1, unofficial].
- **Strengths:** Compact representation, efficient rendering via custom rasterizer, differentiable training [S1, unofficial].
- **Limitations:** Requires a neural network for prediction, which adds architectural complexity [S1, unofficial].
- **When to Use:** When memory efficiency and compression are priorities, and a neural network overhead is acceptable [S1, unofficial].

## Background
Coupled Gaussian Primitives Rendering was introduced in the CompGS project as a compact 3D Gaussian Splatting implementation [S1, unofficial]. It builds on the principles of anchor-based representations, where a sparse set of anchors is used to generate a denser set of primitives [S1, unofficial].

## Sources
[S1] CompGS, https://github.com/LiuXiangrui/CompGS, fetched 2026-10-27 (unofficial)
