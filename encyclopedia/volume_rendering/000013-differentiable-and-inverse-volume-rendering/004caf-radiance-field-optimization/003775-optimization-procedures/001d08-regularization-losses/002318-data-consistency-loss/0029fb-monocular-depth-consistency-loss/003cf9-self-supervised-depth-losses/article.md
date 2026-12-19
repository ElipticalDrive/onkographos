# Self-Supervised Depth Losses

Also called: Inverse Depth Smoothing Loss

## Overview
Self-Supervised Depth Losses are regularization terms used in differentiable volume rendering to prevent spiky or noisy depth maps by enforcing geometric smoothness consistent with the rendered RGB image [S1, S2]. Unlike standard L1 depth consistency losses that penalize absolute errors, these losses weight the depth derivatives by image gradients, ensuring that depth changes only occur where the RGB image exhibits texture or edges [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered depth map $d$, rendered RGB image $\mathcal{I}$, optional monocular depth estimate $\tilde{D}_{\text{mono}}$, and image resolution $H \times W$ [G].
*   **Outputs:** Scalar loss value $\mathcal{L}_{\text{smooth}}$ [S1, S2].

**Data Structures:**
*   Depth map $d$: Tensor of shape $(H, W)$ [G].
*   RGB image $\mathcal{I}$: Tensor of shape $(H, W, 3)$ [G].
*   Monocular depth $\tilde{D}_{\text{mono}}$: Tensor of shape $(H, W)$ aligned with $d$ [G].

**Formulas:**
The primary formulation, $\mathcal{L}_{\text{smooth}}$, penalizes second-order spatial derivatives of the depth map, weighted by the Laplacian of the RGB image to suppress smoothing in textured regions [S1]:

$$
\mathcal{L}_{\text{smooth}}(d_i) = e^{-\nabla^2 \mathcal{I}(\mathbf{x}_i)} \left( |\partial_{xx} d_i| + |\partial_{xy} d_i| + |\partial_{yy} d_i| \right)
$$

Where:
*   $d_i$ is the depth value at pixel location $\mathbf{x}_i$ [S1].
*   $\nabla^2 \mathcal{I}(\mathbf{x}_i)$ is the Laplacian of the RGB image intensity at $\mathbf{x}_i$ [S1].
*   $\partial_{xx}, \partial_{xy}, \partial_{yy}$ are second-order partial derivatives of the depth map [S1].

An alternative formulation, denoted as $L_{\text{smooth}}$ in self-supervised monocular depth contexts, uses first-order derivatives and incorporates monocular depth estimates [S2]:

$$
L_{\text{smooth}} = \frac{1}{HW} \sum_{r} \left( \|\partial_x \hat{d}\| (e^{-\|\partial_x \mathcal{I}(r)\|} + e^{-\|\partial_x \tilde{D}_{\text{mono}}(r)\|}) + \|\partial_y \hat{d}\| (e^{-\|\partial_y \mathcal{I}(r)\|} + e^{-\|\partial_y \tilde{D}_{\text{mono}}(r)\|}) \right)
$$

Where:
*   $\hat{d}$ is the estimated depth [S2].
*   $\mathcal{I}(r)$ is the RGB image at ray $r$ [S2].
*   $\tilde{D}_{\text{mono}}(r)$ is the monocular depth estimate at ray $r$ [S2].
*   $\partial_x, \partial_y$ are first-order derivatives [S2].

**Parameters:**
*   Weight for $\mathcal{L}_{\text{smooth}}$: Typically set to $0.1$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_smooth_loss(depth_map, rgb_image, use_monocular=False, monocular_depth=None):
    """
    Computes the self-supervised depth smoothing loss.
    
    Args:
        depth_map: Array (H, W), rendered depth.
        rgb_image: Array (H, W, 3), rendered RGB.
        use_monocular: Boolean, if True, uses the variant from [S2].
        monocular_depth: Array (H, W), optional monocular depth estimate.
        
    Returns:
        Scalar loss value.
    """
    H, W = depth_map.shape
    def mean(arr):
        return sum(arr.flatten()) / arr.size

    # Pad boundaries to maintain tensor shape for gradient computation [G]
    d_pad = np.pad(depth_map, 1, mode='edge')
    rgb_pad = np.pad(rgb_image, ((1, 1), (1, 1), (0, 0)), mode='edge')
    mono_pad = np.pad(monocular_depth, 1, mode='edge') if monocular_depth is not None else None

    if use_monocular:
        # [S2] First-order derivative variant
        dx_d = np.abs(d_pad[1:-1, 2:] - d_pad[1:-1, :-2])
        dy_d = np.abs(d_pad[2:, 1:-1] - d_pad[:-2, 1:-1])
        dx_i = np.abs(rgb_pad[1:-1, 2:, :] - rgb_pad[1:-1, :-2, :])
        dy_i = np.abs(rgb_pad[2:, 1:-1, :] - rgb_pad[:-2, 1:-1, :])
        dx_m = np.abs(mono_pad[1:-1, 2:] - mono_pad[1:-1, :-2])
        dy_m = np.abs(mono_pad[2:, 1:-1] - mono_pad[:-2, 1:-1])
        w_x = np.exp(-dx_i) + np.exp(-dx_m)
        w_y = np.exp(-dy_i) + np.exp(-dy_m)
        loss = mean(dx_d * w_x + dy_d * w_y)
    else:
        # [S1] Second-order derivative variant
        laplacian_rgb = (rgb_pad[2:, 1:-1, :] - 2 * rgb_pad[1:-1, 1:-1, :] + rgb_pad[:-2, 1:-1, :]) + \
                        (rgb_pad[1:-1, 2:, :] - 2 * rgb_pad[1:-1, 1:-1, :] + rgb_pad[1:-1, :-2, :])
        dxx = d_pad[2:, 1:-1] - 2 * d_pad[1:-1, 1:-1] + d_pad[:-2, 1:-1]
        dyy = d_pad[1:-1, 2:] - 2 * d_pad[1:-1, 1:-1] + d_pad[1:-1, :-2]
        dxy = (d_pad[2:, 2:] - d_pad[2:, :-2] - d_pad[:-2, 2:] + d_pad[:-2, :-2]) / 4.0
        weight = np.exp(-laplacian_rgb)
        loss = mean(weight * (np.abs(dxx) + np.abs(dxy) + np.abs(dyy)))
        
    return loss
```

**Edge Cases and Pitfalls:**
*   **Gradient Computation:** Using automatic differentiation for high-resolution patches can be computationally expensive, so finite differences are used as an alternative [S1].
*   **Textureless Regions:** The exponential weighting ensures depth smoothing is applied more aggressively in textureless regions and less in textured regions [S1, S2].
*   **Monocular Depth Quality:** If using the monocular variant, noisy monocular depth estimates can introduce artifacts [G].

## Subtopics

### [Gradient-Aware Depth Loss](13424-gradient-aware-depth-loss.md)
A variant that explicitly penalizes gradient discrepancies between rendered and reference depth, weighting by RGB texture complexity to suppress regularization in texture-rich regions.

## Operating characteristics
*   **Time Complexity:** $O(HW)$ per frame, dominated by gradient computations [G].
*   **Memory Complexity:** $O(HW)$ for storing intermediate gradient tensors [G].
*   **Strengths:** Prevents spiky depth artifacts without requiring ground truth depth and ensures depth consistency with RGB semantics [S1].
*   **Limitations:** Relies on the assumption that depth edges align with RGB edges, which may not hold for transparent or reflective surfaces [G].
*   **When to Use:** Training differentiable volume rendering or Gaussian Splatting with only monocular depth priors [S1, S2].

## Background
Originating from the need to regularize depth maps in self-supervised 3D reconstruction, this loss was introduced in NeuralLift-360 [S1] to avoid spiky depth maps generated by inverse rendering. It was later adapted in NeRF-SDP [S2] for efficient generalizable neural radiance fields. The method builds on the idea that depth should be smooth except where the image texture indicates a boundary [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
[S2] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
