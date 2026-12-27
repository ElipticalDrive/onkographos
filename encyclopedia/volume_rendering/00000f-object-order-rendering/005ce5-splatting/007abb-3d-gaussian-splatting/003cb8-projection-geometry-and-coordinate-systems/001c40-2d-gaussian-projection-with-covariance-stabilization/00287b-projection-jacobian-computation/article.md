# Projection Jacobian Computation

Also called: perspective projection Jacobian

## Overview
Computes the $2 \times 3$ Jacobian matrix of the perspective projection function with respect to 3D coordinates, used for linearizing the projection of 3D Gaussians into screen space [S1, unofficial]. It builds on [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md), which computes the 2D screen-space covariance matrix and its inverse for a 3D Gaussian splat, ensuring numerical stability by adding a small epsilon to the diagonal to guarantee positive definiteness [G].

## How it works
**Inputs:**
- `means_3D`: Tensor of shape $(N, 3)$ containing the 3D mean positions of $N$ Gaussians [S1, unofficial].
- `camera`: A camera object providing focal lengths, image dimensions, and a view transform [S1, unofficial].
- `img_size`: Tuple $(W, H)$ representing image width and height [S1, unofficial].

**Outputs:**
- `J`: Tensor of shape $(N, 2, 3)$ containing the Jacobian matrix for each Gaussian [S1, unofficial].

**Data Structures:**
- `J`: A dense tensor initialized to zeros. No bit-packing is used; standard floating-point representation is assumed [G].

**Steps:**
1. **Validate Camera Space:** Check if the camera is in NDC (Normalized Device Coordinates) mode. If `camera.in_ndc()` is true, raise a `RuntimeError` [S1, unofficial].
2. **Extract Parameters:** Extract focal lengths: $f_x, f_y = \text{camera.focal\_length.flatten()}$ [S1, unofficial]. Extract image dimensions: $W, H = \text{img\_size}$ [S1, unofficial].
3. **Transform to View Space:** Transform 3D means to view space: $\mathbf{t} = \text{view\_transform.transform\_points}(\text{means\_3D})$ [S1, unofficial]. Extract view-space coordinates: $t_x, t_y, t_z = \mathbf{t}[:, 0], \mathbf{t}[:, 1], \mathbf{t}[:, 2]$ [S1, unofficial]. Compute squared depth: $t_z^2 = t_z \cdot t_z$ [S1, unofficial].
4. **Compute FOV Limits:** Calculate half-tangent of the field of view: $\text{half\_tan\_fov\_x} = 0.5 \cdot W / f_x$ and $\text{half\_tan\_fov\_y} = 0.5 \cdot H / f_y$ [S1, unofficial]. Apply a safety margin multiplier (1.3) to define clamping limits: $\text{lim\_x} = 1.3 \cdot \text{half\_tan\_fov\_x}$ and $\text{lim\_y} = 1.3 \cdot \text{half\_tan\_fov\_y}$ [S1, unofficial]. This margin stabilizes computation near frustum edges [S1, unofficial].
5. **Clamp Normalized Coordinates:** To prevent division by zero or extreme values when points are near or behind the camera, clamp the normalized coordinates $(t_x/t_z, t_y/t_z)$: $t_x^{\text{clamp}} = \text{clamp}(t_x / t_z, -\text{lim\_x}, \text{lim\_x}) \cdot t_z$ and $t_y^{\text{clamp}} = \text{clamp}(t_y / t_z, -\text{lim\_y}, \text{lim\_y}) \cdot t_z$ [S1, unofficial]. Use $t_x^{\text{clamp}}$ and $t_y^{\text{clamp}}$ for subsequent Jacobian calculations [S1, unofficial].
6. **Initialize Jacobian:** Create tensor `J` of shape $(N, 2, 3)$ initialized to zeros [S1, unofficial].
7. **Fill Jacobian Entries:** The Jacobian matrix $J$ for each Gaussian is defined as:
   $$ J = \begin{bmatrix} \frac{f_x}{t_z} & 0 & -\frac{f_x t_x^{\text{clamp}}}{t_z^2} \\ 0 & \frac{f_y}{t_z} & -\frac{f_y t_y^{\text{clamp}}}{t_z^2} \end{bmatrix} $$
   Assign values:
   - $J[:, 0, 0] = f_x / t_z$ [S1, unofficial].
   - $J[:, 1, 1] = f_y / t_z$ [S1, unofficial].
   - $J[:, 0, 2] = -(f_x \cdot t_x^{\text{clamp}}) / t_z^2$ [S1, unofficial].
   - $J[:, 1, 2] = -(f_y \cdot t_y^{\text{clamp}}) / t_z^2$ [S1, unofficial].
   All other entries remain zero [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_projection_jacobian(means_3D, camera, img_size):
    """
    Computes the 2x3 Jacobian matrix of the perspective projection function.
    
    Args:
        means_3D: Tensor of shape (N, 3) with 3D mean positions.
        camera: Object with methods in_ndc(), focal_length, and view_transform.
        img_size: Tuple (W, H) of image dimensions.
        
    Returns:
        J: Tensor of shape (N, 2, 3) containing the Jacobian matrices.
    """
    # Step 1: Validate Camera Space
    if camera.in_ndc():
        raise RuntimeError("Camera must not be in NDC mode for perspective projection Jacobian computation.")
    
    # Step 2: Extract Parameters
    fx, fy = camera.focal_length.flatten()
    W, H = img_size
    
    # Step 3: Transform to View Space
    means_view_space = camera.view_transform.transform_points(means_3D)
    tx = means_view_space[:, 0]
    ty = means_view_space[:, 1]
    tz = means_view_space[:, 2]
    tz2 = tz * tz
    
    # Step 4: Compute FOV Limits
    half_tan_fov_x = 0.5 * W / fx
    half_tan_fov_y = 0.5 * H / fy
    lim_x = 1.3 * half_tan_fov_x
    lim_y = 1.3 * half_tan_fov_y
    
    # Step 5: Clamp Normalized Coordinates
    tx = torch.clamp(tx / tz, -lim_x, lim_x) * tz
    ty = torch.clamp(ty / tz, -lim_y, lim_y) * tz
    
    # Step 6: Initialize Jacobian
    N = means_3D.shape[0]
    J = torch.zeros((N, 2, 3), dtype=means_3D.dtype, device=means_3D.device)
    
    # Step 7: Fill Jacobian Entries
    J[:, 0, 0] = fx / tz
    J[:, 1, 1] = fy / tz
    J[:, 0, 2] = -(fx * tx) / tz2
    J[:, 1, 2] = -(fy * ty) / tz2
    
    return J
```

**Parameters:**
- **FOV Safety Margin:** 1.3 multiplier applied to half-tan-FOV limits to clamp normalized coordinates and stabilize Jacobian computation near frustum edges [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** Division by $t_z$ can cause instability if points are at or behind the camera. Clamping normalized coordinates mitigates extreme values [S1, unofficial].
- **NDC Mode:** The method raises an error if the camera is in NDC mode, as it relies on standard perspective projection parameters [S1, unofficial].

## Subtopics

### Per-Pixel Jacobian Evaluation
A variant where the Jacobian is evaluated at each ray–splat intersection point rather than at the surfel center, yielding a per-pixel MIP kernel that is maximally accurate but computationally expensive [S2, unofficial]. It computes the full $2 \times 2$ Jacobian at every covered pixel, computes the outer product of the Jacobian, and computes the matrix inverse at every covered pixel [S2, unofficial]. Rendering time is 65 ms per frame, which is a ~1.3x overhead relative to the center-precomputed method and a ~55% increase over the unfiltered baseline [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The center-precomputed method is $O(N)$ where $N$ is the number of Gaussians, as the Jacobian is computed once per Gaussian [G]. The per-pixel variant is significantly more expensive, requiring per-intersection arithmetic [S2, unofficial].
- **Memory Complexity:** $O(N)$ for storing the Jacobian tensor of shape $(N, 2, 3)$ [G].
- **Measured Performance:** The per-pixel Jacobian evaluation renders in 65 ms per frame, a ~1.3x overhead relative to the 3DSS center-precomputed method and a ~55% increase over the unfiltered baseline [S2, unofficial].
- **Strengths:** Provides a linearization of the projection function necessary for differentiable rendering and covariance transformation [S1, unofficial]. Clamping ensures numerical stability near frustum edges [S1, unofficial].
- **Limitations:** The center-precomputed approximation may introduce errors for large Gaussians or near frustum edges, though differences are often confined to isolated pixels [S2, unofficial].
- **When to Use:** Use the center-precomputed method for standard Gaussian Splatting rendering where performance is critical and visual differences are negligible [G]. Use the per-pixel variant when maximal accuracy for MIP filtering is required and performance overhead is acceptable [S2, unofficial].

## Background
The method originates from the implementation of 3D Gaussian Splatting, specifically in the context of differentiable rendering and projection of 3D Gaussians into 2D screen space [S1, unofficial]. It is a core component of the rendering pipeline that enables the computation of screen-space covariance matrices for splatting [G]. The specific implementation details, including the FOV clamping strategy, are documented in unofficial repositories and papers related to 3D Gaussian Splatting and its variants [S1, unofficial][S2, unofficial].

## Sources
[S1] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S2] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
