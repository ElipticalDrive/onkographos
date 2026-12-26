# Depth from Ray Distance
## Overview
Depth from Ray Distance converts the scalar ray distance $d$ (Euclidean distance from the camera center along the viewing ray) into camera-space depth $z_c$ (distance along the optical axis) [S1]. It solves the coordinate mismatch between differentiable volume rendering outputs, which naturally produce distances along the viewing ray, and standard depth maps or RGB-D sensor expectations [S2]. It sets itself apart from siblings like [Expected Term Rendering](5952-expected-term-rendering.md) and [Median Depth Rendering](8815-median-depth-rendering.md) by providing a direct geometric projection of the ray distance rather than computing statistical moments or threshold crossings of volume density [G].

## How it works
**Inputs and outputs:**
- Input: ray distance $d$ (scalar or tensor of shape $Q$), pixel coordinates $(x, y)$, camera intrinsic matrix $K$ ($3 \times 3$) [S1].
- Output: camera-space depth $z_c$ [S1].

**Data structures:**
- $K$: $3 \times 3$ matrix containing focal lengths $f_x, f_y$ and principal point $c_x, c_y$ [S1].
- $(x, y)$: Pixel coordinates in image space [S1].

**Steps:**
1. Compute the normalized homogeneous coordinate vector $\mathbf{v}_{\text{norm}}$ by applying the inverse camera intrinsics to the pixel coordinates:
   $$
   \begin{bmatrix} x_{\text{tilde}} \\ y_{\text{tilde}} \\ 1 \end{bmatrix} = K^{-1} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
   $$
   This yields the direction vector components $x_{\text{tilde}}$ and $y_{\text{tilde}}$ in the camera coordinate system, normalized such that the $z$-component is $1$ [S1].
2. Calculate the norm of the normalized direction vector:
   $$
   \|\mathbf{v}_{\text{norm}}\| = \sqrt{x_{\text{tilde}}^2 + y_{\text{tilde}}^2 + 1}
   $$
3. Compute the camera-space depth $z_c$ by dividing the ray distance $d$ by this norm:
   $$
   z_c = \frac{d}{\sqrt{x_{\text{tilde}}^2 + y_{\text{tilde}}^2 + 1}}
   $$
   [S1].

**Formulas:**
- $z_c = d / \sqrt{x_{\text{tilde}}^2 + y_{\text{tilde}}^2 + 1}$ [S1].
- Where $z_c$ is the camera-space depth, $d$ is the ray distance, and $(x_{\text{tilde}}, y_{\text{tilde}}, 1)^T = K^{-1}(x, y, 1)^T$ is the normalized homogeneous coordinate derived from pixel coordinates $(x,y)$ and camera matrix $K$ [S1].

**Parameters:**
- Not given in the sources.

**Edge cases and pitfalls:**
- **Precision:** Division by the norm is stable as the norm is always $\ge 1$. However, if $K$ is ill-conditioned, $K^{-1}$ may introduce numerical noise [G].
- **Boundaries:** If pixel coordinates $(x, y)$ are outside the valid image bounds, $x_{\text{tilde}}$ and $y_{\text{tilde}}$ will be large, resulting in a small $z_c$. This is mathematically correct for rays pointing far off-axis, but may require clamping in practice [G].
- **Degenerate input:** If $K$ is singular, $K^{-1}$ is undefined. This is a precondition failure [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def depth_from_ray_distance(d: torch.Tensor, pixel_coords: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Convert ray distance d to camera-space depth z_c.
    
    Args:
        d: Ray distance tensor of shape (Q,) or (H, W).
        pixel_coords: Pixel coordinates tensor of shape (Q, 2) or (H, W, 2) with (x, y).
        K: Camera intrinsic matrix of shape (3, 3).
        
    Returns:
        z_c: Camera-space depth tensor of the same shape as d.
    """
    # Ensure pixel_coords is (..., 2)
    if pixel_coords.dim() == 2:
        x = pixel_coords[:, 0]
        y = pixel_coords[:, 1]
    else:
        x = pixel_coords[..., 0]
        y = pixel_coords[..., 1]
        
    # Compute inverse of camera intrinsics
    K_inv = torch.inverse(K)
    
    # Construct homogeneous vector [x, y, 1]
    homo_coords = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    
    # Apply inverse intrinsics: [x_tilde, y_tilde, 1]
    norm_vec = torch.matmul(homo_coords, K_inv.T)
    
    x_tilde = norm_vec[..., 0]
    y_tilde = norm_vec[..., 1]
    
    # Compute norm of the direction vector
    norm = torch.sqrt(x_tilde**2 + y_tilde**2 + 1.0)
    
    # Compute camera-space depth
    z_c = d / norm
    
    return z_c
```

## Subtopics

### [Expected Term Rendering](5952-expected-term-rendering.md)
Computes the expected termination distance (mean depth) for each ray by integrating the density field along the ray path. It differs from standard volume rendering by outputting a scalar metric representing the mean distance to the first significant density threshold rather than color or density. Choose it when volumetric averaging is required [G].

### [Sigma-Threshold Depth Rendering](5955-sigma-threshold-depth-rendering.md)
Computes a binary mask indicating the sample index where cumulative weight accumulation exceeds a specified density threshold, effectively identifying a 'surface' location along the ray. It differs from Expected Term and Median Depth Rendering by identifying the depth at which accumulated opacity crosses a hard boundary rather than computing statistical moments. Choose it when a sharp, threshold-based surface approximation is needed [G].

### [Median Depth Rendering](8815-median-depth-rendering.md)
Computes the geometric depth of a volume by identifying the sample along a ray where the accumulated transmittance drops to 0.5. It differs from Expected Term Rendering by selecting a specific sample index based on cumulative opacity, providing a sharper, less biased geometric representation sensitive to residual density in free space. Choose it when robustness to empty-region noise is prioritized [G].

### [Robust Depth-Range Estimation](10825-robust-depth-range-estimation.md)
Estimates a robust clipped depth range $[z_{\text{min}}, z_{\text{max}}]$ for binning by sampling visible Gaussians, applying a near-depth shift, and selecting percentiles via exact order statistics. It differs from siblings like Expected Term and Sigma-Threshold Depth Rendering by using exact order statistics instead of histogram approximations for percentile selection, ensuring precise bin boundaries. Choose it when adaptive binning ranges are required [G].

### [UrbanIR Inverse Rendering](16174-urbanir-inverse-rendering.md)
Jointly optimizes a neural scene representation and lighting parameters from monocular video to recover physically plausible albedo, normals, semantics, and shadows. It differs from explicit geometry shadow casting by computing visibility via volume rendering transmittance, ensuring consistency between the learned density field and shadow casting. Choose it for urban inverse rendering tasks requiring shadow and lighting consistency [G].

### [Differentiable Ray Marching (Taichi)](17066-differentiable-ray-marching-taichi.md)
A differentiable volume rendering technique implemented in Taichi using fixed-step ray marching and trilinear interpolation on a 3D density grid. It differs from sibling methods by relying on a fixed-step traversal with explicit alpha accumulation rather than expected terms or thresholding, and uses Taichi's autodiff engine rather than PyTorch. Choose it when Taichi's parallel execution model or PyTorch's adaptive marching is preferred [G].

### RGB-D Mapping Optimization
Optimizes radiance fields using RGB-D sensor color and depth values for supervision [S2]. It differs from pose tracking by treating pose as fixed and optimizing model parameters ($\vec{\sigma}, \vec{c}$) via non-linear optimization of photometric and geometric losses [S2]. Choose it when optimizing radiance fields with known RGB-D poses [S2].

### Camera Pose Tracking via Differentiable Rendering
Estimates camera pose by treating pose as the variable and radiance field parameters as static, performing image-to-model alignment using RGB-D input [S2]. It differs from mapping by optimizing camera position and orientation rather than scene parameters [S2]. Choose it when tracking camera poses against a fixed radiance field [S2].

### Gumbel Depth Perturbations
Aggregates coloring based on depth using Gumbel-Max/Min distributions, resulting in the softmin function [S3]. It differs from no depth perturbations or closest-triangle approaches by being truly continuous [S3]. Choose it when continuous depth-dependent aggregation is required [S3].

### Mode-selection Depth Rendering
Identifies the most significant Gaussian contributing to depth by selecting the depth of the Gaussian with the highest weight [S5]. It differs from mean or median methods by using an arg max operator, which restricts gradient flow to only the highest-weight Gaussian, problematic if closer Gaussians are translucent [S5]. Choose it when mode estimation is preferred over mean or median depth, accepting the gradient limitation [S5].

## Operating characteristics
**Time and memory complexity:**
- Time complexity: $O(1)$ per ray for the conversion itself, assuming $K^{-1}$ is precomputed [G].
- Memory complexity: $O(1)$ auxiliary memory per ray [G].

**Measured performance:**
- Not given in the sources.

**Scaling:**
- Scales linearly with the number of rays $Q$ [G].

**Strengths and limitations:**
- Strengths: Simple, differentiable, and geometrically exact for pinhole cameras [G].
- Limitations: Depends entirely on the accuracy of the ray distance $d$ and camera intrinsics $K$ [S1]. Does not handle multi-path or volumetric scattering directly; it only projects the resulting scalar distance [G].

**When to use it and when not:**
- Use when you have a differentiable renderer that outputs ray distances and need standard depth maps for RGB-D supervision or pose tracking [S2].
- Do not use when you need to account for volumetric averaging (use Expected Term Rendering) or surface thresholding (use Sigma-Threshold Depth Rendering) [G].

## Background
**Origin:**
- The method is derived from the standard pinhole camera model projection equations, adapted for differentiable rendering pipelines [G]. The specific formulation $z_c = d / \sqrt{x_{\text{tilde}}^2 + y_{\text{tilde}}^2 + 1}$ is cited in [S1].

**History and development:**
- The approach is foundational in differentiable rendering systems that integrate with RGB-D sensors, such as those used in RGB-D mapping and tracking [S2].

**Where it is used:**
- Used in RGB-D mapping optimization [S2], camera pose tracking [S2], and as a component in differentiable sphere tracing [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] RGB-D Mapping and Tracking in a Plenoxel Radiance Field, https://doi.org/10.1109/wacv57701.2024.00331, fetched 2026-10-26
[S3] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
[S4] Gradients Computed by Taichi Don't Match Gradients Computed by PyTorch, https://github.com/taichi-dev/taichi/issues/2241, fetched 2026-10-27 (unofficial)
[S5] Sparsegs: Sparse View Synthesis Using 3D Gaussian Splatting, https://doi.org/10.1109/3dv66043.2025.00100, fetched 2026-10-26
