# 2D Gaussian Splatting Rendering

Also called: Alpha Compositing for 2D Gaussians, Differentiable 2D Gaussian Rasterizer, front-to-back rendering, volume rendering with Gaussians

## Overview
2D Gaussian Splatting Rendering is a differentiable rasterization technique that reconstructs a 2D image from a set of Gaussian primitives defined by position, covariance, color, and opacity [S1]. It solves the problem of rendering continuous volumetric representations onto a discrete pixel grid by evaluating Gaussian kernels on the pixel grid and compositing them front-to-back [S2, unofficial]. Unlike [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md), which relies on explicit intersection pairs and automatic differentiation for the backward pass, this method computes the forward pass using a closed-form conic representation and a batched cumulative product for transmittance, ensuring no matrix inverses appear in the render path [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `centers` tensor of shape $(N, 2)$ for $(x, y)$ coordinates [S2, unofficial]. `scales` tensor of shape $(N, 2)$ for anisotropic scales $(s_x, s_y)$ [S2, unofficial]. `rotations` tensor of shape $(N, 1)$ containing the 2D rotation angle $\theta$ [S2, unofficial]. `colors` tensor of shape $(N, 3)$ for RGB values [S2, unofficial]. `opacities` tensor of shape $(N, 1)$ for opacity values $\alpha$ [S2, unofficial]. `height` and `width` integers defining the output image dimensions [S3, unofficial]. `background_color` tensor of shape $(3,)$ or $(3, 1, 1)$, defaulting to zeros if None [S2, unofficial].
*   **Output:** `image` tensor of shape $(3, H, W)$ containing the rendered RGB image [S2, unofficial].

**Data Structures:**
The method operates on batched tensors [S2, unofficial]. The core intermediate structure is the weight tensor $W$ of shape $(N, H, W)$, where $W_{i,h,w}$ is the effective alpha value for the $i$-th Gaussian at pixel $(h, w)$ [S2, unofficial].

**Steps:**

1.  **Parameterization and Conic Conversion:**
    Physical parameters are constrained (scales positive, colours and opacity in $[0, 1]$, centres inside the image) [S2, unofficial]. Optimization uses unconstrained raw tensors mapped via sigmoid/softplus activations to respect these constraints [S2, unofficial]. The renderer operates on physical parameters derived from the raw tensors [S2, unofficial]. The oriented scales are converted into the three distinct entries of the inverse covariance matrix (the conic $(a, b, c)$) in closed form [S2, unofficial]. This ensures no matrix inverse appears in the render path [S2, unofficial]. The inverse $\Sigma^{-1}$ is represented by the conic coefficients [G]. For a 2D Gaussian with scale $s_x, s_y$ and rotation $\theta$, the conic coefficients are derived from the rotation matrix $R$ and scale matrix $S$:
    $$ \Sigma = R \begin{bmatrix} s_x^2 & 0 \\ 0 & s_y^2 \end{bmatrix} R^T $$
    $$ \Sigma^{-1} = R \begin{bmatrix} s_x^{-2} & 0 \\ 0 & s_y^{-2} \end{bmatrix} R^T = \begin{bmatrix} a & b \\ b & c \end{bmatrix} $$
    The coefficients $a, b, c$ are computed directly from $s_x, s_y, \theta$ [S2, unofficial].

2.  **Kernel Evaluation:**
    For each Gaussian $i$ and each pixel $(h, w)$, compute the squared Mahalanobis distance:
    $$ d_i^2 = \begin{bmatrix} x_h - x_i \\ y_h - y_i \end{bmatrix}^T \Sigma_i^{-1} \begin{bmatrix} x_h - x_i \\ y_h - y_i \end{bmatrix} $$
    The weight $w_i$ is the Gaussian kernel value:
    $$ w_i = \exp(-0.5 \cdot d_i^2) $$
    This results in a tensor `weights` of shape $(N, H, W)$ [S2, unofficial]. The evidence treats `weights` as the effective alpha used in compositing [S3, unofficial].

3.  **Clamping:**
    Clamp weights $w$ to the range $[0.0, 1.0]$ to handle out-of-range values for cumulative-product transmittance [S2, unofficial].

4.  **Transmittance and Alpha Compositing:**
    Initialize transmittance with `initial_transmittance = torch.ones((1, height, width), device=device, dtype=dtype)` [S3, unofficial]. Compute the complement of weights:
    $$ one\_minus = 1.0 - weights $$
    Compute the inclusive cumulative product of $(1-w)$ along the Gaussian dimension (dim=0):
    $$ cumprod = \prod_{j \le i} (1 - w_j) $$
    In code: `cumulative_transmittance = torch.cumprod(torch.cat([initial_transmittance, remaining_opacity], dim=0), dim=0)` where `remaining_opacity = 1.0 - weights` [S3, unofficial].
    Extract transmittance before each Gaussian ($T_i$) and final transmittance ($T_{final}$):
    $$ T_i = \prod_{j < i} (1 - w_j) $$
    $$ T_{final} = \prod_{j \le N} (1 - w_j) $$
    In code: `transmittance_before = cumulative_transmittance[:-1]` (shape $(N, H, W)$) and `final_transmittance = cumulative_transmittance[-1]` (shape $(1, H, W)$) [S3, unofficial].

5.  **Color Computation:**
    Compute the effective contribution of each Gaussian:
    $$ c_i = T_i \times w_i $$
    In code: `contributions = transmittance_before * weights` [S3, unofficial].
    Expand dimensions for broadcasting:
    `colors_expanded = colors.view(N, 3, 1, 1)` and `contributions_expanded = contributions.unsqueeze(1)` (shape $(N, 1, H, W)$) [S3, unofficial].
    Compute foreground color:
    $$ C_{fg} = \sum_{i=1}^{N} c_i \times color_i $$
    In code: `foreground = torch.sum(contributions_expanded * colors_expanded, dim=0)` (shape $(3, H, W)$) [S3, unofficial].

6.  **Background Contribution:**
    Compute background contribution:
    $$ C_{bg\_contrib} = T_{final} \times C_{bg} $$
    In code: `background = (final_transmittance.unsqueeze(0) * background_color.view(3, 1, 1))` [S3, unofficial].

7.  **Final Image:**
    $$ Image = C_{fg} + C_{bg\_contrib} $$
    In code: `image = foreground + background` [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def render_2d_gaussians(
    centers: torch.Tensor,      # (N, 2)
    scales: torch.Tensor,       # (N, 2)
    rotations: torch.Tensor,    # (N, 1)
    colors: torch.Tensor,       # (N, 3)
    opacities: torch.Tensor,    # (N, 1)
    height: int,
    width: int,
    background_color: torch.Tensor = None
) -> torch.Tensor:
    """
    Render 2D Gaussians using front-to-back alpha compositing.
    """
    device = centers.device
    dtype = centers.dtype
    N = centers.shape[0]
    
    # 1. Handle background color
    if background_color is None:
        background_color = torch.zeros(3, device=device, dtype=dtype)
    if background_color.dim() == 1:
        background_color = background_color.view(3, 1, 1)
        
    # 2. Compute Conic Coefficients (a, b, c) from scales and rotations
    # This step replaces matrix inversion. 
    # For 2D, rotation is a scalar angle theta.
    # Sigma_inv = R * diag(1/sx^2, 1/sy^2) * R^T
    # a = cos^2(theta)/sx^2 + sin^2(theta)/sy^2
    # b = -sin(2*theta)/2 * (1/sx^2 - 1/sy^2)
    # c = sin^2(theta)/sx^2 + cos^2(theta)/sy^2
    
    sx = scales[:, 0] # (N,)
    sy = scales[:, 1] # (N,)
    theta = rotations[:, 0] # (N,)
    
    inv_sx2 = 1.0 / (sx * sx + 1e-6)
    inv_sy2 = 1.0 / (sy * sy + 1e-6)
    
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    sin_2t = torch.sin(2 * theta)
    
    a = cos_t**2 * inv_sx2 + sin_t**2 * inv_sy2
    b = -sin_2t * 0.5 * (inv_sx2 - inv_sy2)
    c = sin_t**2 * inv_sx2 + cos_t**2 * inv_sy2
    
    # Stack conics: (N, 3)
    conics = torch.stack([a, b, c], dim=1)
    
    # 3. Evaluate Gaussian Kernel on Pixel Grid
    # Create pixel grid coordinates
    y_coords = torch.arange(height, device=device, dtype=dtype).unsqueeze(0) # (1, H)
    x_coords = torch.arange(width, device=device, dtype=dtype).unsqueeze(1) # (W, 1)
    
    # Expand to (H, W)
    y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # Centers: (N, 2) -> (N, 1, 1)
    cx = centers[:, 0].view(N, 1, 1)
    cy = centers[:, 1].view(N, 1, 1)
    
    # Differences: (N, H, W)
    dx = x_grid - cx
    dy = y_grid - cy
    
    # Mahalanobis distance: d^2 = a*dx^2 + 2*b*dx*dy + c*dy^2
    weights = torch.exp(-0.5 * (a.view(N, 1, 1) * dx**2 + 2 * b.view(N, 1, 1) * dx * dy + c.view(N, 1, 1) * dy**2))
    
    # 4. Clamp weights
    weights = torch.clamp(weights, 0.0, 1.0)
    
    # 5. Compute Transmittance
    remaining_opacity = 1.0 - weights
    
    initial_transmittance = torch.ones((1, height, width), device=device, dtype=dtype)
    
    cumulative_transmittance = torch.cumprod(torch.cat([initial_transmittance, remaining_opacity], dim=0), dim=0)
    
    transmittance_before = cumulative_transmittance[:-1]
    
    final_transmittance = cumulative_transmittance[-1]
    
    # 6. Compute Contributions
    contributions = transmittance_before * weights
    
    # Expand colors and contributions
    colors_expanded = colors.view(N, 3, 1, 1)
    
    contributions_expanded = contributions.unsqueeze(1)
    
    # Foreground: sum over N
    foreground = torch.sum(contributions_expanded * colors_expanded, dim=0)
    
    # 7. Background Contribution
    bg_contrib = final_transmittance.unsqueeze(0) * background_color.view(3, 1, 1)
    
    # 8. Final Image
    image = foreground + bg_contrib
    
    return image
```

**Parameters:**
*   `alpha_i`: Opacity of the $i$-th Gaussian [S1]. In the implementation, `weights` holds the effective alpha value used for compositing [S3, unofficial].
*   `background_color`: Default is zeros [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Clamping weights to $[0.0, 1.0]$ is necessary to handle out-of-range values for cumulative-product transmittance [S2, unofficial].
*   **Constraints:** Physical parameters are constrained (scales positive, colours and opacity in $[0, 1]$, centres inside the image) [S2, unofficial]. Optimization uses unconstrained raw tensors mapped via sigmoid/softplus [S2, unofficial].
*   **Order Sensitivity:** The rendering is order-sensitive (front-to-back) [S2, unofficial]. Swapping primitives changes the result [S2, unofficial].

## Subtopics

### [LAM Splat Rendering](25061-lam-splat-rendering.md)
A rendering technique that projects 3D Gaussian splats onto a 2D image plane using a front-to-back alpha compositing loop, handling arbitrary camera orientations via yaw rotation and perspective projection. It extends the 2D concept to 3D Gaussians projected into 2D.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot H \cdot W)$, where $N$ is the number of Gaussians and $H, W$ are image dimensions [S2, unofficial]. Each pixel evaluates all Gaussians [S2, unofficial].
*   **Memory Complexity:** $O(N \cdot H \cdot W)$ to store the weight tensor [S2, unofficial]. This can be high for large $N$ and high resolution [G].
*   **Performance:** The method is differentiable and allows gradients to flow through all 9N parameters [S2, unofficial]. It is implemented from scratch in PyTorch for efficiency [S2, unofficial].
*   **Strengths:** No matrix inverses in the render path, closed-form conic representation, differentiable, supports adaptive density control [S2, unofficial].
*   **Limitations:** Memory usage scales linearly with $N$ and image size [S2, unofficial].

## Background
3D Gaussian Splatting was proposed by Kerbl et al. [15] (cited in [S1]) as a method for reconstructing a volume from images using Gaussian primitives [S1]. The 2D variant adapts this line of work to 2D image reconstruction, using a differentiable rasterizer to optimize Gaussian parameters to fit images [S2, unofficial]. The method is used in datasets like MNIST, FashionMNIST, CIFAR10, Olivetti faces, and STL-10 [S2, unofficial].

## Sources
[S1] GASP: Gaussian Avatars with Synthetic Priors, https://core.ac.uk/works/391772068, fetched 2026-11-03
[S2] mohammedawad99/2d-gaussian-splatting-pca-init, https://github.com/mohammedawad99/2d-gaussian-splatting-pca-init, fetched 2026-11-05 (unofficial)
[S3] Nell-Kh/gaussian-splatting-2d-eigengs, https://github.com/Nell-Kh/gaussian-splatting-2d-eigengs, fetched 2026-11-08 (unofficial)
