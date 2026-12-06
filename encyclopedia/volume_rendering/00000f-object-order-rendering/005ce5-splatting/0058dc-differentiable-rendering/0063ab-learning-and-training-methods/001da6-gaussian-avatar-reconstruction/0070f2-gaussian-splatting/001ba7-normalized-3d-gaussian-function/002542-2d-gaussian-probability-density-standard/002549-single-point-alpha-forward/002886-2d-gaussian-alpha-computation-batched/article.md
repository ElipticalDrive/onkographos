# 2D Gaussian Alpha Computation (Batched)

Also called: Alpha Computation, Batched Gaussian Alpha Forward

## Overview
This method computes the alpha values for all $N$ 2D Gaussians across an entire image of resolution $W \times H$ in a single batched operation [S1, unofficial]. It solves the performance bottleneck of evaluating the 2D Gaussian probability density function (PDF) for every Gaussian-pixel pair by leveraging vectorized tensor operations [S1, unofficial]. It sets itself apart from [Single Point Alpha Forward](3478-single-point-alpha-forward.md) by processing the full image plane simultaneously rather than iteratively per pixel, and from [Per-Gaussian Alpha Computation](24180-per-gaussian-alpha-computation.md) by utilizing global meshgrid generation instead of per-gaussian bounding box culling [G].

## How it works
**Inputs:**
- `means_2D`: Tensor of shape $(N, 2)$, containing the 2D mean positions of $N$ Gaussians in screen space [S1, unofficial].
- `cov_2D`: Tensor of shape $(N, 2, 2)$, containing the 2D covariance matrices for each Gaussian [S1, unofficial].
- `opacities`: Tensor of shape $(N,)$, containing the scalar opacity values for each Gaussian [S1, unofficial].
- $W, H$: Integer width and height of the target image [S1, unofficial].

**Outputs:**
- `alphas`: Tensor of shape $(N, H, W)$, containing the computed alpha values for each Gaussian at each pixel [S1, unofficial].

**Data Structures:**
- `points_2D`: Tensor of shape $(W \cdot H, 2)$, containing flattened pixel coordinates [S1, unofficial].
- `power`: Tensor of shape $(N, W \cdot H)$, containing the exponent values of the 2D Gaussian PDF before scaling [S1, unofficial].
- `exp_power`: Tensor of shape $(N, W \cdot H)$, containing the exponential of the power values [S1, unofficial].

**Steps:**
1. **Generate Pixel Grid:** Create a meshgrid of pixel coordinates $(x, y)$ for $x \in [0, W-1]$ and $y \in [0, H-1]$. Flatten these coordinates into a tensor `points_2D` of shape $(W \cdot H, 2)$ [S1, unofficial].
2. **Broadcast Dimensions:** Expand `points_2D` to shape $(1, W \cdot H, 2)$ and `means_2D` to shape $(N, 1, 2)$ to enable broadcasting during distance calculation [S1, unofficial].
3. **Evaluate 2D Gaussian PDF:** Compute the exponent term for the 2D Gaussian function. For each Gaussian $i$ and pixel $j$, calculate:
   $$ \text{power}_{i,j} = -\frac{1}{2} (\mathbf{p}_j - \boldsymbol{\mu}_i)^T \Sigma_i^{-1} (\mathbf{p}_j - \boldsymbol{\mu}_i) $$
   where $\mathbf{p}_j$ is the pixel coordinate, $\boldsymbol{\mu}_i$ is the Gaussian mean, and $\Sigma_i$ is the covariance matrix [G]. The result is stored in `power` of shape $(N, W \cdot H)$ [S1, unofficial].
4. **Compute Exponential:** Calculate the exponential of the power values. To prevent numerical overflow when `power` is positive (which should theoretically not happen for valid Gaussians but may occur due to precision errors), clamp positive values to 0 before exponentiation:
   $$ \text{exp\_power}_{i,j} = \begin{cases} 0.0 & \text{if } \text{power}_{i,j} > 0.0 \\ \exp(\text{power}_{i,j}) & \text{otherwise} \end{cases} $$ [S1, unofficial].
5. **Apply Opacity:** Multiply the exponential term by the Gaussian opacity:
   $$ \alpha_{i,j} = \text{opacities}_i \times \text{exp\_power}_{i,j} $$
   The result `alphas` has shape $(N, W \cdot H)$ [S1, unofficial].
6. **Reshape:** Reshape `alphas` from $(N, W \cdot H)$ to $(N, H, W)$ to match image dimensions [S1, unofficial].
7. **Clamp Maximum:** Clamp all alpha values to a maximum of 0.99 for numerical stability during compositing:
   $$ \alpha_{i,j} = \min(\alpha_{i,j}, 0.99) $$ [S1, unofficial].
8. **Zero Out Negligible Values:** Set alpha values below $1/255.0$ to 0.0 to reduce memory bandwidth and computation in subsequent compositing steps:
   $$ \alpha_{i,j} = \begin{cases} 0.0 & \text{if } \alpha_{i,j} < 1/255.0 \\ \alpha_{i,j} & \text{otherwise} \end{cases} $$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_batched_alphas(means_2D, cov_2D, opacities, W, H):
    """
    Compute batched 2D Gaussian alphas.
    
    Args:
        means_2D: (N, 2) tensor of 2D means
        cov_2D: (N, 2, 2) tensor of 2D covariances
        opacities: (N,) tensor of opacities
        W: int, image width
        H: int, image height
        
    Returns:
        alphas: (N, H, W) tensor of alpha values
    """
    N = means_2D.shape[0]
    
    # Step 1: Create meshgrid of pixel coordinates xs, ys from W, H. Stack and flatten to points_2D of shape (W*H, 2)
    xs = torch.arange(W, device=means_2D.device, dtype=means_2D.dtype)
    ys = torch.arange(H, device=means_2D.device, dtype=means_2D.dtype)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing='ij')
    points_2D = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1) # (W*H, 2)
    
    # Step 2: Expand dimensions: points_2D becomes (1, W*H, 2), means_2D becomes (N, 1, 2)
    points_2D_expanded = points_2D.unsqueeze(0) # (1, W*H, 2)
    means_2D_expanded = means_2D.unsqueeze(1) # (N, 1, 2)
    
    # Step 3: Evaluate 2D Gaussian function: power = G.evaluate_2D(points_2D, means_2D, cov_2D), resulting in shape (N, W*H)
    # G.evaluate_2D computes the quadratic form -0.5 * (p - mu)^T @ cov_inv @ (p - mu) [G]
    diff = points_2D_expanded - means_2D_expanded # (N, W*H, 2)
    cov_inv = torch.linalg.inv(cov_2D) # (N, 2, 2)
    intermediate = torch.bmm(diff, cov_inv) # (N, W*H, 2)
    power = -0.5 * torch.sum(intermediate * diff, dim=-1) # (N, W*H)
    
    # Step 4: Compute exponential term: exp_power = torch.where(power > 0.0, 0.0, torch.exp(power))
    exp_power = torch.where(power > 0.0, torch.tensor(0.0, device=power.device), torch.exp(power))
    
    # Step 5: Multiply by opacity: alphas = opacities.unsqueeze(-1) * exp_power, resulting in shape (N, W*H)
    alphas = opacities.unsqueeze(-1) * exp_power # (N, W*H)
    
    # Step 6: Reshape alphas to (N, H, W)
    alphas = alphas.view(N, H, W)
    
    # Step 7: Clamp alphas to maximum 0.99 for numerical stability: alphas = torch.minimum(alphas, torch.full_like(alphas, 0.99))
    alphas = torch.minimum(alphas, torch.full_like(alphas, 0.99))
    
    # Step 8: Zero out very small alphas: alphas = torch.where(alphas < 1 / 255.0, 0.0, alphas)
    alphas = torch.where(alphas < 1.0 / 255.0, torch.tensor(0.0, device=alphas.device), alphas)
    
    return alphas
```

**Parameters:**
- Clamping threshold: 0.99 [S1, unofficial].
- Zero-out threshold: $1/255.0$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Numerical Overflow:** If the quadratic form is positive due to precision errors, `exp(power)` can overflow. The check `power > 0.0` prevents this [S1, unofficial].
- **Covariance Singularity:** If a covariance matrix is singular, `torch.linalg.inv` will fail. This is not handled in the source code and must be prevented by ensuring valid covariance matrices [G].
- **Memory Usage:** The intermediate tensor `power` has shape $(N, W \cdot H)$, which can be very large for high-resolution images and many Gaussians. This method requires significant VRAM [G].

## Subtopics

### [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md)
Explicit Intersection Alpha Compositing is the final rendering step in the 2D Gaussian Splatting pipeline, responsible for compositing pre-computed alpha values of 2D Gaussians onto the image plane to produce the final color and alpha maps. It solves the problem of efficiently aggregating contributions from multiple Gaussians intersecting the same pixel across multiple cameras by processing explicit intersection pairs $(gaussian\_id, pixel\_id, image\_id)$, allowing for arbitrary intersection patterns and relying on automatic differentiation for the backward pass. It builds on [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md) by handling the ray accumulation logic directly in the framework's tensor operations.

### [DeGS Span Parsing](24315-degs-span-parsing.md)
DeGS Span Parsing is a preprocessing stage in the DeGS architecture that extracts valid row spans from projected 2D Gaussians using analytic ellipse properties, avoiding per-fragment alpha evaluation and coarse bounding box probing. It solves the problem of workload irregularity in hardware-accelerated 3D Gaussian Splatting by decoupling the determination of valid rendering regions from the blending execution. It sets itself apart from its parent [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md) by determining span boundaries without evaluating alpha at every pixel, and from its sibling [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md) by relying on analytic continuity rather than explicit geometric intersection checks.

## Operating characteristics
- **Time Complexity:** $O(N \cdot W \cdot H)$, as every Gaussian is evaluated at every pixel [G].
- **Memory Complexity:** $O(N \cdot W \cdot H)$ for the intermediate `power` and `alphas` tensors [G].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Performance degrades linearly with the number of Gaussians and image resolution. High-resolution images or large scenes with many Gaussians may exceed VRAM limits [G].
- **Strengths:** Simple to implement using standard tensor operations; leverages GPU parallelism effectively for dense evaluation [G].
- **Limitations:** High memory consumption; evaluates Gaussians even in regions where they contribute negligibly (unless combined with culling) [G].
- **When to use:** Small to medium scenes, low to medium resolution, or when simplicity of implementation is prioritized over memory efficiency [G].
- **When not:** Large-scale scenes, high-resolution rendering, or memory-constrained environments [G].

## Background
This method is derived from the implementation details of 3D Gaussian Splatting, specifically the batched alpha computation step used in differentiable rendering pipelines [S1, unofficial]. It is commonly found in educational and unofficial implementations of the technique [S1, unofficial].

## Sources
[S1] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
