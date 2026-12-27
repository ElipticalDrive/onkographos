# Differentiable 2D Rectangle Rendering via SDF

Also called: PyTorch Differentiable Rendering 2D, SDF-based Rectangle Optimization

## Overview
This method renders 2D rectangles as differentiable silhouettes using Signed Distance Functions (SDFs) to enable gradient-based optimization of geometric parameters (position, rotation) by minimizing the difference between a rendered silhouette and a target image [S1, unofficial]. It explicitly parameterizes the rectangle's geometry (center, rotation, dimensions) rather than tracking a generic ray-marched distance [S1, unofficial].

## How it works
**Inputs:**
- Target image: A 2D tensor representing the desired silhouette [S1, unofficial].
- Image resolution: Width $W$ and Height $H$ (typically 64x64) [S1, unofficial].
- Fixed dimensions: `fixed_width` and `fixed_height` (half-dimensions of the rectangle) [S1, unofficial].
- Optimization parameters: Tensors for `optim_x`, `optim_y` (center coordinates), and optionally `optim_rotation` (angle in radians), all with `requires_grad=True` [S1, unofficial].

**Outputs:**
- Optimized parameters: `optim_x`, `optim_y`, and `optim_rotation` that minimize the loss between the rendered image and the target [S1, unofficial].

**Data Structures:**
- **Coordinate Grids:** `image_x` and `image_y` are 1D tensors of length $W$ and $H$ respectively, ranging from -1 to 1. `image_x_grid` and `image_y_grid` are 2D tensors of shape $(H, W)$ created via `torch.meshgrid(image_y, image_x)` [S1, unofficial].
- **Optimization Variables:** `optim_x`, `optim_y`, `optim_rotation` are PyTorch tensors with gradients enabled. `fixed_width`, `fixed_height` are tensors with `requires_grad=False` [S1, unofficial].

**Formulas:**
1. **Rotation Transformation:**
   $$x_{rot} = \cos(\theta) (x - c_x) + \sin(\theta) (y - c_y)$$
   $$y_{rot} = -\sin(\theta) (x - c_x) + \cos(\theta) (y - c_y)$$
   Where $(c_x, c_y)$ is the center, $\theta$ is the rotation angle, and $(x, y)$ are pixel coordinates [S1, unofficial].

2. **Axis-Aligned SDF Components:**
   $$dx = |x_{rot}| - \text{half\_width}$$
   $$dy = |y_{rot}| - \text{half\_height}$$
   Where $\text{half\_width}$ and $\text{half\_height}$ are the rectangle's half-dimensions [S1, unofficial].

3. **Signed Distance Function:**
   $$d_{out} = \sqrt{\max(dx, 0)^2 + \max(dy, 0)^2}$$
   $$d_{in} = \min(\max(dx, dy), 0)$$
   $$SDF = d_{out} + d_{in}$$
   This computes the distance to the rectangle boundary, positive outside and negative inside [S1, unofficial].

4. **Silhouette Rendering:**
   $$I = 0.5 - 0.5 \tanh(s \cdot SDF)$$
   Where $s$ is the sharpness parameter [S1, unofficial].

5. **Loss Function:**
   $$L = \lambda \cdot \text{mean}((I - I_{target})^2)$$
   Where $\lambda$ is `scale_factor` [S1, unofficial].

**Parameters:**
- `sharpness`: Controls the steepness of the silhouette transition. Typical value: 20.0 for position-only optimization, 15.0 for rotation optimization [S1, unofficial].
- `scale_factor`: Multiplier for the pixel-wise MSE loss to adjust gradient magnitude. Typical value: 10.0 for position-only, 1000.0 for rotation [S1, unofficial].
- `iterations`: Position-only optimization uses 200 iterations. Rotation optimization uses 300 iterations [S1, unofficial].

**Steps:**
1. **Initialize Grids:** Create `image_x` and `image_y` from -1 to 1. Generate `image_x_grid` and `image_y_grid` using `torch.meshgrid` [S1, unofficial].
2. **Generate Target Image:** Compute `target_sdf` using `rotated_rect_sdf` (or `improved_rect_sdf` if rotation is fixed) with target parameters. Apply the silhouette formula: `target_image = 0.5 - 0.5 * tanh(sharpness * target_sdf)` [S1, unofficial].
3. **Initialize Variables:** Create tensors for `optim_x`, `optim_y`, and `optim_rotation` (if applicable) with `requires_grad=True`. Set `fixed_width` and `fixed_height` as constants [S1, unofficial].
4. **Staged Optimization (for Rotation):**
   - **Stage 1:** Optimize only `optim_x` and `optim_y` for 100 iterations using Adam [S1, unofficial].
   - **Stage 2:** Optimize `optim_x`, `optim_y`, and `optim_rotation` simultaneously for the remaining iterations using Adam with learning rates 0.03 for position and 0.01 for rotation [S1, unofficial].
5. **Optimization Loop:**
   - Zero gradients [S1, unofficial].
   - Compute `current_sdf` using current parameters [S1, unofficial].
   - Render `rendered_image` using the silhouette formula [S1, unofficial].
   - Compute loss: `loss = scale_factor * mean((rendered_image - target_image)^2)` [S1, unofficial].
   - Backpropagate: `loss.backward()` [S1, unofficial].
   - Step optimizer: `optimizer.step()` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def rotated_rect_sdf(x, y, center_x, center_y, half_width, half_height, rotation):
    x_centered = x - center_x
    y_centered = y - center_y
    cos_rot = torch.cos(rotation)
    sin_rot = torch.sin(rotation)
    x_rot = cos_rot * x_centered + sin_rot * y_centered
    y_rot = -sin_rot * x_centered + cos_rot * y_centered
    dx = torch.abs(x_rot) - half_width
    dy = torch.abs(y_rot) - half_height
    outside_distance = torch.sqrt(torch.maximum(dx, torch.tensor(0.0))**2 + torch.maximum(dy, torch.tensor(0.0))**2)
    inside_distance = torch.minimum(torch.maximum(dx, dy), torch.tensor(0.0))
    return outside_distance + inside_distance

def render_silhouette(sdf, sharpness):
    return 0.5 - 0.5 * torch.tanh(sharpness * sdf)

def optimize_rectangle(target_image, width, height, iterations_pos=100, iterations_rot=200,
                       sharpness_pos=20.0, sharpness_rot=15.0, scale_factor_pos=10.0, scale_factor_rot=1000.0):
    image_x = torch.linspace(-1, 1, width)
    image_y = torch.linspace(-1, 1, height)
    image_y_grid, image_x_grid = torch.meshgrid(image_y, image_x)

    optim_x = torch.tensor(0.0, requires_grad=True)
    optim_y = torch.tensor(0.0, requires_grad=True)
    optim_rotation = torch.tensor(0.0, requires_grad=True)

    fixed_width = torch.tensor(0.3, requires_grad=False)
    fixed_height = torch.tensor(0.2, requires_grad=False)

    optimizer_pos = torch.optim.Adam([optim_x, optim_y], lr=0.1)
    for _ in range(iterations_pos):
        optimizer_pos.zero_grad()
        sdf = rotated_rect_sdf(image_x_grid, image_y_grid, optim_x, optim_y, fixed_width, fixed_height, torch.tensor(0.0))
        rendered = render_silhouette(sdf, sharpness_pos)
        loss = scale_factor_pos * torch.mean((rendered - target_image)**2)
        loss.backward()
        optimizer_pos.step()

    optimizer_full = torch.optim.Adam([
        {'params': [optim_x, optim_y], 'lr': 0.03},
        {'params': [optim_rotation], 'lr': 0.01}
    ])
    for _ in range(iterations_rot):
        optimizer_full.zero_grad()
        sdf = rotated_rect_sdf(image_x_grid, image_y_grid, optim_x, optim_y, fixed_width, fixed_height, optim_rotation)
        rendered = render_silhouette(sdf, sharpness_rot)
        loss = scale_factor_rot * torch.mean((rendered - target_image)**2)
        loss.backward()
        optimizer_full.step()

    return optim_x.item(), optim_y.item(), optim_rotation.item()
```

**Edge Cases and Pitfalls:**
- **Local Minima:** Optimization with rotation is prone to local minima. Mitigated by staged optimization (position first, then rotation) and potentially simulated annealing (stochastic perturbations) [S1, unofficial].
- **Sharpness Selection:** Higher sharpness provides sharper silhouettes but may create steeper gradients. Lower sharpness (15.0) is recommended for rotation optimization to aid convergence [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** On a 64x64 grid, position-only optimization converges in 200 iterations. Rotation optimization requires 300 iterations and staged learning rates to converge reliably [S1, unofficial].
- **Strengths:** Simple implementation using PyTorch's autograd; effective for 2D shape recovery [S1, unofficial].
- **Limitations:** Limited to 2D rectangles; prone to local minima with rotation; not suitable for complex shapes or 3D without extension [S1, unofficial].
- **When to use:** When optimizing 2D rectangle parameters (position, rotation) from a target silhouette image is required [S1, unofficial].
- **When not to use:** For 3D objects, complex shapes, or when real-time rendering is required (optimization is iterative) [S1, unofficial].

## Background
This method is an implementation of differentiable rendering techniques for 2D primitives, specifically rectangles, using SDFs [S1, unofficial]. It was demonstrated in a PyTorch tutorial to illustrate the concept of inverse problems in computer graphics, where 2D images are used to estimate model parameters [S1, unofficial]. The approach leverages the differentiability of SDFs and the tanh function to create a smooth, differentiable approximation of binary silhouettes [S1, unofficial].

## Sources
[S1] Pytorchを使った微分可能なレンダリング(2D:四角形), https://zenn.dev/navigation_surg/articles/d7eba3bdc2d183, fetched 2026-10-30 (unofficial)
