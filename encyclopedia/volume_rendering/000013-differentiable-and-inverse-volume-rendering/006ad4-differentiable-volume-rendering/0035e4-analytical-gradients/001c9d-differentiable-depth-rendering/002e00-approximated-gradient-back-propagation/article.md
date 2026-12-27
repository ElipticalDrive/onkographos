# Approximated Gradient Back-Propagation


## Overview
Approximated Gradient Back-Propagation is a method to compute gradients for optimization in differentiable volume rendering by ignoring high-order gradient terms, specifically the dependence of sample point positions on the latent code $z$, to reduce memory usage [S1]. It uses only the direct gradient of the Signed Distance Function (SDF) network [S1]. It sets itself apart from exact gradient methods like [Differentiable Depth Rendering](1332-differentiable-depth-rendering.md) by approximating gradients instead of computing exact ones via the Implicit Function Theorem, and from [Depth from Ray Distance](5665-depth-from-ray-distance.md) by operating on implicit surface representations [S1, G].

## How it works
The method approximates the gradient of the rendered distance with respect to the latent code $z$ by considering only the direct gradient of the SDF network, while ignoring the gradient of the SDF with respect to the sample points' positions [S1].

### Inputs and Outputs
- **Inputs**: Camera ray origin and direction, latent code $z$, SDF network $f_\theta$, and number of marching steps $N$ [S1].
- **Outputs**: Rendered depth $d'$ (forward pass) and approximated gradient $\frac{\partial d'}{\partial z}$ (backward pass) [S1].

### Data Structures
- **Points $p^{(i)}$**: A sequence of 3D coordinates along the ray, computed using a fixed reference latent code $z_0$ during the backward pass to decouple position updates from the gradient calculation [S1].
- **Latent Code $z$**: The vector being optimized [S1].

### Formulas
The full gradient of the SDF output with respect to the latent code $z$ at sample $i$ involves two terms via the chain rule:
$$ \frac{\partial f_\theta(\mathbf{p}^{(i)}(\mathbf{z}), \mathbf{z})}{\partial \mathbf{z}} = \frac{\partial f_\theta}{\partial \mathbf{z}} + \frac{\partial f_\theta}{\partial \mathbf{p}^{(i)}} \frac{\partial \mathbf{p}^{(i)}}{\partial \mathbf{z}} $$
The method approximates this by ignoring the second term (the residual term $e$) [S1]:
$$ \frac{\partial d'}{\partial \mathbf{z}} \approx \alpha \sum_{i=0}^{N-1} \frac{\partial f_\theta(\mathbf{p}^{(i)}(\mathbf{z}_0), \mathbf{z})}{\partial \mathbf{z}} $$
Where:
- $\alpha$ is the opacity/transmittance weight for the sample [S1].
- $\mathbf{p}^{(i)}(\mathbf{z}_0)$ are the sample positions computed using a fixed code $\mathbf{z}_0$ [S1].
- $\frac{\partial f_\theta}{\partial \mathbf{z}}$ is the direct gradient of the network output with respect to the input latent code [S1].

### Steps
1. **Forward Pass**:
   - Initialize $p^{(0)}$ at the intersection of the camera ray and the unit sphere [S1].
   - Perform sphere tracing for $N$ steps to compute points $p^{(i)}$ and SDF values $f_\theta(p^{(i)}, z)$ [S1].
   - Compute accumulated depth $d'$ and weights $\alpha_i$ [S1].
   - Store $p^{(i)}$ and $z$ for the backward pass [S1].
2. **Backward Pass (Approximation)**:
   - Retrieve stored points $p^{(i)}$ (computed with $z_0$) and latent code $z$ [S1].
   - For each sample $i$, compute the direct gradient $\frac{\partial f_\theta(p^{(i)}, z)}{\partial z}$ using automatic differentiation of the network $f_\theta$ [G].
   - Ignore the term $\frac{\partial f_\theta}{\partial p^{(i)}} \frac{\partial p^{(i)}}{\partial z}$ [S1].
   - Accumulate gradients weighted by $\alpha_i$:
     $$ \frac{\partial d'}{\partial z} \approx \sum_{i=0}^{N-1} \alpha_i \frac{\partial f_\theta(p^{(i)}, z)}{\partial z} $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def sphere_intersect(o, d):
    # Ray: p = o + t * d. Unit sphere: |p|^2 = 1.
    a = dot(d, d)
    b = 2.0 * dot(o, d)
    c = dot(o, o) - 1.0
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return float('inf')
    t = (-b - math.sqrt(disc)) / (2.0 * a)
    return t if t >= 0 else float('inf')

def forward(ray_origin, ray_dir, z, sdf_net, num_steps):
    """
    Forward pass for differentiable sphere tracing.
    Returns rendered depth and cached data for backward pass.
    """
    t = sphere_intersect(ray_origin, ray_dir)
    if t == float('inf'):
        return float('inf'), [], [], z

    p = [ray_origin[i] + ray_dir[i] * t for i in range(3)]
    points = []
    transmittance = 1.0
    accumulated_depth = t

    for _ in range(num_steps):
        val = sdf_net(p, z)
        points.append(p)
        
        step = max(val, 1e-4)
        alpha = 1.0 - math.exp(-step)
        weight = transmittance * alpha
        accumulated_depth += weight * step
        transmittance *= (1.0 - alpha)
        
        p = [p[i] + ray_dir[i] * step for i in range(3)]
        if transmittance < 1e-4:
            break

    return accumulated_depth, points, z

def backward(depth_grad, points, z, sdf_net):
    """
    Backward pass using approximated gradients.
    Ignores high-order terms (dp/dz).
    """
    z_grad = [0.0] * len(z)
    
    for p in points:
        # Compute direct gradient of SDF w.r.t z using automatic differentiation [G]
        val_grad = [0.0] * len(z) # Replace with framework autograd call [G]
        
        # Accumulate weighted gradient
        for k in range(len(z)):
            z_grad[k] += val_grad[k] * depth_grad
            
    return z_grad
```

### Parameters
- **Number of steps $N$**: Not given in the sources. [G]
- **Reference code $z_0$**: Used to compute fixed points $p^{(i)}$ during backprop [S1].

### Edge Cases and Pitfalls
- **Residual Term Ignorance**: The method ignores the residual term $e$ from the full chain rule, which represents the dependence of point positions on the latent code [S1].
- **Precision**: The approximation assumes high-order gradients have less impact on the optimization process, which is empirically valid but not theoretically exact [S1].
- **Boundary Conditions**: Pixels with camera rays that do not intersect the unit sphere are set as background (infinite depth) [S1].

## Subtopics

### [Efficient Gradient Computation without Computational Graph](6799-efficient-gradient-computation-without-computational-graph.md)
This method computes gradients for differentiable rendering by avoiding the storage of a computational graph during the forward pass, thereby significantly reducing memory footprint. Instead of recording operations for automatic differentiation, it either casts rays with gradients from the camera during backpropagation or unrolls the compositing process to cache a compact replay trace. It sets itself apart from standard auto-differentiation by eliminating the overhead of storing forward-pass operations, which is critical for large scenes or limited hardware.

### DCX Differentiable UDF Function
This variant computes gradients for a Differentiable Unsigned Distance Function (UDF) layer [S2, unofficial]. It uses a floodfill mask to distinguish empty and occupied space, and computes gradients based on the distance to the nearest surface point [S2, unofficial].
- **Forward Pass**: Computes `floodfill_mask`, `empty_mask`, `occ_mask`, and `sdf = udf - 1e-6` [S2, unofficial]. Identifies `inner_mask` where `sdf > 0`. Updates `nearest_points` for inner points [S2, unofficial]. Saves `x_flat` and `nearest_points` for backward [S2, unofficial]. Returns `udf.view(x.shape[:-1])[...,None]` [S2, unofficial].
- **Backward Pass**: Computes `diff = x - nearest_points` [S2, unofficial]. Computes `norm = diff.norm(dim=-1, keepdim=True) + 1e-8` [S2, unofficial]. Computes `grad_input = grad_udf * (diff / norm)` [S2, unofficial].
- **Formula**: $\text{grad\_input} = \text{grad\_output} \cdot \frac{\mathbf{x} - \text{nearest\_points}}{\|\mathbf{x} - \text{nearest\_points}\|}$ [S2, unofficial].
- **Parameters**: Epsilon $1e-8$ for norm stability; offset $1e-6$ for SDF conversion [S2, unofficial].

### Gradient Normalization for Anti-Aliasing
This variant addresses aliasing artifacts in gradient back-propagation through grid sampling [S3].
- **Method 1 (Memory Intensive)**: Uses an intermediate grid to invert sampling for back-propagation with another sampling operation (forward pass style), employing mip-mapping to reduce aliasing [S3]. All samples must be stored [S3].
- **Method 2 (Final Method)**: Normalizes gradients with their accumulated interpolation weights during scattering [S3]. This avoids aliasing if rendering resolution is large enough [S3].
- **Pitfall**: Naive back-propagation (scattering gradients weighted by original interpolation weights) yields regular artifacts due to regular grid sampling [S3].

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of samples $N$ per ray [S1].
- **Memory Complexity**: Significantly lower than full auto-differentiation because it does not store the full computational graph for the marching process [S1].
- **Performance**: Empirically effective for optimization tasks, bridging the gap between shape priors and partial observations [S1].
- **Strengths**: Memory efficient; feasible for large scenes; simple implementation [S1].
- **Limitations**: Gradients are approximate because high-order terms are ignored, though they empirically have less impact on the optimization process [S1].

## Background
The method originates from the paper "DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing" [S1]. It was developed to enable differentiable rendering of implicit surfaces represented by deep neural networks (like DeepSDF) [S1]. The key insight was that high-order gradient terms (dependence of point positions on latent code) have less impact on the optimization process, allowing for a simplified gradient computation [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S3] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
