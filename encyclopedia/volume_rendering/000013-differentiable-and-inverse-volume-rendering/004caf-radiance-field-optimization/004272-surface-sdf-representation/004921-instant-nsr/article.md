# Instant-NSR

Also called: Neural Surface Reconstruction, Neural Surface Reconstruction with Hash

## Overview
Instant-NSR is a neural surface reconstruction method that accelerates training using Hash encoding while improving geometry quality by incorporating a Signed Distance Function (SDF) representation during optimization [S1]. It builds on [Radiance-field optimization](44-radiance-field-optimization.md) and [Surface-SDF Representation](10778-surface-sdf-representation.md) by adapting the NeRF architecture to predict SDF values instead of density, and employs a Truncated SDF (TSDF) formulation to ensure numerical stability when combined with hash grids [S1]. Unlike [NeuS](6060-neus.md), which may suffer from convergence issues with large temperature parameters, Instant-NSR explicitly truncates the SDF range to prevent gradient explosion [S1].

## How it works
**Inputs:** A set of calibrated images with known camera poses [G].
**Outputs:** A neural network representing the scene geometry (SDF) and appearance, capable of rendering novel views and extracting a 3D mesh [G].

**Data Structures:**
1.  **Hash Grid:** A multi-resolution hash table mapping spatial coordinates to feature vectors, identical to the structure in [Instant-NGP](instant-ngp.md) [S1]. It provides the front-end feature encoding for input points [S1].
2.  **Neural Network:** A small MLP that takes the hashed features as input and outputs the SDF value $f(\mathbf{x})$ and color $\mathbf{c}$ [S1]. The architecture follows the SDF-based design of [NeuS](6060-neus.md) rather than the density-based design of [Instant-NGP](instant-ngp.md) [S1].

**Algorithm Steps:**

1.  **Sampling:** For each pixel in a training image, cast a ray and sample $N$ points $\mathbf{x}_i$ along the ray segment within the camera frustum [G].
2.  **Hash Encoding:** Encode each point $\mathbf{x}_i$ using the multi-resolution hash grid to obtain feature vectors [S1].
3.  **SDF Prediction:** Pass the hashed features through the MLP to predict the raw SDF value $f(\mathbf{x}_i)$ and color $\mathbf{c}_i$ [S1].
4.  **TSDF Truncation:** Apply a sigmoid function $\pi(\cdot)$ to the raw SDF output to truncate it to the range $[-1, 1]$ [S1]. This prevents numerical overflow when the temperature parameter $b$ is large [S1]. The transformation is defined as:
    $$
    \pi(f(\mathbf{x})) = \frac{1 - e^{-bf(\mathbf{x})}}{1 + e^{-bf(\mathbf{x})}}
    $$
    where $b$ is a temperature parameter [S1].
5.  **Probability Distribution:** Compute the cumulative density distribution $\phi_b$ using the truncated SDF value $\pi(f(\mathbf{x}))$ [S1]. This replaces the standard NeRF/NeuS formulation to ensure stability:
    $$
    \phi_b(f(\mathbf{x})) = \frac{b e^{-b\pi(f(\mathbf{x}))}}{(1 + e^{-b\pi(f(\mathbf{x}))})^2}
    $$
    This $\phi_b$ is used to compute the weight $w(t)$ for volume rendering [S1].
6.  **Rendering:** Render the image using the standard volume rendering equation with the computed weights and colors [G].
7.  **Loss Computation:** Calculate the total loss as a weighted sum of rendering loss and eikonal loss [S1].
8.  **Optimization:** Update the network parameters (hash grid and MLP weights) using gradient descent [G].

**Formulas:**

*   **TSDF Mapping:**
    $$
    \pi(f(\mathbf{x})) = \frac{1 - e^{-bf(\mathbf{x})}}{1 + e^{-bf(\mathbf{x})}} \quad \text{[S1]}
    $$
*   **Weight Distribution:**
    $$
    \phi_b(f(\mathbf{x})) = \frac{b e^{-b\pi(f(\mathbf{x}))}}{(1 + e^{-b\pi(f(\mathbf{x}))})^2} \quad \text{[S1]}
    $$
*   **Eikonal Loss:** Enforces that the gradient magnitude of the SDF is 1 everywhere:
    $$
    L_{eik} = \frac{1}{M} \sum_{j=1}^{M} (\|\nabla f(\mathbf{x}_j)\|_2^2 - 1)^2
    $$
    where $M$ is the number of sampled points and $\nabla f(\mathbf{x}_j)$ is the gradient of the SDF at point $\mathbf{x}_j$ [S1].
*   **Total Loss:**
    $$
    L_{total} = \alpha L_{render} + \beta L_{eik}
    $$
    where $L_{render}$ is the rendering loss (e.g., $L_1$ or $L_2$ between rendered and ground truth images) and $\alpha, \beta$ are hyperparameters [S1].

**Parameters:**
*   $b$: Temperature parameter for the TSDF truncation and distribution. Not given in the sources.
*   $\alpha$: Weighting factor for rendering loss. Chosen via cross-validation [S1].
*   $\beta$: Weighting factor for eikonal loss. Chosen via cross-validation [S1].
*   TSDF Range: Values are effectively constrained between -1 and 1 by the sigmoid function $\pi(\cdot)$ [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** In standard SDF-based methods, increasing $b$ causes $-bf(\mathbf{x})$ to become a large positive number, making $e^{-bf(\mathbf{x})}$ approach infinity, leading to network divergence [S1]. Instant-NSR solves this by using the TSDF truncation $\pi(f(\mathbf{x}))$, which bounds the exponent [S1].
*   **Convergence:** Applying raw SDF representations to hash coding frameworks can cause convergence problems. The TSDF formulation is critical for stable training in this context [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_grid_lookup(point, grid):
    """Multi-resolution hash grid feature extraction [G]."""
    # Exact traversal and feature dimension not specified in sources [G]
    return [0.0] * 16

def mlp_predict(features):
    """SDF and color prediction network [S1]."""
    # Architecture not specified in sources [G]
    sdf = sum(f * 0.1 for f in features)
    color = [sdf * 0.5, sdf * 0.3, sdf * 0.2]
    return sdf, color

def compute_gradient(sdf_fn, point, eps=1e-4):
    """Central difference gradient approximation [G]."""
    grad = [0.0, 0.0, 0.0]
    for axis in range(3):
        p_plus = [point[j] + (eps if j == axis else 0.0) for j in range(3)]
        p_minus = [point[j] - (eps if j == axis else 0.0) for j in range(3)]
        grad[axis] = (sdf_fn(p_plus) - sdf_fn(p_minus)) / (2 * eps)
    return grad

def instant_nsr_forward(ray_origins, ray_directions, hash_grid, b, num_samples, t_min, t_max):
    """Forward pass for Instant-NSR [S1]."""
    points = []
    for o, d in zip(ray_origins, ray_directions):
        for i in range(num_samples):
            t = t_min + (t_max - t_min) * i / (num_samples - 1)
            points.append([o[j] + d[j] * t for j in range(3)])
            
    sdf_raw, colors = [], []
    for p in points:
        features = hash_grid_lookup(p, hash_grid)
        sdf_val, color = mlp_predict(features)
        sdf_raw.append(sdf_val)
        colors.append(color)
        
    # TSDF Truncation: pi(f) = (1 - exp(-b*f)) / (1 + exp(-b*f)) [S1]
    sdf_truncated = []
    for s in sdf_raw:
        exp_term = math.exp(-b * s)
        sdf_truncated.append((1.0 - exp_term) / (1.0 + exp_term))
        
    # PDF: phi_b = b * exp(-b*pi) / (1 + exp(-b*pi))^2 [S1]
    pdfs = []
    for s in sdf_truncated:
        exp_phi = math.exp(-b * s)
        pdfs.append((b * exp_phi) / ((1.0 + exp_phi) ** 2))
        
    # Volume Rendering
    rendered = [0.0, 0.0, 0.0]
    transmittance = 1.0
    for i in range(len(pdfs)):
        weight = pdfs[i] * transmittance
        for c in range(3):
            rendered[c] += weight * colors[i][c]
        transmittance *= (1.0 - pdfs[i])
        
    return rendered, sdf_raw, points

def compute_loss(rendered, gt, sdf_raw, points, b, alpha, beta):
    """Compute total loss [S1]."""
    l_render = sum((r - g) ** 2 for r, g in zip(rendered, gt)) / len(rendered)
    
    # Eikonal loss: L_eik = (1/M) * sum(||grad f||^2 - 1)^2 [S1]
    grad_norms_sq = []
    for p in points:
        grad = compute_gradient(lambda pt: mlp_predict(hash_grid_lookup(pt, hash_grid))[0], p)
        grad_norms_sq.append(sum(g**2 for g in grad))
    l_eik = sum((n - 1.0) ** 2 for n in grad_norms_sq) / len(grad_norms_sq)
    
    return alpha * l_render + beta * l_eik
```

## Subtopics

### NeuS
Uses SDF and volume rendering but lacks Instant-NSR's specific TSDF truncation mechanism for hash grids [S1]. Choose when simpler SDF integration is sufficient [G]. [6060-neus.md]

### Surface NeRF
Another SDF-based method. Compare based on specific loss formulations and encoding strategies [G]. [7385-surface-nerf.md]

### VolSDF
One of the earlier methods to introduce SDF into NeRF [G]. Instant-NSR improves upon this by using hash encoding for speed and TSDF for stability [S1]. [10715-volsdf.md]

## Operating characteristics
*   **Time Complexity:** Accelerated training compared to standard NeRF due to Hash encoding [S1].
*   **Memory Complexity:** Depends on the size of the hash grid and MLP, similar to [Instant-NGP](instant-ngp.md) [S1].
*   **Performance:** Demonstrates commendable performance in novel-view synthesis and competitive 3D reconstruction results compared to commercial MVS software like Reality Capture in agricultural contexts [S1].
*   **Strengths:** Fast training due to hash encoding; improved geometry quality via SDF; numerical stability via TSDF [S1].
*   **Limitations:** Requires careful tuning of hyperparameters $\alpha$ and $\beta$ via cross-validation [S1].
*   **When to use:** When fast training and high-quality geometry reconstruction are required, particularly in scenarios where standard SDF-NeRF methods suffer from numerical instability [S1].

## Background
Instant-NSR was explored in the context of high-fidelity 3D reconstruction of plants using Neural Radiance Fields [S1]. It builds upon the principles of [Instant-NGP](instant-ngp.md) for speed and [NeuS](6060-neus.md) for SDF-based rendering, introducing Truncated SDF (TSDF) to resolve convergence issues inherent in applying SDF representations to hash coding frameworks [S1]. The method was tested on datasets of indoor and outdoor orchards (pitahaya, grape, orange, fig) [S1].

## Sources
[S1] High-fidelity 3D Reconstruction of Plants using Neural Radiance Field, https://arxiv.org/abs/2311.04154v1, fetched 2026-10-27
