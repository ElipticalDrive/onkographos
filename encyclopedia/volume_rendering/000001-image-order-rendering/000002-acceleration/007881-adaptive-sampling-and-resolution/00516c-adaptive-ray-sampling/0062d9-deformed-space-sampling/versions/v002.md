# Deformed Space Sampling

Also called: Backward Mapping Sampling, Deformed-to-Canonical Sampling

## Overview
Deformed Space Sampling is an adaptive ray sampling technique for volume rendering that decouples sampling locations from the evaluation domain [S1]. It addresses the inefficiency of uniform canonical sampling for non-rigid or anisotropic geometry by sampling along rays in a deformed coordinate system while evaluating the neural network in canonical space [S1, G]. This backward mapping scheme concentrates queries where deformation is highest, reducing redundant volume queries compared to fixed canonical sampling [G].

## How it works
**Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G]. Deformation field $T(\mathbf{x}_c) \to \mathbf{x}_d$ mapping canonical to deformed coordinates [G]. Neural network $\mathcal{N}$ defined in canonical space [S1].
**Outputs:** Composite color and accumulated transmittance per pixel [G].
**Data Structures:** Deformation grid or field storing local transformations [G]. Canonical volume representation (MLP or voxel grid) [S1].
**Steps:**
1. **Deformed Sampling:** Generate sample positions $\mathbf{x}_d^{(i)}$ along the ray in deformed space using adaptive step sizes $\Delta t_d$ [G].
2. **Backward Mapping:** Compute canonical coordinates via the inverse deformation: $\mathbf{x}_c^{(i)} = T^{-1}(\mathbf{x}_d^{(i)})$ [S1]. If $T$ is not analytically invertible, solve for $\mathbf{x}_c$ numerically or via spatial lookup [G].
3. **Canonical Evaluation:** Query the neural network at canonical positions: $\sigma_i, \mathbf{c}_i = \mathcal{N}(\mathbf{x}_c^{(i)})$ [S1].
4. **Volume Integration:** Composite results using standard front-to-back alpha blending with deformed-space intervals [G].
**Pseudocode:**
```python
import math

def deformed_space_sampling(ray_origin, ray_direction, deformation_field, nerf_model, num_samples, step_size):
    # 1. Generate samples in deformed space (standard adaptive sampling) [G]
    deformed_samples = [ray_origin + ray_direction * (i + 0.5) * step_size for i in range(num_samples)]
    
    canonical_samples = []
    for x_d in deformed_samples:
        # 2. Backward mapping: Deformed -> Canonical [S1]
        x_c = deformation_field.inverse_transform(x_d)
        canonical_samples.append(x_c)
        
    # 3. Evaluate in canonical space [S1]
    densities = [nerf_model(x_c)[0] for x_c in canonical_samples]
    colors = [nerf_model(x_c)[1] for x_c in canonical_samples]
    
    # 4. Composite using deformed space intervals [G]
    # Fixed bug: Initialize transmittance T=1.0 and compute alpha correctly
    T = 1.0
    color = [0.0, 0.0, 0.0]
    for i in range(num_samples):
        sigma = densities[i]
        c = colors[i]
        alpha = 1.0 - math.exp(-sigma * step_size)
        color = [color[j] + T * alpha * c[j] for j in range(3)]
        T *= (1.0 - alpha)
    return color
```
**Edge Cases:** Non-invertible deformations require regularization or nearest-neighbor fallback [G]. Precision loss in coordinate mapping is mitigated by double-precision arithmetic [G].

## Subtopics

### [Multi-scale Interactive Ray Sampling](18926-multi-scale-interactive-ray-sampling.md)
Multi-scale Interactive Ray Sampling is a technique for projecting high-dimensional interaction features into a compact 4D space ($\mathbb{R}^4$) using ray sampling, allowing the retrieval of deformable features from local 4D deformable fields by maximizing sampling probability. It builds on [Deformed Space Sampling](18731-deformed-space-sampling.md) by factorizing high-dimensional interaction variables into a 4D representation compressed via K-Planes, enabling efficient iterative sampling from coarse to fine scales.

## Operating characteristics
Time complexity is dominated by the inverse deformation evaluation and neural network query per sample [G]. Memory complexity requires storing the deformation field alongside the canonical representation [G]. Strengths include reduced sampling redundancy in high-deformation regions and improved convergence for dynamic scenes [G]. Limitations involve computational cost of $T^{-1}$ and potential ill-posedness for severe non-rigid distortions [G].

## Background
The method is used in neural rendering for non-rigid scenes, notably in NeRFshop [S1]. It was introduced to overcome the limitations of static canonical sampling in dynamic environments [S1].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
