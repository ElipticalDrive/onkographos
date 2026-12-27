# Random Large-Variance Initialization
Also called: RAIN-GS Initialization, Sparse-Large-Variance Init
## Overview
Random Large-Variance Initialization is a method for initializing 3D Gaussian primitives that relaxes the assumption of using only Structure-from-Motion (SfM) point cloud data [S1, unofficial]. It addresses the problem of generating a geometrically plausible starting configuration when SfM data is sparse or absent by sampling Gaussians randomly with large variance [S1, unofficial]. It sets itself apart from [SfM-Based Triangle Initialization](9766-sfm-based-triangle-initialization.md) by relying on stochastic sampling rather than deterministic SfM-derived positions and local density scaling [S1, unofficial].
## How it works
Inputs: Scene bounding box (min_xyz, max_xyz); target Gaussian count $N$.
Outputs: Set of $N$ 3D Gaussians with initial parameters.

Data Structures:
Each Gaussian $i$ stores position $\mu_i \in \mathbb{R}^3$, scale $s_i \in \mathbb{R}^3$, rotation $q_i \in \mathbb{R}^4$ (unit quaternion), opacity $\alpha_i \in [0, 1]$, and spherical harmonics coefficients $c_{i, l}$ for color [G].

Steps:
1. Define spatial bounds for the scene volume [G].
2. Sample $N$ positions $\mu_i$ uniformly at random within these bounds [G].
3. Initialize scales $s_i$ to large values to cover broad scene areas [S1, unofficial].
4. Initialize rotations $q_i$ to identity or random unit quaternions [G].
5. Initialize opacities $\alpha_i$ to a small constant [G].
6. Initialize SH coefficients $c_{i, l}$ to zero or average scene color [G].

Parameters:
- $N$: Number of Gaussians. Not given in the sources. [G]
- Scale magnitude: Large relative to scene dimensions. [S1, unofficial]

Edge cases:
- Undefined scene bounds place Gaussians in empty space, wasting compute [G].
- Large initial variances may slow convergence or require learning rate scheduling [G].

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def random_large_variance_init(num_gaussians, scene_bounds):
    min_xyz, max_xyz = scene_bounds
    bounds_size = max_xyz - min_xyz
    
    positions = np.random.uniform(min_xyz, max_xyz, size=(num_gaussians, 3))
    
    # [G] Heuristic: scale magnitude is large relative to scene bounds
    scale_magnitude = np.linalg.norm(bounds_size) / 10.0 
    scales = np.full((num_gaussians, 3), scale_magnitude)
    
    # [G] Identity quaternion [1, 0, 0, 0]
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (num_gaussians, 1))
    
    # [G] Small constant opacity
    opacities = np.full(num_gaussians, 0.1)
    
    # [G] Degree-0 SH coefficients (RGB)
    sh_coeffs = np.zeros((num_gaussians, 3)) 
    
    return {
        'positions': positions,
        'scales': scales,
        'rotations': rotations,
        'opacities': opacities,
        'sh_coeffs': sh_coeffs
    }
```
## Subtopics

### [SfM-Based Triangle Initialization](9766-sfm-based-triangle-initialization.md)
Uses deterministic SfM data for position and local density for scale, rather than purely random sampling with large variance [G]. Choose when high-quality SfM data is available and geometric accuracy is prioritized over robustness to sparse input [G].

## Operating characteristics
Time and memory complexity: $O(N)$ for initialization, where $N$ is the number of Gaussians [G].
Measured performance: Not given in the sources. [G]
Scaling: Linear with the number of Gaussians [G].
Strengths: Robust to sparse or missing SfM data; ensures broad coverage of the scene [S1, unofficial].
Limitations: May require more optimization steps to converge to fine details compared to SfM-based initialization; initial Gaussians are large and may blur fine structures [G].
When to use: When SfM data is sparse, noisy, or unavailable [S1, unofficial].
When not: When high-precision geometric initialization is critical and dense SfM data is available [G].
## Background
Origin: Introduced in the context of RAIN-GS to relax the traditional assumption that initialization must be strictly based on SfM point clouds [S1, unofficial].
History: Not given in the sources. [G]
Usage: Used in differentiable Gaussian splatting pipelines where robust initialization is needed [G].
## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
