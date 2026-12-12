# Analytic 3D Gaussian Ray Tracing for Tomography

Also called: 3D Gaussian Ray Tracing for Tomographic Reconstruction, Analytic forward projection for 3D Gaussians

## Overview
This method performs forward projection in tomographic reconstruction by analytically computing the line integral of 3D Gaussian primitives along arbitrary rays, replacing the local affine approximations used in splatting-based methods [S1, unofficial]. It sets itself apart from siblings like [CT Initialization via Fan Beam Ray Transform and FBP](2706-ct-initialization-via-fan-beam-ray-transform-and-fbp.md) by providing exact geometric control over ray origins and directions, which facilitates nonlinear corrections such as arc-correction in PET scanners [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ 3D Gaussian primitives, each defined by a mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$ and a covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (symmetric positive definite) [S1, unofficial]. The density scalar is absorbed into the normalization [S1, unofficial].
- A set of rays defined by origins $\mathbf{o}_j$ and directions $\mathbf{d}_j$, derived from the specific scanner geometry (e.g., PET Lines of Response or CT cone/parallel beams) [S1, unofficial].
- A Bounding Volume Hierarchy (BVH) structure built over the Gaussian primitives for spatial acceleration [S1, unofficial].

**Outputs:**
- A projection image (sinogram) where each pixel value corresponds to the integrated density along the corresponding ray [S1, unofficial].
- Optimized Gaussian parameters if used in a reconstruction loop [S1, unofficial].

**Data Structures:**
- **Gaussian Primitive:** Stores $\boldsymbol{\mu}$ (3 floats) and $\boldsymbol{\Sigma}$ (6 floats, due to symmetry) [G].
- **BVH:** A tree structure where each node contains an axis-aligned bounding box (AABB) enclosing its children, and leaf nodes contain indices to the Gaussian primitives [G].

**Algorithm Steps:**

1.  **Ray Setup:** Define the origin $\mathbf{o}$ and direction $\mathbf{d}$ for each ray based on the scanner geometry [S1, unofficial]. For PET, this involves Lines of Response (LORs); for CT, parallel or cone beams [S1, unofficial].
2.  **Intersection Search:** For each ray, traverse the BVH to identify all 3D Gaussian primitives that the ray intersects, using acceleration strategies like frustum culling to limit the number of primitives requiring evaluation [S1, unofficial].
3.  **Analytic Integration:** For each intersected Gaussian $i$, compute the line integral of the Gaussian function along the ray segment [S1, unofficial]. The Gaussian is defined as:
    $$
    G_i(\mathbf{x}) = \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_i)^\top \boldsymbol{\Sigma}_i^{-1}(\mathbf{x} - \boldsymbol{\mu}_i)\right)
    $$
    The contribution to the pixel value is the integral of $G_i(\mathbf{o} + t\mathbf{d})$ over the ray bounds [S1, unofficial]. This computes the line integral analytically to avoid the local affine collapse associated with splatting-based pipelines [S1, unofficial].
4.  **Accumulation:** Sum the analytic integrals of all intersected Gaussians to form the pixel value [S1, unofficial]. Note that depth sorting of intersections is waived for tomographic reconstruction, unlike standard rendering where alpha blending requires depth order [S1, unofficial].
5.  **Optimization (Reconstruction Loop):** If performing reconstruction, optimize the Gaussian parameters ($\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i$) so that the rendered projections match the measured projections [S1, unofficial].
6.  **Voxelization:** Once optimized, the Gaussians can be voxelized to obtain the final tomographic reconstruction volume [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytic_gaussian_line_integral(ray_origin, ray_direction, gaussian_mean, gaussian_cov_inv, t_min, t_max):
    """
    Computes the line integral of a 3D Gaussian along a finite ray segment analytically.
    
    Args:
        ray_origin: (3,) array, origin of the ray o.
        ray_direction: (3,) array, direction of the ray d (normalized).
        gaussian_mean: (3,) array, mean mu of the Gaussian.
        gaussian_cov_inv: (3,3) array, inverse covariance matrix Sigma^-1.
        t_min, t_max: float, ray segment bounds.
        
    Returns:
        float: The value of the integral.
    """
    v = ray_origin - gaussian_mean
    
    # Quadratic form coefficients: A*t^2 + B*t + C
    A = float(ray_direction @ (gaussian_cov_inv @ ray_direction))
    B = 2.0 * float(ray_direction @ (gaussian_cov_inv @ v))
    C = float(v @ (gaussian_cov_inv @ v))
    
    # Handle degenerate case where the Gaussian is constant along the ray direction
    if A < 1e-12:
        return (t_max - t_min) * math.exp(-0.5 * C)
        
    t0 = -B / (2.0 * A)
    C_prime = C - (B * B) / (4.0 * A)
    
    # Integral of exp(-0.5*(A*t^2 + B*t + C)) dt
    # = exp(-0.5*C_prime) * sqrt(pi/(2*A)) * [erf((t - t0)*sqrt(A/2))]
    
    scale = math.sqrt(math.pi / (2.0 * A))
    exp_factor = math.exp(-0.5 * C_prime)
    
    arg_max = (t_max - t0) * math.sqrt(A / 2.0)
    arg_min = (t_min - t0) * math.sqrt(A / 2.0)
    
    return exp_factor * scale * (math.erf(arg_max) - math.erf(arg_min))

def forward_project_gaussians(gaussians, rays, bvh, t_min, t_max):
    """
    Performs forward projection using 3D Gaussian Ray Tracing.
    
    Args:
        gaussians: List of dicts with 'mean' (3,) and 'cov_inv' (3,3).
        rays: List of dicts with 'origin' (3,) and 'direction' (3,).
        bvh: BVH structure for efficient intersection testing.
        t_min, t_max: float, ray segment bounds (scanner-dependent) [G].
        
    Returns:
        list: Projection values for each ray.
    """
    projections = []
    
    for ray in rays:
        o = ray['origin']
        d = ray['direction']
        
        # Standard BVH ray traversal to collect intersected primitive indices [G]
        intersected_indices = [] # Populated by BVH traversal logic
        
        total_integral = 0.0
        
        for idx in intersected_indices:
            g = gaussians[idx]
            mu = g['mean']
            cov_inv = g['cov_inv']
            
            # Compute analytic line integral [S1, unofficial]
            integral = analytic_gaussian_line_integral(o, d, mu, cov_inv, t_min, t_max)
            
            # Accumulate contributions [S1, unofficial]
            total_integral += integral
            
        projections.append(total_integral)
        
    return projections
```

**Parameters:**
- **BVH Construction:** Used to accelerate ray-primitive intersection tests [S1, unofficial].
- **Ray Geometry:** Specific to the modality (PET LORs vs CT beams) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Depth Sorting:** Unlike standard rendering, depth sorting of intersections is waived for tomographic reconstruction [S1, unofficial].
- **Affine Collapse:** Splatting methods assume local affine approximations which can degrade quantitative accuracy; this method avoids that by computing exact integrals [S1, unofficial].
- **Non-overlapping Assumption:** Splatting often assumes non-overlapping Gaussians; ray tracing handles overlapping Gaussians naturally via integration [S1, unofficial].

## Subtopics

### [Analytical Line Integrals of 3D Anisotropic Gabor Kernel](22714-analytical-line-integrals-of-3d-anisotropic-gabor-kernel.md)
This method computes the exact line integral of a 3D anisotropic Gabor kernel along an arbitrary ray segment, avoiding the local affine approximations used in splatting-based methods. It provides the transmittance integral required for distance sampling in multiple scattering via a bisection solver on the cumulative density function, distinguishing it from splatting-based methods that rely on local affine approximations.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Provides physically consistent forward projection models; allows precise application of nonlinear geometric corrections (e.g., arc-correction in PET); handles arbitrary scanner geometries; avoids affine collapse errors [S1, unofficial].
- **Limitations:** Requires efficient BVH implementation; analytic integration formulas can be complex for non-Gaussian kernels (though the source focuses on Gaussians) [S1, unofficial].
- **When to Use:** PET and CT modalities, especially those with cylindrical detector arrangements requiring arc correction or non-uniform bin spacing [S1, unofficial].

## Background
The method originates from the paper "Radioactive 3D Gaussian Ray Tracing for Tomographic Reconstruction" [S1, unofficial]. It was developed to address the limitations of splatting-based pipelines in tomographic reconstruction, specifically the degradation of quantitative accuracy due to affine approximations and the difficulty in incorporating nonlinear geometric corrections [S1, unofficial]. The framework is applicable to both PET and CT modalities, as demonstrated by evaluations on NEMA phantoms and Monte Carlo simulations [S1, unofficial].

## Sources
[S1] Radioactive 3D Gaussian Ray Tracing for Tomographic Reconstruction, https://arxiv.org/abs/2602.01057v1, fetched 2026-10-26 (unofficial)
