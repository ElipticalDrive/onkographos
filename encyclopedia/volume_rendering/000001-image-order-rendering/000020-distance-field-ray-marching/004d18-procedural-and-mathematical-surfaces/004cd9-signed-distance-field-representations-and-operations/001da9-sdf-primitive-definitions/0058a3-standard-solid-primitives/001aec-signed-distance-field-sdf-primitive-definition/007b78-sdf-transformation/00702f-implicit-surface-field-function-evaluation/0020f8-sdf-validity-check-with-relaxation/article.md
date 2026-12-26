# SDF Validity Check with Relaxation
## Overview
SDF Validity Check with Relaxation classifies SDF sample points as positive, negative, or valid based on whether their distance value falls within a threshold band around the zero-level set [S1, unofficial]. It replaces hard Boolean thresholds with a relaxation factor to isolate surface-proximate samples for rendering or optimization [S1, unofficial]. It differs from sibling methods like [Batched SDF Inference](2329-batched-sdf-inference.md) by focusing on local sample classification rather than global inference, and from [Eikonal SDF Refinement](4597-eikonal-sdf-refinement.md) by using a simple threshold check rather than solving the Eikonal equation for gradient correction [G].

## How it works
**Inputs:**
- $d$: The signed distance value at a query point.
- `voxel_size`: The voxel size or characteristic grid cell dimension at the query point.
- `relaxation`: The relaxation constant (default 1.5) [S1, unofficial].

**Outputs:**
- A classification label: `positive`, `negative`, or `valid` [S1, unofficial].

**Data Structures:**
- The operation is point-wise and requires no auxiliary data structures [G].

**Steps:**
1. Compute the relaxation threshold $T = \text{voxel\_size} \times \text{relaxation}$ [S1, unofficial].
2. Evaluate the signed distance $d$ against $T$ [S1, unofficial].
3. Classify the sample according to the following conditions [S1, unofficial]:
   - If $d > T$, the sample is **positive** (outside the valid surface band) [S1, unofficial].
   - If $-d > T$ (i.e., $d < -T$), the sample is **negative** (inside the valid surface band) [S1, unofficial].
   - If $|d| \le T$, the sample is **valid** (on or near the surface) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def check_valid(d: float, voxel_size: float, relaxation: float = 1.5) -> str:
    """
    Classifies an SDF sample as positive, negative, or valid based on relaxation.
    
    Args:
        d: Signed distance value.
        voxel_size: The characteristic size of the voxel/grid unit.
        relaxation: The relaxation constant factor (default 1.5).
        
    Returns:
        'positive', 'negative', or 'valid'.
    """
    threshold = voxel_size * relaxation
    
    if d > threshold:
        return 'positive'
    elif d < -threshold:
        return 'negative'
    else:
        return 'valid'
```

**Parameters:**
- `relaxation`: A constant factor defining the width of the "valid" band around the zero-level set. Typical value is 1.5 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** If $d$ is extremely close to zero but non-zero due to floating-point noise, it will be classified as `valid`. This is generally desired for surface sampling [G].
- **Voxel Size Dependency:** The validity band scales with `voxel_size`. In adaptive grids or non-uniform resolutions, `voxel_size` must be the local cell size at the query point, not a global average [G].

## Subtopics

### [Eikonal SDF Refinement](4597-eikonal-sdf-refinement.md)
Eikonal SDF Refinement corrects inaccurate SDF values near the zero-level set by solving the Eikonal equation $|\nabla \phi| = 1$ using a fast-marching style approach over neighboring voxels. It differs from simple relaxation methods by computing an analytical Eikonal solution in 3D and 2D planes to enforce the exact gradient magnitude constraint. It builds on [SDF Validity Check with Relaxation](2399-sdf-validity-check-with-relaxation.md) [G]. Choose this when gradient accuracy is critical for normal-based shading or physics, rather than just visibility sampling.

### Continuous Validity Check
Continuous Validity Check determines path validity continuously between 0 and 1, avoiding Boolean discontinuities [S2]. It identifies conditions causing discontinuities (e.g., object blocking, incorrect coordinate placement) and applies a smoothing function $s(x_0 - x_1; \alpha)$ to replace conditional checks like $x_0 > x_1$ [S2]. This returns a continuum of values where 1 is valid and 0 is invalid [S2]. A key pitfall is that assuming infinitely large objects during initial path coordinate determination can cause placement errors, which this method handles by smoothing the validity output [S2].

### SDF Threshold Sensitivity Handling
SDF Threshold Sensitivity Handling addresses the bias-variance tradeoff of the relaxation threshold $\epsilon$ [S3]. Increasing $\epsilon$ smooths the boundary (increasing bias) but improves the sampling probability of relaxed silhouette points, thereby decreasing gradient variance [S3]. The recommended value is $\epsilon = 10^{-4}$ for objects within a unit cube [S3]. Pitfalls include: if $\epsilon$ is too large (e.g., $10^{-2}$), excessive silhouette blurring creates tiny floaters; if $\epsilon$ is too small (e.g., $10^{-6}$), insufficient silhouette sampling prevents full convergence [S3]. The method is robust across wide scales of $\epsilon$, requiring only order-of-magnitude tuning [S3].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample. The check involves only basic arithmetic comparisons [G].
- **Memory Complexity:** $O(1)$. No auxiliary storage is needed [G].
- **Strengths:** Simple to implement; effective at isolating surface samples for rendering or optimization [G].
- **Limitations:** Does not correct the SDF value itself, only classifies it. The "valid" band width is fixed by the relaxation parameter and voxel size, which may not adapt to local geometry complexity [G].
- **When to use:** When sampling points for volume rendering, shadow optimization, or training where only points near the surface contribute significantly to the loss or image [G].
- **When not to use:** When the SDF values themselves are inaccurate and need correction (use [Eikonal SDF Refinement](4597-eikonal-sdf-refinement.md)) or when global path validity is required rather than local sample validity [G].

## Background
The concept of relaxing hard thresholds in SDF-based rendering originates from the need to make visibility and surface intersection checks differentiable [S2]. The specific relaxation factor of 1.5 for defining valid near-zero SDF values is documented in the DIST-Renderer codebase [S1, unofficial]. The broader context of threshold sensitivity and bias-variance tradeoffs in SDF rendering is detailed in "A Simple Approach to Differentiable Rendering of SDFs" [S3], which highlights the importance of $\epsilon$ tuning for silhouette sampling. Continuous validity checks for ray tracing discontinuities are discussed in "Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization" [S2].

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29
[S3] A Simple Approach to Differentiable Rendering of SDFs, https://doi.org/10.1145/3680528.3687573, fetched 2026-10-26
