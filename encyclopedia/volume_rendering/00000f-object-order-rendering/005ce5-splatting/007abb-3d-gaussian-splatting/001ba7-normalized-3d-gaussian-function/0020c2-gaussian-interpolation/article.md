# Gaussian Interpolation

Also called: Gaussian Filter

## Overview
Gaussian interpolation is a volumetric reconstruction method that estimates field values at arbitrary points from discrete samples using a Gaussian function as an interpolation kernel [S1, unofficial][S2, unofficial]. It solves the problem of reconstructing a continuous volume from a grid or point set while providing smooth, band-limited results [S1, unofficial]. It is distinguished from its parent, the [Normalized 3D Gaussian Function](1064-normalized-3d-gaussian-function.md), by its specific role as a separable, rotationally symmetric interpolation filter rather than a primitive shape definition [S2, unofficial]. In point-tossing approaches like splatting, it allows integrating one dimension out of the kernel to perform two-dimensional reconstruction instead of three-dimensional reconstruction [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of discrete sample values $V$ at grid points or positions, and a query position $\mathbf{x} = (x, y, z)$ [G].
- Output: The interpolated scalar value $f(\mathbf{x})$ [G].

**Data Structures:**
- The kernel is parameterized by a width parameter and a scale factor. One-dimensional contexts use $\sigma$ [S2, unofficial], while three-dimensional grid contexts use $a$ and $b$ [S1, unofficial][S3, book].
- The kernel is radially symmetric and separable [S2, unofficial].

**Formulas:**
The 1D Gaussian kernel is defined as [S2, unofficial]:
$$f_{\text{Gaussian}}(z) = e^{-\frac{z^2}{2\sigma^2}}$$
where $\sigma$ controls the width of the filter [S2, unofficial].

In grid-based interpolation, the 3D Gaussian kernel is given by [S3, book]:
$$h(u, v, w) = b \cdot e^{-a(u^2 + v^2 + w^2)}$$
where $u, v, w$ are the distances of the sample point from the lower, left, rear voxel in the containing cell [S1, unofficial]. Note that [S1, unofficial] erroneously cites a linear interpolation formula $f(x,y,z) = (1-w)f(u,v,0) + wf(u,v,1)$ as Gaussian in the same paragraph, but explicitly identifies the exponential form above as the Gaussian [S1, unofficial]. When sources disagree on the exponent coefficient, [S1, unofficial] uses $a^2$ while [S3, book] uses $a$ [S1, unofficial][S3, book].

**Parameters:**
- $\sigma$ (or $a$): Determines the width of the filter. Larger values result in more smoothing [S1, unofficial][S2, unofficial].
- $b$: A scale factor [S1, unofficial].

**Steps:**
1. Identify surrounding grid cells or sample points within a truncation radius [G].
2. Compute distances $u, v, w$ from the query point to each sample/grid node [G].
3. Evaluate kernel weights using the 1D or 3D formula [S1, unofficial][S2, unofficial].
4. Accumulate the weighted sum of sample values [G].

**Edge Cases and Pitfalls:**
- **Ripple Artifact:** The Gaussian introduces a slight ripple (about 0.1%) into an interpolated uniform function [S1, unofficial].
- **Blurring:** The filter distorts the passband by attenuating high frequencies, causing blurring in the output [S2, unofficial].
- **Infinite Support:** The Gaussian has infinite extent in spatial and frequency domains. It must be truncated for practical implementation, though it falls to zero quickly, minimizing ringing [S2, unofficial].
- **Uniform Signal Interpolation:** A Gaussian filter does not yield $f(x,y,z) = V(x,y,z)$ at grid points and does not interpolate a uniform $f(x,y,z)$ everywhere for uniform grid signals [S1, unofficial].
- **Edge Preservation:** Interpolation cannot restore sharp edges that may have existed in the original function prior to sampling into the grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gaussian_kernel_1d(dist, sigma):
    """Evaluates the 1D Gaussian kernel e^(-dist^2 / (2*sigma^2))."""
    return math.exp(-(dist ** 2) / (2 * sigma ** 2))

def gaussian_interpolate_1d(samples, query_pos, sigma, truncation_radius=None):
    """Interpolate at query_pos using a 1D Gaussian kernel."""
    total_weight = 0.0
    total_value = 0.0
    for pos, val in samples:
        dist = query_pos - pos
        if truncation_radius is not None and abs(dist) > truncation_radius:
            continue
        weight = gaussian_kernel_1d(dist, sigma)
        total_weight += weight
        total_value += val * weight
    return total_value / total_weight if total_weight > 0 else 0.0

def gaussian_interpolate_3d_separable(grid, query_pos, sigma, truncation_radius=None):
    """Interpolate using separable 1D Gaussians along x, y, z axes."""
    # Sources do not provide pseudocode; bounding box and default truncation are standard practice [G]
    if truncation_radius is None:
        truncation_radius = 3.0 * sigma
    # Assumes unit grid spacing; scale indices if grid spacing differs [G]
    min_idx = max(0, math.floor(query_pos[0] - truncation_radius))
    max_idx = min(len(grid) - 1, math.ceil(query_pos[0] + truncation_radius))
    min_j = max(0, math.floor(query_pos[1] - truncation_radius))
    max_j = min(len(grid[0]) - 1, math.ceil(query_pos[1] + truncation_radius))
    min_k = max(0, math.floor(query_pos[2] - truncation_radius))
    max_k = min(len(grid[0][0]) - 1, math.ceil(query_pos[2] + truncation_radius))

    total_weight = 0.0
    total_value = 0.0
    for i in range(min_idx, max_idx + 1):
        for j in range(min_j, max_j + 1):
            for k in range(min_k, max_k + 1):
                dx = i - query_pos[0]
                dy = j - query_pos[1]
                dz = k - query_pos[2]
                weight = gaussian_kernel_1d(dx, sigma) * gaussian_kernel_1d(dy, sigma) * gaussian_kernel_1d(dz, sigma)
                total_weight += weight
                total_value += grid[i][j][k] * weight
    return total_value / total_weight if total_weight > 0 else 0.0
```

## Subtopics

### [Gaussian Reconstruction Filter](2852-gaussian-reconstruction-filter.md)
The Gaussian Reconstruction Filter is a spatial weighting function applied to jittered sub-froxel samples to improve edge quality and stability compared to a box filter, based on distance from the froxel center. It is also used in A-buffer methods to compute data weights based on the Euclidean distance from a node to a data point. It sets itself apart from its sibling, the [Gaussian Kernel Volumetric Primitive](4010-gaussian-kernel-volumetric-primitive.md), by acting as a post-sampling reconstruction filter for discrete jittered points rather than defining the primitive's shape itself. Choose it when edge quality and stability in froxel-based rendering are prioritized over primitive definition.

### [Gaussian Kernel Volumetric Primitive](4010-gaussian-kernel-volumetric-primitive.md)
Gaussian Kernel Volumetric Primitive represents a 3D scene as a collection of volumetric primitives, where each primitive is a 3D Gaussian distribution parameterized by mean, covariance, and color. Unlike standard splatting methods that project Gaussians to 2D ellipses for rasterization, this method treats the Gaussian as a continuous density field in 3D space, enabling physically-based volume rendering via ray tracing. It solves the problem of efficiently simulating 3D structure details and volumetric effects without requiring explicit meshing or expensive neural network evaluations. Choose it when physically-based volumetric effects and 3D continuous density simulation are required.

### Gaussian Perturbation Kernel
A variant used in differentiable path tracing to handle shadow boundaries and reduce plateau artifacts [S4]. It computes the CDF by integrating the PDF, treating each halfspace separately and normalizing the PDF on the positive halfspace to integrate to 0.5 [S4]. Choose it when differentiable shadow boundary handling is needed.

## Operating characteristics
**Time and Memory Complexity:**
- The Gaussian kernel has infinite support, requiring truncation for practical implementation. The number of contributing samples depends on the truncation radius and $\sigma$ [S2, unofficial].
- Separability allows 3D reconstruction to be performed as three 1D passes, reducing computational complexity compared to full 3D convolution [S2, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** It is the only filter that is both separable and rotationally symmetric [S2, unofficial]. It provides smooth interpolation with infinite continuity in the derivative [S1, unofficial]. It is widely used in point-tossing approaches like splatting because it allows integrating one dimension out, performing 2D reconstruction instead of 3D [S2, unofficial].
- **Limitations:** It introduces a slight ripple (0.1%) in uniform functions [S1, unofficial]. It attenuates high frequencies, causing blurring [S2, unofficial]. It does not preserve uniform values exactly [S1, unofficial]. Interpolation cannot restore sharp edges that existed in the original function prior to sampling [S1, unofficial].

**When to Use:**
- When a radially symmetric interpolation kernel is needed [S1, unofficial].
- For grids that assume the frequency spectrum is radially bandlimited [S1, unofficial].
- In splatting methods where separability and rotational symmetry are beneficial [S2, unofficial].

**When Not to Use:**
- When sharp edge preservation is critical, as interpolation inherently smooths the signal and requires non-linear filtering to restore edges [S1, unofficial].
- When exact interpolation of uniform data is required [S1, unofficial].

## Background
Gaussian interpolation is cited in the context of volume rendering overviews [S1, unofficial] and parallel volume rendering algorithms [S2, unofficial]. It is also used in modern differentiable rendering techniques, such as plateau-reduced differentiable path tracing [S4]. The method is often compared with box, linear, cubic, and cardinal spline filters [S1, unofficial].

## Sources
[S1] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] Plateau-Reduced Differentiable Path Tracing, https://doi.org/10.1109/cvpr52729.2023.00417, fetched 2026-10-26
