# RoofGS

Also called: Roofline-Guided End-to-End Acceleration of 3D Gaussian Splatting

## Overview
RoofGS is an end-to-end acceleration method for 3D Gaussian Splatting that optimizes the rendering pipeline by aligning software strategies with hardware bottlenecks identified via the Roofline model [S1, unofficial]. It distinguishes itself from generic optimization by explicitly separating the pipeline into bandwidth-limited front-end stages and compute-intensive rasterization stages, applying memory-centric reductions to the former and instruction-level parallelism (ILP) enhancements to the latter [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ with attributes (position, covariance, spherical harmonics coefficients, opacity) and a camera view [S1, unofficial].
*   **Output:** A rendered 2D image with alpha-blended color and depth [S1, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Stored in a compact format. Standard single-precision spherical harmonics (SH) coefficients require 192 bytes per Gaussian for degree 3 ($3(D_{SH} + 1)^2 = 48$ coefficients across RGB channels) [S1, unofficial]. RoofGS quantizes all SH coefficients using a single shared scale factor to reduce the memory footprint [S1, unofficial].
*   **Sorting Keys:** Depth keys are compressed to reduce memory traffic during the radix sort stage [S1, unofficial].

**Method Steps:**
The pipeline is organized into two optimization phases based on the Roofline characterization [S1, unofficial]:

1.  **Memory-Bound Optimization (Front-End):**
    *   **Compact Attribute Storage:** Quantize spherical harmonics coefficients to reduce global memory traffic [S1, unofficial].
    *   **Dynamic Depth-Key Compression:** Compress the depth keys used for sorting to minimize memory bandwidth usage during the sorting phase [S1, unofficial].
    *   **Cross-Stage Kernel Fusion:** Fuse front-end kernels to reduce intermediate data movement and global memory accesses [S1, unofficial].

2.  **Compute-Bound Optimization (Rasterization):**
    *   **Dual-Pixel ILP:** Reformulate the per-pixel Gaussian evaluation to increase instruction-level parallelism inside the blending loop [S1, unofficial].
    *   **Fast Exponential Evaluation:** Optimize the computation of the opacity contribution [S1, unofficial].
    *   **Gaussian Power Calculation:** The exponent term $p(x, y)$ is calculated as:
        $$ p(x, y) = -\frac{1}{2} \left( a(x - w)^2 + b(x - u)(y - v) + c(y - v)^2 \right) $$
        where $(x, y)$ is the pixel coordinate, $(w, u)$ is the projected 2D mean of the Gaussian, and $a, b, c$ are derived from the projected 2D covariance matrix [S1, unofficial].
    *   **Opacity Contribution:** The unclamped opacity contribution is computed as:
        $$ \tilde{\alpha}(x, y) = o \exp(p(x, y)) $$
        where $o$ is the base opacity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rasterize_gaussian(gaussian, pixel_coords):
    """
    Computes the opacity contribution for a Gaussian at given pixel coordinates.
    Optimized for ILP and fast exponential evaluation.
    """
    # 1. Retrieve attributes
    opacity = gaussian.opacity
    mean_2d = gaussian.projected_mean  # (w, u)
    cov_2d = gaussian.projected_covariance  # 2x2 matrix [[a, b], [b, c]]

    w, u = mean_2d[0], mean_2d[1]
    a, b, c = cov_2d[0, 0], cov_2d[0, 1], cov_2d[1, 1]

    # 2. Compute Gaussian Power p(x,y) for a batch of pixels in parallel (ILP)
    # Formula: p(x, y) = -0.5 * (a*(x - w)^2 + b*(x - u)*(y - v) + c*(y - v)^2)
    x = pixel_coords[:, 0]
    y = pixel_coords[:, 1]

    dx_w = x - w
    dy_v = y - v
    dx_u = x - u

    power = -0.5 * (a * dx_w**2 + b * dx_u * dy_v + c * dy_v**2)

    # 3. Fast Exponential Evaluation
    # Compute opacity contribution: alpha = o * exp(power)
    # math.exp is used; in practice, hardware provides fast approximations [G]
    alpha = opacity * math.exp(power)

    return alpha
```

**Parameters:**
*   **SH Degree:** Typically 3, requiring 48 coefficients per Gaussian in single precision before compression [S1, unofficial].
*   **Quantization Scale:** A single shared scale factor for all SH coefficients [S1, unofficial].

**Edge Cases:**
*   **Degenerate Covariance:** If the projected covariance is singular, the Gaussian power calculation may become unstable [G]. Add a small epsilon to the diagonal of the covariance matrix before decomposition.

## Subtopics

### [Roofline-guided stage-wise optimization](9841-roofline-guided-stage-wise-optimization.md)
A methodology that uses stage-wise performance characterization to match optimization strategies to the dominant hardware constraints of the baseline pipeline, by reducing intermediate data movement in the front end and reducing arithmetic overhead in rasterization. It solves the problem of uncoordinated software optimization in volume rendering contexts, where different stages of the rendering pipeline are bottlenecked by different hardware resources (memory bandwidth vs. compute throughput). It sets itself apart from generic optimization by explicitly using the Roofline model to identify the "knee" point and applying memory-centric optimizations to stages below it and compute-centric optimizations to stages near it.

## Operating characteristics
*   **Time Complexity:** The sorting stage is $O(N \log N)$ or $O(N)$ depending on the radix sort implementation, but optimized via key compression [S1, unofficial]. The rasterization stage is $O(P \cdot K)$ where $P$ is the number of pixels and $K$ is the number of Gaussians per pixel, optimized for ILP [S1, unofficial].
*   **Memory Complexity:** Reduced by compact attribute storage and dynamic depth-key compression [S1, unofficial]. The memory bandwidth requirement is significantly lowered compared to baseline 3DGS [S1, unofficial].
*   **Performance:** RoofGS achieves end-to-end acceleration by addressing both memory-bound and compute-bound bottlenecks [S1, unofficial]. The rasterization stage, previously compute-bound, benefits from increased ILP [S1, unofficial].
*   **Strengths:** Significant reduction in global memory traffic and improved arithmetic throughput utilization [S1, unofficial].
*   **Limitations:** The optimization is specific to the hardware architecture characterized by the Roofline model [S1, unofficial].

## Background
RoofGS was introduced in the paper "RoofGS: Roofline-Guided End-to-End Acceleration of 3D Gaussian Splatting" [S1, unofficial]. It builds on the observation that the 3D Gaussian Splatting pipeline has distinct memory-bound and compute-bound stages, and applies targeted optimizations to each [S1, unofficial].

## Sources
[S1] RoofGS: Roofline-Guided End-to-End Acceleration of 3D Gaussian Splatting, https://arxiv.org/abs/2608.15785, fetched 2026-10-29 (unofficial)
