# Optional Sparse Sampling

## Overview
Optional Sparse Sampling is a rendering technique that trades accuracy for performance by computing accessibility values at a reduced resolution and reconstructing the full-screen result using a cross-bilateral filter [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Low-resolution accessibility values, full-resolution depth buffer, and full-resolution surface normal buffer [S1, unofficial].
*   **Output:** Full-resolution reconstructed image where sparse samples are interpolated to dense pixel values [S1, unofficial].

**Data Structures:**
*   **Sparse Sample Buffer:** Stores pre-computed integral values at the reduced resolution [S1, unofficial].
*   **Auxiliary Buffers:** Full-resolution depth and normal buffers used to guide the reconstruction filter [S1, unofficial].

**Algorithm Steps:**
1.  **Sparse Sampling:** Compute the volume integral (e.g., ambient occlusion) for a subset of pixels at a lower resolution [S1, unofficial].
2.  **Reconstruction Filter Setup:** Initialize a Gaussian cross-bilateral filter that weights contributions based on surface normal discrepancy and 3D distance between the desired and available samples [S1, unofficial].
3.  **Filter Application:** Apply the reconstruction filter to map sparse samples to full resolution. The filter is implemented as two separate 1D passes: first horizontal, then vertical [S1, unofficial].
4.  **Output:** The result is the full-resolution image with reconstructed values [S1, unofficial].

**Formulas:**
The Gaussian cross-bilateral filter weight $w$ between a target pixel $p$ and a source sample $s$ is defined by:
$$ w(p, s) = \exp\left(-\frac{\|\mathbf{n}_p - \mathbf{n}_s\|^2}{2\sigma_n^2}\right) \cdot \exp\left(-\frac{\|\mathbf{d}_p - \mathbf{d}_s\|^2}{2\sigma_d^2}\right) $$
Where:
*   $\mathbf{n}_p, \mathbf{n}_s$ are the surface normals at the target and source locations [S1, unofficial].
*   $\mathbf{d}_p, \mathbf{d}_s$ are the 3D positions at the target and source locations [S1, unofficial].
*   $\sigma_n, \sigma_d$ are the standard deviations for normal and distance falloff, respectively [G].

**Parameters:**
*   **Resolution Reduction:** Not given in the sources [S1, unofficial].
*   **Falloff Distance ($\delta$):** In the cited implementation, $\delta = 1.5$ m was used for ambient occlusion calculations [S1, unofficial].
*   **Search Radius:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Rapid Geometry Changes:** Undersampling is a source of error when geometry changes rapidly in screen space [S1, unofficial].
*   **Filter Masking:** If the sparsely sampled dimension is angular ($d\hat{\omega}$), the filter masks noise; if spatial ($d\vec{x}$), it masks aliasing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reconstruct_sparse_samples(sparse_buffer, full_res_depth, full_res_normals, sigma_n, sigma_d):
    """
    Reconstructs full-resolution image from sparse samples using a Gaussian cross-bilateral filter.
    sparse_buffer: dict mapping (x, y) -> value for low-res samples
    full_res_depth: 2D array of depth values
    full_res_normals: 2D array of surface normals (unit vectors)
    sigma_n, sigma_d: standard deviations for normal and distance falloff [G]
    """
    height, width = full_res_depth.shape
    result = [[0.0] * width for _ in range(height)]

    def compute_weight(n1, n2, d1, d2):
        normal_diff_sq = sum((a - b) ** 2 for a, b in zip(n1, n2))
        dist_diff_sq = (d1 - d2) ** 2
        w_n = math.exp(-normal_diff_sq / (2 * sigma_n ** 2))
        w_d = math.exp(-dist_diff_sq / (2 * sigma_d ** 2))
        return w_n * w_d

    # search_radius: not given in sources [S1, unofficial]
    SEARCH_RADIUS = 2

    # Horizontal pass
    temp = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            target_n = full_res_normals[y][x]
            target_d = full_res_depth[y][x]
            weighted_sum = 0.0
            weight_total = 0.0
            for dx in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
                sx = x + dx
                if 0 <= sx < width and (sx, y) in sparse_buffer:
                    src_n = full_res_normals[y][sx]
                    src_d = full_res_depth[y][sx]
                    w = compute_weight(target_n, src_n, target_d, src_d)
                    weighted_sum += sparse_buffer[(sx, y)] * w
                    weight_total += w
            temp[y][x] = weighted_sum / weight_total if weight_total > 0 else 0.0

    # Vertical pass
    for y in range(height):
        for x in range(width):
            target_n = full_res_normals[y][x]
            target_d = full_res_depth[y][x]
            weighted_sum = 0.0
            weight_total = 0.0
            for dy in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
                sy = y + dy
                if 0 <= sy < height and (x, sy) in sparse_buffer:
                    src_n = full_res_normals[sy][x]
                    src_d = full_res_depth[sy][x]
                    w = compute_weight(target_n, src_n, target_d, src_d)
                    weighted_sum += temp[sy][x] * w
                    weight_total += w
            result[y][x] = weighted_sum / weight_total if weight_total > 0 else 0.0

    return result
```

## Subtopics

### [Ordered Sparse Sampling](24819-ordered-sparse-sampling.md)
A single-pass post-process filtering algorithm that uses a sparse, ordered set of sampling points stored in a look-up table to smooth undersampled data. It prevents artifacts from abrupt filter radius changes at voxel boundaries and distinguishes itself from multi-pass smoothing methods by completing computation in a single pass. Choose this when single-pass performance is critical and ordered sampling patterns are beneficial.

## Operating characteristics
*   **Time Complexity:** Reconstruction passes account for 1.1–1.3 ms of total render time at 1280×720 resolution [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance Scaling:** Reconstruction time is independent of the resolution reduction factor [S1, unofficial].
*   **Strengths:** Trades accuracy for significant performance gains; effective at masking noise (for angular sampling) or aliasing (for spatial sampling) [S1, unofficial].
*   **Limitations:** Undersampling is a source of error when geometry changes rapidly in screen space [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** When geometry changes rapidly in screen space [S1, unofficial].

## Background
The method was introduced by Sean McGuire in the paper "Ambient Occlusion Volumes" (2010) [S1, unofficial]. It was implemented as part of a broader algorithm for computing ambient occlusion volumes, leveraging cross-bilateral filtering techniques previously established in computer graphics literature [S1, unofficial]. The implementation was tested on an Intel Dual-Quad Core2 processor (8 cores) and a GeForce GT 280 GPU at 1280×720 resolution [S1, unofficial].

## Sources
[S1] Ambient Occlusion Volumes, https://research.nvidia.com/sites/default/files/pubs/2010-06_Ambient-Occlusion-Volumes/McGuire10AOV.pdf, fetched 2026-10-28 (unofficial)
