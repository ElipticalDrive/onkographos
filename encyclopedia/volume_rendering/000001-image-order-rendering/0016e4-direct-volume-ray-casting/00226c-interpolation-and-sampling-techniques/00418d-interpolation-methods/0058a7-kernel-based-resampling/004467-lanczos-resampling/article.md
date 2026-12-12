# Lanczos Resampling

Also called: Lanczos kernel

## Overview
Lanczos resampling is an interpolation technique used to resample (downsample or upsample) volumetric data by replacing each selected sample with a translated copy of the Lanczos kernel, which is a limited Sinc function [S1, unofficial]. It is chosen when higher quality reconstruction is required than linear or cubic interpolation can provide, specifically to reduce aliasing artifacts while maintaining sharper edges than Gaussian or box filters, at the cost of increased computational complexity and potential ringing artifacts (Gibbs phenomenon) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A discrete volumetric dataset $V$ defined on a grid, and a target continuous coordinate $\mathbf{p} = (x_p, y_p, z_p)$ where the value is desired [G].
*   **Output:** A scalar value $V(\mathbf{p})$ representing the interpolated intensity at $\mathbf{p}$ [G].

**Data Structures:**
*   The kernel is defined by a single parameter $a$, the "Lanczos order" or support radius, which is typically an integer $\ge 2$ [G].
*   The kernel function $L(x)$ is separable, allowing 3D interpolation to be decomposed into three 1D passes [S2, unofficial].

**Kernel Formula:**
The 1D Lanczos kernel $L(x)$ is defined as the product of two sinc functions, truncated to a finite support $[-a, a]$ [S1, unofficial]:

$$
L(x) = \begin{cases} 
\text{sinc}(\pi x) \cdot \text{sinc}\left(\frac{\pi x}{a}\right) & \text{if } |x| < a \\
0 & \text{otherwise}
\end{cases}
$$

Where $\text{sinc}(u) = \frac{\sin(u)}{u}$, with $\text{sinc}(0) = 1$ [G].

**Algorithm Steps:**
1.  **Determine Support:** For a query point $\mathbf{p}$ and kernel order $a$, identify the integer grid coordinates within the support range $[ \lfloor x_p - a \rfloor, \lceil x_p + a \rceil ]$ for each axis [G].
2.  **Calculate Weights:** For each neighbor voxel $(i, j, k)$ within the support, compute the 1D kernel weights $w_x = L(i - x_p)$, $w_y = L(j - y_p)$, and $w_z = L(k - z_p)$ [G].
3.  **Accumulate:** Sum the product of the voxel values and the separable weights:
    $$
    V(\mathbf{p}) = \sum_{i} \sum_{j} \sum_{k} V(i, j, k) \cdot w_x \cdot w_y \cdot w_z
    $$
    [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sinc(x):
    """Standard sinc function sin(pi*x)/(pi*x) with limit 1 at x=0."""
    if x == 0:
        return 1.0
    return math.sin(math.pi * x) / (math.pi * x)

def lanczos_kernel(x, a):
    """
    Compute the 1D Lanczos kernel value.
    :param x: Distance from the sample center.
    :param a: Lanczos order (support radius).
    :return: Kernel weight.
    """
    if abs(x) >= a:
        return 0.0
    return sinc(x) * sinc(x / a)

def lanczos_interpolate(volume, p, a, bounds):
    """
    Interpolate value at continuous point p using Lanczos resampling.
    :param volume: 3D array of voxel values.
    :param p: Tuple (x, y, z) of continuous coordinates.
    :param a: Lanczos order (integer >= 2).
    :param bounds: Tuple ((xmin, xmax), (ymin, ymax), (zmin, zmax)).
    :return: Interpolated scalar value.
    """
    x_p, y_p, z_p = p
    
    # Determine bounds for the kernel support
    x_min = max(bounds[0][0], int(math.floor(x_p - a)))
    x_max = min(bounds[0][1], int(math.ceil(x_p + a)))
    y_min = max(bounds[1][0], int(math.floor(y_p - a)))
    y_max = min(bounds[1][1], int(math.ceil(y_p + a)))
    z_min = max(bounds[2][0], int(math.floor(z_p - a)))
    z_max = min(bounds[2][1], int(math.ceil(z_p + a)))

    result = 0.0
    
    # Separable accumulation
    for i in range(x_min, x_max + 1):
        wx = lanczos_kernel(i - x_p, a)
        if wx == 0.0:
            continue
        for j in range(y_min, y_max + 1):
            wy = lanczos_kernel(j - y_p, a)
            if wy == 0.0:
                continue
            for k in range(z_min, z_max + 1):
                wz = lanczos_kernel(k - z_p, a)
                result += volume[i, j, k] * wx * wy * wz
                
    return result
```

**Parameters:**
*   **Lanczos Order ($a$):** Determines the support radius [G]. Higher $a$ increases sharpness but also computational cost and ringing [G].

**Edge Cases and Pitfalls:**
*   **Ringing:** Because the Lanczos kernel is a windowed sinc function, it has negative lobes. This can cause overshoot and ringing artifacts near sharp discontinuities in the volume data [G].
*   **Boundary Conditions:** The kernel is zero outside $[-a, a]$. Care must be taken to clamp grid indices to valid volume bounds to avoid out-of-bounds memory access [G].
*   **Normalization:** Unlike some kernels, the Lanczos kernel is not strictly normalized to sum to 1 for all positions. This can lead to slight intensity shifts if not accounted for, though it is often accepted in practice for its frequency response properties [G].

## Subtopics

### High-Quality Resampling (3D Lanczos via 2D Targets)
A technique to perform 3D Lanczos resampling on GPUs that lack native 3D render targets by decomposing the 3D filter into sequential 1D filters along the major axes, using 2D render targets and texture shifting [S2, unofficial]. This approach is necessary because native 3D render targets were not supported at the time of the source's writing [S2, unofficial].
*   **Method:** For a Lanczos order of $N=3$:
    1.  Use the 3D input texture six times, shifted each time by one voxel along the z-axis [S2, unofficial].
    2.  Use two weighting textures for the six weights [S2, unofficial].
    3.  Sum weighted input voxels and store in a $6 \times 6 \times 6$ intermediate output texture [S2, unofficial].
    4.  Perform the same operation for the y-axis using the 6 previously generated textures, leading to six new intermediate output textures [S2, unofficial].
    5.  Use these textures, each shifted by one pixel along the x-axis, leading to the final texture [S2, unofficial].
*   **Parameters:** Lanczos Order $N$ determines the number of passes. For $N=3$, 43 passes are required ($36+6+1$). For $N=2$, 21 passes are required [S2, unofficial].
*   **Pitfalls:** Hardware limitations regarding 3D render targets necessitate this split-axis approach, which increases the number of rendering passes significantly compared to a naive 3D implementation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(a^3)$ per query point, where $a$ is the Lanczos order [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per query, or $O(a^3)$ if storing intermediate textures for the GPU split-stream method [G].
*   **Performance:** The split-axis rendering approach for 3D Lanczos on GPU requires 43 passes for $N=3$ and 21 passes for $N=2$ [S2, unofficial]. This is significantly more expensive than linear or cubic interpolation [G].
*   **Strengths:** High-quality reconstruction with reduced aliasing compared to lower-order filters. Good balance between sharpness and smoothness when $a$ is chosen appropriately [G].
*   **Limitations:** Susceptible to ringing artifacts. Computationally expensive, especially on hardware lacking native 3D texture support or high-throughput fragment processing [G].

## Background
Lanczos resampling is named after the mathematician Cornelius Lanczos [G]. It is widely used in image and volume processing for its superior frequency response compared to polynomial interpolators [G]. In the context of volume rendering, it is used to resample volumetric medical images, often as a preprocessing step or within neural network architectures like SIREN (Sinusoidal Representation Networks) to compress high-resolution data [S1, unofficial]. GPU implementation details for 3D Lanczos resampling were documented using a split-axis approach to 2D render targets [S2, unofficial].

## Sources
[S1] Bournemouth University Research Online [BURO] - A Novel Implicit Neural Representation for Volume Data., https://eprints.bournemouth.ac.uk/38355/, fetched 2026-10-29 (unofficial)
[S2] (PDF) Fourier volume rendering on the GPU using a split- ..., https://www.researchgate.net/publication/220838994_Fourier_volume_rendering_on_the_GPU_using_a_split-stream-FFT, fetched 2026-10-31 (unofficial)
