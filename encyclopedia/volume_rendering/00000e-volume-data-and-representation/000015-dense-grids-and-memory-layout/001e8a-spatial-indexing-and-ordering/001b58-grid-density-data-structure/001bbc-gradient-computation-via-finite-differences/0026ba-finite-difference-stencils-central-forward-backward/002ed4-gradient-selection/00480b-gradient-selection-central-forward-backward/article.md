# Gradient Selection — Central/Forward/Backward

Also called: Finite Difference Gradient Selection

## Overview
This method estimates the spatial gradient of a scalar volume field at a specified position using central, forward, or backward finite difference approximations, selecting the scheme based on proximity to data boundaries [S1, unofficial]. It provides a fixed-grid gradient computation alternative to on-the-fly interpolation methods [G].

## How it works
**Inputs:**
- `current`: The scalar value at the current sample position.
- `next`: The scalar value at the position one step forward along the gradient axis.
- `prev`: The scalar value at the position one step backward along the gradient axis.
- `i`: The axis index being altered (typically the z-axis) [S1, unofficial].
- `min`: The minimum valid axis value (normally 0) [S1, unofficial].
- `max`: The maximum valid axis value (normally axis length - 1) [S1, unofficial].

**Outputs:**
- `gradient`: The estimated derivative value along the specified axis.

**Data Structures:**
- Scalar values are accessed directly from the underlying grid buffer [G].

**Steps:**
1. Compare the integer index `i` against the boundaries `min` and `max` to determine the difference scheme [S1, unofficial].
2. If `min < i < max - 1`, compute the central difference: `gradient = next - prev` [S1, unofficial].
3. If `i <= min`, compute the forward difference: `gradient = next - current` [S1, unofficial].
4. If `i >= max - 1`, compute the backward difference: `gradient = current - prev` [S1, unofficial].
5. For non-integer positions, interpolate the required voxel values (`current`, `next`, `prev`) using a helper function (e.g., `getRealVoxel`) before applying the difference formulas [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient(current, next_val, prev_val, i, min_idx, max_idx):
    """
    Computes the gradient along a single axis using finite differences.
    """
    if min_idx < i < max_idx - 1:
        return next_val - prev_val
    elif i <= min_idx:
        return next_val - current
    elif i >= max_idx - 1:
        return current - prev_val
    # [G] Fallback for degenerate cases (e.g., single-voxel axis)
    return next_val - prev_val
```

**Parameters:**
- `i`: The axis index being altered [S1, unofficial].
- `min`: Minimum valid axis value, normally 0 [S1, unofficial].
- `max`: Maximum valid axis value, normally `axis_length - 1` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Forward and backward differences are used at the lower and upper boundaries, respectively [S1, unofficial].
- **Non-Integer Positions:** The integer logic requires pre-interpolation of voxel values using a helper like `getRealVoxel` [S1, unofficial].
- **Single Voxel Axis:** If `axis_length` is 1, `min` equals `max - 1`. The condition `i >= max - 1` triggers, returning `current - prev`. Accessing `prev` at index -1 requires a boundary guard or padding [G].

## Subtopics

### [Gradient Estimation via On-the-Fly Interpolation](13587-gradient-estimation-via-on-the-fly-interpolation.md)
Gradient Estimation via On-the-Fly Interpolation is a shading optimization in volume rendering where the gradient field is computed dynamically during ray integration rather than being precomputed and cached in memory. It solves the problem of excessive memory bandwidth consumption and storage overhead associated with storing precomputed gradient vectors, which increase the memory footprint by a factor of three. Unlike [Gradient Selection — Central/Forward/Backward](12132-gradient-selection-central-forward-backward.md), which computes gradients at fixed grid points, this method interpolates the required support samples on the fly to estimate the gradient at arbitrary sample positions $(x,y,z)$. It trades compute time for storage space, leveraging the spatial and temporal locality of the six-point stencil operation to often outperform precomputed gradient approaches.

#### Compiler Gradient Averaging for Single Discontinuity Assumption
This variant addresses the violation of the single discontinuity assumption in gradient approximation by averaging gradients between two smaller non-overlapping pre-filtering kernels: $[-\Delta x, 0]$ and $[0, \Delta x]$, where $\Delta x$ is the sample spacing on the regular grid [S2]. This approach allows the compiler to correctly handle discontinuities whose frequency is below the Nyquist limit, such as one-pixel speckles, by accounting for discontinuities on both sides [S2]. In the case of a single sampling axis, it draws 3 samples along the sampling axis for each location where the gradient is approximated, allowing samples to be shared between neighboring locations [S2]. To prevent incorrect approximation due to multiple discontinuities represented by different continuous functions, the compiler nullifies the contribution (outputs zero gradient) if multiple discontinuities are detected [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample per axis [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Accuracy:** Not given in the sources.
- **Strengths:** Simple arithmetic operations and boundary checks [G].
- **Limitations:** Accuracy degrades at boundaries due to first-order schemes [G].

## Background
This method is implemented in educational and research volume rendering applications, such as the `joshcodd/volume-rendering` project [S1, unofficial]. It is also extended in compiler-based shading optimization research to handle discontinuities in shader programs [S2].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
