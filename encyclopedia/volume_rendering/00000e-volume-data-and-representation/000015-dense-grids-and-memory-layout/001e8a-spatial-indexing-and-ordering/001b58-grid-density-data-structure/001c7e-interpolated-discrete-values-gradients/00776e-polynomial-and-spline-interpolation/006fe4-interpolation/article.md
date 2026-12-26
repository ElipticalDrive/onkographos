# Interpolation

Also called: Sampling Interpolation, Volume Interpolation

## Overview
Interpolation estimates volume values at arbitrary 3D locations where no discrete data was captured, which is essential for filling gaps between slices in CT or MRI scans [S1, unofficial]. It creates smooth and continuous representations of the 3D volume from discrete acquired data [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Discrete volume data $V$, query point $\mathbf{p}$, grid origin $\mathbf{x}_0$, and grid spacing $\mathbf{dx}$.
- Output: Interpolated scalar value $u(\mathbf{p})$.

**Data Structures:**
- $V$: A 3D array of voxel values. Layout is typically row-major or column-major depending on implementation, accessed via integer indices $(i, j, k)$ [G].

**Steps:**
1. **Coordinate Mapping:** Transform the query point $\mathbf{p}$ into local grid coordinates $\tilde{\mathbf{x}}$ using the formula $\tilde{\mathbf{x}} = (\mathbf{p} - \mathbf{x}_0) / \mathbf{dx}$ [G].
2. **Support Selection:** Identify the enclosing voxel or support set. For trilinear interpolation, this is the 8 corners of the voxel containing $\tilde{\mathbf{x}}$ [G].
3. **Fractional Offset Calculation:** Compute the fractional offsets $(tx, ty, tz)$ within the voxel: $tx = \tilde{x} - \lfloor \tilde{x} \rfloor$, $ty = \tilde{y} - \lfloor \tilde{y} \rfloor$, $tz = \tilde{z} - \lfloor \tilde{z} \rfloor$ [G].
4. **Weighted Summation:** Compute the value using basis functions. For trilinear interpolation, the value is calculated by sequentially interpolating along each axis [G].

**Pseudocode (Trilinear):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(V, p, origin, spacing):
    # Map to grid coordinates
    grid_p = [(p[d] - origin[d]) / spacing[d] for d in range(3)]

    # Clamp to valid grid range [0, N-1] to ensure fractional offsets stay in [0, 1)
    for d in range(3):
        grid_p[d] = max(0.0, min(len(V[d]) - 1.0, grid_p[d]))

    # Floor for correct negative coordinate handling; clamp indices to volume bounds
    i = math.floor(grid_p[0])
    j = math.floor(grid_p[1])
    k = math.floor(grid_p[2])

    # Fractional offsets
    tx = grid_p[0] - i
    ty = grid_p[1] - j
    tz = grid_p[2] - k

    # Fetch 8 neighbors
    v000 = V[i][j][k]
    v100 = V[i+1][j][k]
    v010 = V[i][j+1][k]
    v110 = V[i+1][j+1][k]
    v001 = V[i][j][k+1]
    v101 = V[i+1][j][k+1]
    v011 = V[i][j+1][k+1]
    v111 = V[i+1][j+1][k+1]

    # Interpolate along x
    v00 = v000 + tx * (v100 - v000)
    v01 = v010 + tx * (v110 - v010)
    v10 = v001 + tx * (v101 - v001)
    v11 = v011 + tx * (v111 - v011)

    # Interpolate along y
    v0 = v00 + ty * (v01 - v00)
    v1 = v10 + ty * (v11 - v10)

    # Interpolate along z
    return v0 + tz * (v1 - v0)
```

**Parameters:**
- Common methods include linear, trilinear, or cubic interpolation [S1, unofficial], though one source erroneously states they are excluded [S2, unofficial].
- Typical values for spacing $\mathbf{dx}$ depend on the acquisition resolution (e.g., CT slice thickness) [G].

**Edge Cases:**
- Boundary conditions: Indices must be clamped to valid volume bounds to prevent out-of-bounds access [G].
- Precision: Floating-point errors in coordinate mapping can lead to incorrect voxel selection near integer boundaries [G].

## Subtopics

### NURBS Spline Representation
Uses control points and weights for exact geometric representation. Choose for CAD or measurement coordinates. [G] [NURBS Spline Representation for Measurement Coordinates](16136-nurbs-spline-representation-for-measurement-coordinates.md)

### Scattered Data Interpolation
Uses nearest neighbors or global functions. Choose for unstructured data. [G] [Scattered Data Interpolation (Hardy/Shepard)](20173-scattered-data-interpolation-hardy-shepard.md)

## Operating characteristics
- **Time Complexity:** $O(1)$ per query for fixed-order interpolation (e.g., trilinear) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per query [G].
- **Strengths:** Simple to implement, computationally efficient, provides smooth results compared to nearest-neighbor [G].
- **Limitations:** Linear/trilinear methods introduce blurring; cubic methods may introduce overshoots (ringing artifacts) [G].
- **When to use:** Standard volume rendering where performance is critical and high-frequency detail preservation is not the primary goal [G].
- **When not to use:** When exact geometric boundaries must be preserved or when data is highly anisotropic with large gaps between slices requiring higher-order continuity [G].

## Background
Interpolation is a fundamental technique in volume rendering, particularly for medical imaging modalities like Computed Tomography (CT) and Magnetic Resonance Imaging (MRI) [S1, unofficial]. It addresses the problem of discrete acquisition data, where slices are separated by gaps, by estimating values at arbitrary locations along the ray path [S1, unofficial].

## Sources
[S1] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S2] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
