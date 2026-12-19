# Gradient Estimation via On-the-Fly Interpolation

Also called: Gradient Estimation via Central Differencing, Interpolated Gradient Estimation, On-the-Fly Gradient Computation

## Overview
Gradient Estimation via On-the-Fly Interpolation is a shading optimization in volume rendering where the gradient field is computed dynamically during ray integration rather than being precomputed and cached in memory [S2, unofficial][S3, book]. It solves the problem of excessive memory bandwidth consumption and storage overhead associated with storing precomputed gradient vectors, which increase the memory footprint by a factor of three [S2, unofficial]. Unlike [Gradient Selection — Central/Forward/Backward](12132-gradient-selection-central-forward-backward.md), which computes gradients at fixed grid points, this method interpolates the required support samples on the fly to estimate the gradient at arbitrary sample positions $(x,y,z)$ [S3, book]. It trades compute time for storage space, leveraging the spatial and temporal locality of the six-point stencil operation to often outperform precomputed gradient approaches [S2, unofficial].

## How it works
**Inputs:**
*   Volume data $V$ stored in a dense grid (e.g., Z-ordered or linear array) [G].
*   Ray parameters: origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
*   Sample position $\mathbf{p} = (x, y, z)$ along the ray [G].

**Outputs:**
*   Gradient vector $\mathbf{g} = [g_x, g_y, g_z]^T$ at position $\mathbf{p}$ [S3, book].

**Data Structures:**
*   The volume data $V$ is accessed via trilinear interpolation filters [S3, book].
*   The method does not store a separate gradient grid [S3, book].

**Steps:**
1.  **Identify Support Samples:** For a given sample position $\mathbf{p} = (x, y, z)$, identify the six neighboring grid points required for central differencing: $V(x-1, y, z)$, $V(x+1, y, z)$, $V(x, y-1, z)$, $V(x, y+1, z)$, $V(x, y, z-1)$, $V(x, y, z+1)$ [S3, book].
2.  **Interpolate Support Values:** Since $\mathbf{p}$ is typically not aligned with grid integers, the values at these six neighbor positions must be interpolated from the underlying voxel data [S3, book].
3.  **Compute Gradient:** Calculate the gradient components using central differences at each ray integration step [S2, unofficial]. The gradient vector $\mathbf{g}$ is computed as:
    $$
    \begin{bmatrix} g_x \\ g_y \\ g_z \end{bmatrix} = \begin{bmatrix} V(x-1, y, z) \\ V(x, y-1, z) \\ V(x, y, z-1) \end{bmatrix} - \begin{bmatrix} V(x+1, y, z) \\ V(x, y+1, z) \\ V(x, y, z+1) \end{bmatrix}
    $$
    [S3, book].
4.  **Normalization:** Use $\mathbf{g}$ to compute the surface normal $\mathbf{n} = \frac{\mathbf{g}}{\|\mathbf{g}\|}$ for illumination calculations [S3, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear(volume, x, y, z):
    """Standard trilinear interpolation assuming uniform grid spacing of 1.0."""
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Clamp indices to grid bounds [G]
    ix = max(0, min(ix, volume.shape[0] - 2))
    iy = max(0, min(iy, volume.shape[1] - 2))
    iz = max(0, min(iz, volume.shape[2] - 2))
    c000 = volume[ix, iy, iz]
    c100 = volume[ix+1, iy, iz]
    c010 = volume[ix, iy+1, iz]
    c110 = volume[ix+1, iy+1, iz]
    c001 = volume[ix, iy, iz+1]
    c101 = volume[ix+1, iy, iz+1]
    c011 = volume[ix, iy+1, iz+1]
    c111 = volume[ix+1, iy+1, iz+1]
    c00 = c000 * (1 - fx) + c100 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz

def estimate_gradient_on_the_fly(volume, pos_x, pos_y, pos_z):
    """
    Estimates the gradient at a continuous position (pos_x, pos_y, pos_z)
    by interpolating support samples on the fly.
    
    Args:
        volume: 3D numpy array or similar supporting indexing.
        pos_x, pos_y, pos_z: Continuous coordinates of the sample point.
        
    Returns:
        g: Tuple (gx, gy, gz) representing the gradient vector.
    """
    # Step 1 & 2: Interpolate the 6 support samples for central differencing
    val_left_x = trilinear(volume, pos_x - 1.0, pos_y, pos_z)
    val_right_x = trilinear(volume, pos_x + 1.0, pos_y, pos_z)
    val_left_y = trilinear(volume, pos_x, pos_y - 1.0, pos_z)
    val_right_y = trilinear(volume, pos_x, pos_y + 1.0, pos_z)
    val_left_z = trilinear(volume, pos_x, pos_y, pos_z - 1.0)
    val_right_z = trilinear(volume, pos_x, pos_y, pos_z + 1.0)
    
    # Step 3: Compute central differences per [S3, book]
    gx = val_left_x - val_right_x
    gy = val_left_y - val_right_y
    gz = val_left_z - val_right_z
    
    return (gx, gy, gz)
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** If the sample position is near the volume boundary, neighbors may fall outside the grid [G].
*   **Interpolation Quality:** Gradients are significantly more sensitive to the quality of the interpolation filter than the function values themselves because they are used in illumination calculations involving normalization of normal vectors [S3, book][S1, unofficial].
*   **Precision:** The subtraction of two interpolated values can amplify quantization noise if the volume data has low precision [G].

## Subtopics

### High-Quality Rendering Gradient Approximation
A variant that uses an extended neighborhood of samples (S, A, B, C sets) to compute a more accurate gradient via multi-step interpolation [S4]. It fetches the 8 corner samples (S-set) and adjacent samples (A-set) in a single memory access, computes x-components of gradients at original sample points ($G_{x,l0} = (S_1 - A_1)/2$, $G_{x,l7} = (A_6 - S_6)/2$), tri-linearly interpolates these x-components, and uses B and C sets for y and z components [S4]. It requires 4 memory accesses per resample location and runs at approximately one-fourth the speed of the basic High-Speed (on-the-fly) mode due to increased memory traffic [S4].

### On-the-fly Gradient Estimation with Refined Caching
A technique that caches gradients computed on-the-fly to avoid redundant computations, which are frequent because multiple resampling positions within a cell share corner gradients (e.g., 32 redundant computations per corner in 2D) [S5]. It avoids the memory bandwidth bottleneck of pre-computed gradients while leveraging CPU throughput [S5]. It requires gradient estimation schemes suitable for caching, such as Continuous Derivative, Analytic Derivative, Interpolation First, or Derivative First [S5].

## Operating characteristics
*   **Time Complexity:** O(1) per sample, requiring six trilinear interpolations and three subtractions [G].
*   **Memory Complexity:** O(1) auxiliary memory per sample, as no gradient grid is stored [G].
*   **Performance:** On-the-fly computation was found to be faster than precomputed gradients by an average of 8.2% on Intel/Nehalem, 19.4% on AMD/MagnyCours, and 80.7% on NVIDIA/Fermi [S2, unofficial]. This performance gain is attributed to the significant spatial and temporal locality of the six-point stencil operation, whereas precomputed gradients cause additional cache pressure from loading from a separate memory buffer [S2, unofficial].
*   **Strengths:** Lower memory footprint; avoids memory bandwidth bottlenecks; exploits data locality; faster on modern hardware where CPU throughput exceeds memory bandwidth growth [S2, unofficial][S5].
*   **Limitations:** Higher computational cost per sample; sensitive to interpolation filter quality; redundant computations can occur if not cached (addressed by Refined Caching variant) [S3, book][S5].
*   **When to use:** When memory bandwidth is a bottleneck or storage for precomputed gradients is prohibitive, and compute units can handle the six-point stencil [S2, unofficial][S5].
*   **When not to use:** When extreme gradient accuracy is required and interpolation artifacts are unacceptable, or when hardware throughput is too low to offset memory latency [S3, book][S1, unofficial].

## Background
The method originates from the trade-off between storage space and compute time in volume rendering shading calculations [S2, unofficial]. It is described as one of three popular methods to estimate gradients from volume data, alongside precomputing gradients at grid points and using gradient filters [S3, book]. The approach leverages the observation that the six-point stencil operation has significant locality, making it efficient despite the lack of precomputed data [S2, unofficial]. It is often compared to the gradient filter method, which has higher complexity but may offer better accuracy [S1, unofficial][S3, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Multi-core and Many-core Shared-memory Parallel Raycasting Volume Rendering Optimization and Tuning, https://digital.library.unt.edu/ark:/67531/metadc829701/?q=empty space skipping volume rendering, fetched 2026-10-28 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
[S5] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
