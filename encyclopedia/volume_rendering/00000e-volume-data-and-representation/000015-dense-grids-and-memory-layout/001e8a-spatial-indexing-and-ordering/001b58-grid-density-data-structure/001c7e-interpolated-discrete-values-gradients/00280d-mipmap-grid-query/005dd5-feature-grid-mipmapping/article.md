# Feature Grid Mipmapping

Also called: Level-of-detail feature weighting, Level-of-detail for volumetric objects, Mip-mapped features

## Overview
Feature Grid Mipmapping is a level-of-detail (LOD) technique for neural radiance fields that improves rendering quality by eliminating aliasing artifacts in distant areas and revealing finer details in high-resolution regions [S1]. It addresses the performance and visual degradation issues inherent in querying high-resolution feature grids for objects at varying distances, particularly in virtual reality (VR) where dynamic camera movement exacerbates aliasing [S2, unofficial]. Non-mip-mapped features may bake in dynamic shadows from training rigs or fail to model color correctly, whereas this method uses distance-aware feature selection to produce cleaner geometry and appearance [S1]. The multi-level downsampling inherently applies implicit lowpass filtering to eliminate aliasing [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A hierarchy of 3D feature grids spanning levels $0$ to $L-1$, where level $0$ is the full-resolution grid and higher levels are progressively downsampled [S2, unofficial]. The current viewpoint position $\mathbf{v}$ [G].
*   **Output:** Interpolated feature values $\mathbf{f}$ at a query point $\mathbf{p}$ [G].

**Data Structures**
The method relies on a hierarchy of 3D feature grids constructed by trilinearly downsampling a full-resolution grid to multiple lower-resolution levels [S2, unofficial]. Level $l$ has resolution $R_l \times R_l \times R_l$, where $R_0$ is the base resolution and $R_l = R_0 / 2^l$ based on the parent method's 2x scaling assumption [G]. Query coordinates are assumed to be normalized to the grid's voxel dimensions [G].

**Steps**
1.  **Grid Construction:** Create a hierarchy of feature grids by trilinearly downsampling the full-resolution (level $0$) 3D feature grid to multiple lower-resolution levels [S2, unofficial].
2.  **Distance Calculation:** Compute the Euclidean distance $d$ from the viewpoint to the query point [G].
3.  **Level Selection:** Adaptively select two adjacent grid levels, $l_1$ and $l_2$, appropriate for the calculated distance $d$ [S2, unofficial].
4.  **Grid Query:** Sample the feature values $\mathbf{f}_{l_1}$ and $\mathbf{f}_{l_2}$ at point $\mathbf{p}$ from the selected grids using trilinear interpolation [G].
5.  **Interpolation:** Linearly interpolate the feature values from the two selected grid levels to produce the final feature vector $\mathbf{f}$ [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def query_feature_mipmap(grids, viewpoint, point):
    """
    grids: List of 3D feature arrays, where grids[0] is full resolution.
    viewpoint: 3D tuple/array, camera position.
    point: 3D tuple/array, query position normalized to grid voxel coordinates.
    """
    # Calculate Euclidean distance from viewpoint to point
    distance = sum((p - v) ** 2 for p, v in zip(point, viewpoint)) ** 0.5

    # Map distance to a continuous level index; exact mapping not specified in sources [G]
    # Standard mipmap level selection uses a logarithmic scale relative to cell size
    level_float = math.log2(max(1.0, distance))

    level_low = int(level_float)
    level_high = level_low + 1

    # Clamp levels to valid range [0, num_levels - 1]
    num_levels = len(grids)
    level_low = max(0, min(level_low, num_levels - 1))
    level_high = max(0, min(level_high, num_levels - 1))

    # If both levels clamp to the same index, return directly
    if level_low == level_high:
        return trilinear(grids[level_low], point)

    # Linear interpolation helper
    def lerp(a, b, t):
        return a + t * (b - a)

    # Trilinear interpolation helper
    def trilinear(grid, p):
        x, y, z = p
        ix, iy, iz = int(x), int(y), int(z)
        fx, fy, fz = x - ix, y - iy, z - iz

        # Clamp indices to valid bounds for interpolation
        ix = max(0, min(ix, grid.shape[0] - 2))
        iy = max(0, min(iy, grid.shape[1] - 2))
        iz = max(0, min(iz, grid.shape[2] - 2))

        # Fetch 8 corner values
        c000 = grid[ix, iy, iz]
        c100 = grid[ix+1, iy, iz]
        c010 = grid[ix, iy+1, iz]
        c110 = grid[ix+1, iy+1, iz]
        c001 = grid[ix, iy, iz+1]
        c101 = grid[ix+1, iy, iz+1]
        c011 = grid[ix, iy+1, iz+1]
        c111 = grid[ix+1, iy+1, iz+1]

        # Interpolate along x
        c00 = lerp(c000, c100, fx)
        c01 = lerp(c010, c110, fx)
        c10 = lerp(c001, c101, fx)
        c11 = lerp(c011, c111, fx)
        # Interpolate along y
        c0 = lerp(c00, c01, fy)
        c1 = lerp(c10, c11, fy)
        # Interpolate along z
        return lerp(c0, c1, fz)

    # Query both levels and blend
    f_low = trilinear(grids[level_low], point)
    f_high = trilinear(grids[level_high], point)
    t = level_float - level_low
    # Clamp t to [0, 1] to handle floating point inaccuracies or clamping edge cases
    t = max(0.0, min(1.0, t))
    return lerp(f_low, f_high, t)
```

**Parameters**
*   **Number of Levels:** Not given in the sources.
*   **Downsampling Factor:** Trilinear downsampling is used [S2, unofficial]. The parent method implies 2x scaling relationships per level [G].

**Edge Cases and Pitfalls**
*   **Aliasing:** Severe aliasing artifacts can occur in VR due to varying distances; this method eliminates them via implicit lowpass filtering [S2, unofficial].
*   **Dynamic Shadows:** Non-mip-mapped features may bake in dynamic shadows from the rig in training data, which are modeled by high-frequency levels and addressed by this distance-aware approach [S1].
*   **Capacity Allocation:** High-resolution hash grids are specifically allocated to areas rich in fine details in training views, allowing the model to automatically allocate more capacity for these parts [S1].

## Operating characteristics
*   **Performance:** Querying high-resolution feature grids can become expensive with many visible objects; this method makes feature querying for far-away objects faster by using lower-resolution grids [S2, unofficial].
*   **Visual Quality:** Eliminates aliasing for distant areas and reveals more detail compared to non-mip-mapped features [S1]. Provides cleaner geometry and appearance in ambiguous spaces [S1].
*   **VR Suitability:** Critical for high-fidelity rendering results that contribute to a pleasant VR experience, achieving significantly higher resolution, frame rate, and visual fidelity required for comfortable VR viewing [S1].

## Background
The method was developed for high-fidelity virtualized walkable spaces in VR, integrated into a pipeline that uses a multi-camera rig for HDR photo capture and a perceptual color space for HDR model optimization [S1]. It addresses the challenges of rendering neural radiance fields in VR, where comfortable viewing requires high frame rates and visual fidelity [S1]. The technique is part of a broader system designed to cross all stages of the rendering pipeline to meet the resolution and frame rate demands of comfortable VR viewing [S1].

## Sources
[S1] VR-NeRF: High-Fidelity Virtualized Walkable Spaces, https://doi.org/10.1145/3610548.3618139, fetched 2026-10-28
[S2] Neural Assets: Volumetric Object Capture and Rendering for Interactive Environments, https://core.ac.uk/download/552466290.pdf, fetched 2026-10-30 (unofficial)
