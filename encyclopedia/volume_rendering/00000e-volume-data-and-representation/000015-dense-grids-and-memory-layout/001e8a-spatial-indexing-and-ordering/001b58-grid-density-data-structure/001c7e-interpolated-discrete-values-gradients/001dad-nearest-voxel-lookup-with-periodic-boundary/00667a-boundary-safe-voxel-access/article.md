# Boundary-Safe Voxel Access

Also called: nearestPixel, pixelAt

## Overview
Boundary-Safe Voxel Access provides safe access to voxel data, returning a defined `nullval` for out-of-bounds coordinates and supporting nearest-neighbor sampling via rounding [S1, unofficial]. It differs from [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md) by returning a sentinel value instead of wrapping indices, and from [Nearest Neighbor Interpolation](5891-nearest-neighbor-interpolation.md) by treating boundary checking as a distinct access pattern rather than a sampling filter [S1, unofficial].

## How it works
**Inputs:**
- `p`: A 3D point with floating-point coordinates $(p_x, p_y, p_z)$ representing the sample location in grid space [S1, unofficial].
- `X, Y, Z`: Integer dimensions of the voxel grid along the x, y, and z axes respectively [S1, unofficial].
- `data`: A flat array of voxel values [S1, unofficial].
- `nullval`: The value returned when coordinates are out of bounds [S1, unofficial].

**Outputs:**
- The voxel value at the nearest integer grid coordinate if within bounds, otherwise `nullval` [S1, unofficial].

**Data Structures:**
The voxel data is stored in a flat `uint8_t*` array with x-fastest, y-middle, z-slowest layout [S1, unofficial]. Strides are defined as `ystride = X` and `zstride = X * Y` [S1, unofficial]. The linear index calculation is $idx = x + y \cdot X + z \cdot X \cdot Y$ [S1, unofficial].

**Algorithm Steps:**
1. **Rounding:** Convert the continuous sample point $p$ to integer grid coordinates $(i_x, i_y, i_z)$ using nearest-neighbor rounding via `int(p.x + 0.5)`, `int(p.y + 0.5)`, `int(p.z + 0.5)` [S1, unofficial].
2. **Boundary Check:** Verify if the rounded coordinates are within the grid limits $[0, X)$, $[0, Y)$, and $[0, Z)$ [S1, unofficial].
3. **Return:** If out of bounds, return `nullval`; otherwise return `data[x + y * ystride + z * zstride]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def boundary_safe_voxel_access(p_x, p_y, p_z, X, Y, Z, data, nullval):
    # Step 1: Round to nearest integer using truncation towards zero
    ix = int(p_x + 0.5)
    iy = int(p_y + 0.5)
    iz = int(p_z + 0.5)

    # Step 2: Check bounds
    if ix < 0 or ix >= X or \
       iy < 0 or iy >= Y or \
       iz < 0 or iz >= Z:
        return nullval

    # Step 3: Access data with stride
    ystride = X
    zstride = X * Y
    index = ix + iy * ystride + iz * zstride
    return data[index]
```

**Parameters:**
- `nullval`: Default value returned for out-of-bounds access [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Voxel Material Query with Neighbor Fallback
Retrieves the material byte at a world point, falling back to checking 6 neighboring voxels if the target is air [S2, unofficial]. It differs from the base method by adding a neighbor search loop for material continuity [S2, unofficial]. When to choose: Use when rendering thin surfaces or ensuring solid surfaces are detected across voxel boundaries [S2, unofficial]. Link: [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md).

### Nearest-Neighbor Volume Sampling
Samples a 3D volume at a continuous coordinate by rounding to the nearest integer voxel index [S3, unofficial]. It differs from the base method by supporting explicit boundary modes ("clamp" or "fill") and handling non-finite values [S3, unofficial]. When to choose: Use when explicit boundary handling with clamping or fill values is required [S3, unofficial]. Link: [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md).

## Operating characteristics
- **Time Complexity:** $O(1)$ for the primary access [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space [S1, unofficial].
- **Strengths:** Prevents out-of-bounds memory access violations [S1, unofficial].
- **Limitations:** Provides no interpolation, resulting in blocky artifacts for shading [S1, unofficial].
- **When to use:** Essential for volume rendering pipelines sampling outside grid bounds [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.

## Background
- **Origin:** Documented in the `gvox` library with specific naming conventions (`pixelAt`, `nearestPixel`) and memory layout [S1, unofficial].
- **History:** Not given in the sources.
- **Usage:** Used in volume rendering and grid-based data access [S1, unofficial].

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S2] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S3] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
