# Boundary-Safe Voxel Access

Also called: nearestPixel, pixelAt

## Overview
Boundary-Safe Voxel Access provides robust retrieval of voxel values from a dense 3D grid by returning a null or default value for out-of-bounds coordinates [S1, unofficial]. It serves as the foundational safety layer for nearest-neighbor sampling, ensuring that coordinate rounding or continuous-to-discrete mapping does not trigger memory access violations [S1, unofficial]. Unlike [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md), which wraps indices using modulo arithmetic, this method treats the volume boundary as a hard limit, returning a sentinel value for any access outside the defined grid dimensions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Continuous or integer coordinates $(x, y, z)$; grid dimensions $(X, Y, Z)$; a flat data array `data`; a null value `nullval` [S1, unofficial].
- Output: The voxel value at the specified location, or `nullval` if the location is out of bounds [S1, unofficial].

**Data Structures:**
The voxel data is stored in a flat 1D array of type `uint8_t*` [S1, unofficial]. The memory layout uses the x-axis as the fastest dimension, y as the middle, and z as the slowest [S1, unofficial].
- Strides: $ystride = X$, $zstride = X \times Y$ [S1, unofficial].
- Index calculation for valid coordinates: $index = x + y \cdot X + z \cdot X \cdot Y$ [S1, unofficial].

**Steps:**
1. **Bounds Check:** Verify if the input coordinates $(x, y, z)$ fall within the grid boundaries $[0, X-1]$, $[0, Y-1]$, and $[0, Z-1]$ [S1, unofficial]. If $x < 0$ or $x \ge X$ or $y < 0$ or $y \ge Y$ or $z < 0$ or $z \ge Z$, return `nullval` [S1, unofficial].
2. **Index Calculation & Retrieval:** If within bounds, compute the linear index using the strides and return `data[index]` [S1, unofficial].
3. **Nearest-Neighbor Sampling:** The `nearestPixel` variant rounds continuous coordinates to the nearest integer using `int(p.x + 0.5)`, `int(p.y + 0.5)`, `int(p.z + 0.5)`, then calls `pixelAt` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pixel_at(data, x, y, z, X, Y, Z, nullval):
    """
    Access voxel data safely.
    data: flat array of voxel values
    x, y, z: integer coordinates
    X, Y, Z: grid dimensions
    nullval: value to return for out-of-bounds access
    """
    # Check bounds
    if x < 0 or x >= X or y < 0 or y >= Y or z < 0 or z >= Z:
        return nullval
    
    # Calculate linear index
    # Layout: x-fastest, y-middle, z-slowest
    ystride = X
    zstride = X * Y
    index = x + y * ystride + z * zstride
    
    return data[index]

def nearest_pixel(data, px, py, pz, X, Y, Z, nullval):
    """
    Sample voxel at nearest integer coordinate.
    px, py, pz: continuous coordinates
    """
    # Round to nearest integer
    ix = int(px + 0.5)
    iy = int(py + 0.5)
    iz = int(pz + 0.5)
    
    # Use boundary-safe access
    return pixel_at(data, ix, iy, iz, X, Y, Z, nullval)
```

**Parameters:**
- `nullval`: The default value returned for out-of-bounds access [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The rounding formula `int(p + 0.5)` truncates toward zero, which may behave unexpectedly for negative coordinates if not handled by downstream logic [G].
- **Degenerate Input:** If $X$, $Y$, or $Z$ is $0$, all accesses are out of bounds and return `nullval` [S1, unofficial].

## Subtopics

### [Voxel Material Query with Neighbor Fallback](20655-voxel-material-query-with-neighbor-fallback.md)
Retrieves the material byte at a world point, falling back to checking 6 neighboring voxels if the target is air. This variant extends basic boundary-safe access by implementing a semantic fallback logic for "empty" or "air" voxels, rather than just geometric out-of-bounds checks. It is chosen when material identification requires context from adjacent voxels to resolve ambiguity at volume boundaries or sparse regions.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S2] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
