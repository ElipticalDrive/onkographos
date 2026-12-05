# Scanline Projection (Nearest Neighbor)


## Overview
Scanline Projection (Nearest Neighbor) renders a 2D projection slice of a 3D voxel grid by sampling voxel values along scanlines defined by a 3D transform, using nearest-neighbor interpolation [S1, unofficial]. It differs from [Parametric Surface Voxelization](6032-parametric-surface-voxelization.md) by operating directly on discrete voxel indices rather than continuous surface representations, and from [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md) by processing one scanline at a time without intermediate plane aggregation [S1, unofficial].

## How it works
**Inputs:**
- `voxel_data`: A 3D array of voxel values with dimensions $X \times Y \times Z$ [S1, unofficial].
- `transform`: A $3 \times 4$ affine transformation matrix $T$ mapping screen coordinates to voxel space, stored in row-major order as `t.m[row][col]` [S1, unofficial].
- `lut`: A lookup table mapping voxel values to output colors/intensities [S1, unofficial].
- `dest`: A 2D output buffer for the projection slice [S1, unofficial].
- `nx`, `ny`: The width and height of the output projection slice [S1, unofficial].

**Outputs:**
- `dest`: The rendered 2D projection slice [S1, unofficial].

**Data Structures:**
- The voxel grid is accessed using flat array indexing [S1, unofficial]. For a voxel at $(x, y, z)$, the index is `int(x) + int(y)*ystride + int(z)*zstride`, where `ystride = X` and `zstride = X*Y` [S1, unofficial].
- The transform matrix $T$ provides the step sizes for the scanline [S1, unofficial]. The step vector $(dx, dy, dz)$ is extracted from the first column of the matrix: $dx = T_{0,0}$, $dy = T_{1,0}$, $dz = T_{2,0}$ [S1, unofficial].

**Algorithm Steps:**
1. **Initialize Scanline:** For each row $y$ in the output image (from $0$ to $ny-1$):
   a. Calculate the start point $p_0$ in voxel space corresponding to screen coordinate $(0, y, z)$ using the transform $T$ [S1, unofficial]. Add 0.5 to coordinates for centering: $x_0 = p_0.x + 0.5$, $y_0 = p_0.y + 0.5$, $z_0 = p_0.z + 0.5$ [S1, unofficial].
   b. Extract step sizes: $dx = T_{0,0}$, $dy = T_{1,0}$, $dz = T_{2,0}$ [S1, unofficial].
2. **Iterate Columns:** For each column $ix$ from $0$ to $nx-1$:
   a. **Boundary Check:** Determine if the current voxel coordinates $(x_0, y_0, z_0)$ are within the valid bounds $[0, X)$, $[0, Y)$, $[0, Z)$ [S1, unofficial].
   b. **Sample Voxel:**
      - If within bounds: Compute the flat index `idx = int(x0) + int(y0)*ystride + int(z0)*zstride` [S1, unofficial]. Retrieve `val = voxel_data[idx]` [S1, unofficial].
      - If out of bounds: Call `pixelAt(x0, y0, z0)` to handle boundary conditions and return a default value [S1, unofficial].
   c. **Apply Lookup:** Map the voxel value to the output color/intensity: `color = lut[val]` [S1, unofficial].
   d. **Write Output:** Store `color` in `dest` at the current pixel position [S1, unofficial].
   e. **Increment Coordinates:** Update $x_0 \leftarrow x_0 + dx$, $y_0 \leftarrow y_0 + dy$, $z_0 \leftarrow z_0 + dz$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scanline_projection_nearest_neighbor(voxel_data, transform, lut, dest, nx, ny, X, Y, Z):
    """
    Renders a 2D projection slice using nearest-neighbor interpolation.
    """
    ystride = X
    zstride = X * Y
    dx = transform[0][0]
    dy = transform[1][0]
    dz = transform[2][0]
    
    for y in range(ny):
        # Calculate start point p0 at screen (0, y, z) using transform T
        # T is 3x4; applying to [0, y, z, 1]^T yields p0
        # z is fixed per scanline or absorbed into the transform's translation
        x0 = transform[0][3] + y * transform[0][1] + 0.5
        y0 = transform[1][3] + y * transform[1][1] + 0.5
        z0 = transform[2][3] + y * transform[2][1] + 0.5
        
        for x in range(nx):
            ix = int(x0)
            iy = int(y0)
            iz = int(z0)
            
            if 0 <= ix < X and 0 <= iy < Y and 0 <= iz < Z:
                idx = ix + iy * ystride + iz * zstride
                val = voxel_data[idx]
            else:
                # pixelAt handles boundary clamping/fallback [S1, unofficial]
                val = 0 
            
            color = lut[val]
            dest[y][x] = color
            
            x0 += dx
            y0 += dy
            z0 += dz
```

**Parameters:**
- `dx, dy, dz`: Step sizes derived from the transform matrix [S1, unofficial].
- `lut`: Lookup table size depends on the number of unique voxel values [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Out-of-Bounds Access:** If the scanline extends outside the voxel grid, direct indexing will cause segfaults [S1, unofficial]. A boundary check or clamping function (`pixelAt`) is required [S1, unofficial].
- **Precision:** Floating-point accumulation of $x_0, y_0, z_0$ can lead to drift [G]. Re-computing coordinates from integer indices or using Kahan summation may be necessary for high precision [G].
- **Degenerate Input:** If the transform results in $dx=dy=dz=0$, the scanline will not progress, causing an infinite loop or repeated sampling [G].

## Subtopics

### Scanline Trilinear Interpolation
Renders a 2D projection slice using trilinear interpolation of voxel values along scanlines [S1, unofficial]. It differs by calling `trilinear(x0, y0, z0)` instead of direct indexing, which samples the 8 surrounding voxels and weights them based on the fractional part of the coordinates [S1, unofficial]. Choose this when visual quality is prioritized over speed [S1, unofficial]. The algorithm steps are identical to nearest-neighbor, except for the sampling step: `val = trilinear(x0, y0, z0)` [S1, unofficial].

### Transformed Line Sampling (scanLine)
Samples voxel IDs along a line segment defined by a 3x4 affine transformation matrix, mapping screen coordinates to voxel space with center sampling and boundary handling [S1, unofficial]. It differs by supporting thick scanlines (depth accumulation) and using a buffer to accumulate values from multiple depth offsets [S1, unofficial]. It is chosen when depth information needs to be aggregated into a single 2D projection [S1, unofficial]. The algorithm involves calling `scanLine` for $dz=0$ and then iterating $dz$ from $-thick$ to $thick$ (excluding 0), accumulating results into a buffer `buf` and then into `dest` if `buf[x]>0 && dest[x]==0` [S1, unofficial]. Parameters include `dz1` (depth offset) and `thick` (half-thickness) [S1, unofficial]. A pitfall is that direct indexing assumes integer truncation, and out-of-bounds endpoints trigger a fallback to `get()` to prevent segfaults [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** $O(X \cdot Y \cdot Z)$ for the voxel grid, plus $O(N)$ for the output buffer [S1, unofficial].
- **Performance:** Fast for nearest-neighbor due to simple integer indexing [S1, unofficial].
- **Strengths:** Simple implementation, low memory overhead for the projection process [S1, unofficial].
- **Limitations:** Aliasing artifacts with nearest-neighbor, boundary handling complexity [S1, unofficial].
- **When to Use:** When speed is critical and visual quality is acceptable with nearest-neighbor [S1, unofficial].
- **When Not to Use:** When high-quality anti-aliasing is required, or when the voxel grid is very large and memory is constrained [G].

## Background
Originated in early volume rendering techniques for visualizing 3D scalar fields, scanline projection is a fundamental rasterization-based approach [S1, unofficial]. It is used in medical imaging and scientific visualization for fast preview and interactive exploration [S1, unofficial].

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
