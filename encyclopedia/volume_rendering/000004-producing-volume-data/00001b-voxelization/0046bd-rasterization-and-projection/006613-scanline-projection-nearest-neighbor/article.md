# Scanline Projection (Nearest Neighbor)


## Overview
Scanline Projection (Nearest Neighbor) renders a 2D projection slice of a 3D voxel grid by sampling voxel values along scanlines defined by a 3D affine transformation [S1, unofficial]. It processes one depth slice at a time using nearest-neighbor interpolation along the scanline direction [G].

## How it works
**Inputs:**
- `voxel_grid`: A 3D array of voxel data (e.g., IDs or intensities) with dimensions $X \times Y \times Z$.
- `transform`: A $3 \times 4$ affine transformation matrix $T$ mapping screen coordinates to voxel space. The matrix is stored in row-major order as `t.m[3][4]` [S1, unofficial].
- `output`: A 2D buffer of width $W$ (or $n_x$) and height $H$.
- `lut`: A lookup table mapping voxel values to output colors/intensities.

**Data Structures:**
- The voxel grid is stored in a flat array with memory strides `xstride`, `ystride`, and `zstride` [G].
- The first column of $T$ (`t.m[0][0]`, `t.m[1][0]`, `t.m[2][0]`) represents the step size in voxel space for one pixel step in the x-direction of the output image [S1, unofficial].

**Steps:**
1. For each row $y$ in the output image ($0$ to $H-1$):
   - Calculate start point $p_0$ at screen coordinate $(0, y)$ and end point $p_1$ at $(W-1, y)$ using the transform $T$ [S1, unofficial].
   - Apply centering offset: $x_0 = p_0.x + 0.5$, $y_0 = p_0.y + 0.5$, $z_0 = p_0.z + 0.5$ [S1, unofficial].
   - Extract step sizes: $dx = t.m[0][0]$, $dy = t.m[1][0]$, $dz = t.m[2][0]$ [S1, unofficial].
2. Check if start point $(x_0, y_0, z_0)$ and end point $(x_1, y_1, z_1)$ are strictly within voxel grid bounds $[0, X)$, $[0, Y)$, $[0, Z)$ [S1, unofficial].
3. If both endpoints are within bounds, loop $ix$ from $0$ to $W-1$:
   - Compute linear index: `idx = int(x0) + int(y0) * ystride + int(z0) * zstride` [S1, unofficial].
   - Retrieve voxel value, apply LUT, write to output, increment destination pointer [S1, unofficial].
   - Increment coordinates: $x_0 \leftarrow x_0 + dx$, $y_0 \leftarrow y_0 + dy$, $z_0 \leftarrow z_0 + dz$ [S1, unofficial].
4. If either endpoint is out of bounds, loop $ix$ from $0$ to $W-1$:
   - Call boundary-handling function `pixelAt(x0, y0, z0)` to retrieve voxel value [S1, unofficial].
   - Apply LUT, write to output, increment destination pointer [S1, unofficial].
   - Increment coordinates: $x_0 \leftarrow x_0 + dx$, $y_0 \leftarrow y_0 + dy$, $z_0 \leftarrow z_0 + dz$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scanline_projection_nearest_neighbor(voxel_grid, transform, output_width, output_height, lut, xstride, ystride, zstride):
    dx = transform[0][0]
    dy = transform[1][0]
    dz = transform[2][0]
    
    output_ptr = 0
    for y in range(output_height):
        # Calculate start and end points in voxel space for screen coordinates (0, y) and (output_width-1, y)
        # Assuming transform maps screen (sx, sy, sz) to voxel space. 
        # For a 2D projection slice, sz is typically fixed (e.g., 0).
        sx_start, sx_end = 0, output_width - 1
        sz = 0.0 # Fixed depth slice
        
        vx0 = transform[0][0]*sx_start + transform[0][1]*y + transform[0][2]*sz + transform[0][3]
        vy0 = transform[1][0]*sx_start + transform[1][1]*y + transform[1][2]*sz + transform[1][3]
        vz0 = transform[2][0]*sx_start + transform[2][1]*y + transform[2][2]*sz + transform[2][3]
        
        vx1 = transform[0][0]*sx_end + transform[0][1]*y + transform[0][2]*sz + transform[0][3]
        vy1 = transform[1][0]*sx_end + transform[1][1]*y + transform[1][2]*sz + transform[1][3]
        vz1 = transform[2][0]*sx_end + transform[2][1]*y + transform[2][2]*sz + transform[2][3]
        
        # Apply centering offset
        x0, y0, z0 = vx0 + 0.5, vy0 + 0.5, vz0 + 0.5
        x1, y1, z1 = vx1 + 0.5, vy1 + 0.5, vz1 + 0.5
        
        # Check bounds
        in_bounds = (0 <= x0 < voxel_grid.width and 0 <= y0 < voxel_grid.height and 0 <= z0 < voxel_grid.depth) and \
                    (0 <= x1 < voxel_grid.width and 0 <= y1 < voxel_grid.height and 0 <= z1 < voxel_grid.depth)
        
        for ix in range(output_width):
            if in_bounds:
                idx = int(x0) + int(y0) * ystride + int(z0) * zstride
                val = voxel_grid[idx]
            else:
                # Boundary handling (assumed to clamp or return default)
                ix_clamped = max(0, min(int(x0), voxel_grid.width - 1))
                iy_clamped = max(0, min(int(y0), voxel_grid.height - 1))
                iz_clamped = max(0, min(int(z0), voxel_grid.depth - 1))
                idx = ix_clamped + iy_clamped * ystride + iz_clamped * zstride
                val = voxel_grid[idx]
            
            output[output_ptr] = lut[val]
            output_ptr += 1
            x0 += dx
            y0 += dy
            z0 += dz
```

## Subtopics

### Transformed Line Sampling (scanLine)
Samples voxel IDs along a line segment defined by a 3x4 affine transformation matrix, mapping screen coordinates to voxel space with center sampling and boundary handling [S1, unofficial]. It differs from the basic scanline projection by supporting thick scanlines for depth accumulation [S1, unofficial]. It is chosen when depth information needs to be aggregated into a single 2D projection [S1, unofficial].
- **Definition:** Samples voxel IDs along a line segment defined by a 3x4 affine transformation matrix [S1, unofficial].
- **Steps:**
  1. If both endpoints are strictly inside bounds $[0, X)$, $[0, Y)$, $[0, Z)$, use direct flat-array indexing [S1, unofficial].
  2. Otherwise, fall back to `get()` for boundary clamping [S1, unofficial].
  3. `thickScanLine` calls `scanLine` for $dz=0$, then iterates $dz$ from $-thick$ to $thick$ (excluding 0) [S1, unofficial].
  4. For each offset, samples into a buffer `buf` and accumulates: if `buf[x] > 0` and `dest[x] == 0`, set `dest[x] = buf[x]` [S1, unofficial].
- **Parameters:**
  - `dz1`: Depth offset for the scanline in voxel space [S1, unofficial].
  - `thick`: Half-thickness for depth accumulation [S1, unofficial].
- **Pitfalls:** Direct indexing assumes integer truncation for sampling. Out-of-bounds endpoints trigger fallback to `get()` to prevent segfaults [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The specific implementation described here is derived from the `gvox` library [S1, unofficial]. It is used in applications requiring fast, CPU-based volume projection without the overhead of GPU shader compilation and execution [G].

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
