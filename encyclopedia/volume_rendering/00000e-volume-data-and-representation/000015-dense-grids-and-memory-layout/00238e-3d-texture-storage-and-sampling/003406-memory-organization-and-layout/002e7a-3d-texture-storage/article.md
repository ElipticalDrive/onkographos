# 3D Texture Storage

Also called: 3D Texture Voxel Storage, 3D texture voxel lookup, Texture-based Voxel Storage

## Overview
3D Texture Storage maps a 3D voxel grid into a hardware-accelerated 3D texture resource, leveraging native 3D coordinate indexing and texture caching for efficient sampling during ray traversal [S1, S2, unofficial]. It differs from linear byte buffers by improving cache locality for spatially adjacent accesses, reducing GPU walltime by 14.2% and increasing FPS by 10.3% on an M2 MacBook Air [S1, unofficial].

## How it works
**Inputs:** A 3D voxel grid of width $W$, height $H$, and depth $D$; a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
**Outputs:** Voxel occupancy or density value at the ray position [G].

**Data Structures:**
*   `Texture3D<uint> voxels`: A 3D texture resource bound to a shader register (e.g., `register(t0, space2)`) [S1, unofficial]. The layout uses row-major linear indexing where the linear index $v$ for integer coordinates $(x, y, z)$ is $v = x + y \cdot W + z \cdot W^2$ [S1, unofficial]. This ensures spatially adjacent voxels are adjacent in memory [G].

**Steps:**
1.  **Calculate Ray Position:** Determine the 3D coordinate $\mathbf{p}$ in the voxel grid corresponding to the current ray step [S2, unofficial].
2.  **Apply Offset:** Add a small offset to the ray position $\mathbf{p}$ along the ray direction $\mathbf{d}$ to push the sampling point slightly forward into the voxel [S2, unofficial]. This resolves interpolation ambiguity caused by hardware rounding [S2, unofficial].
3.  **Sample Texture:** Sample the 3D texture at the adjusted position $\mathbf{p}'$ using the hardware's 3D coordinate indexing [S2, unofficial]. For discrete occupancy, use `Load` with integer coordinates to avoid interpolation noise [S1, unofficial]. For continuous data, use `Sample` with normalized coordinates [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# voxels is a flat list simulating the underlying memory of Texture3D<uint>
def sample_voxel(ray_origin, ray_direction, grid_extent, step_size, offset=0.001):
    # 1. Calculate ray position in world space
    p = [ray_origin[i] + ray_direction[i] * step_size for i in range(3)]
    # Convert to integer grid coordinates
    gx = int(p[0] * grid_extent)
    gy = int(p[1] * grid_extent)
    gz = int(p[2] * grid_extent)
    # 2. Apply small offset to resolve rounding ambiguity
    gx += offset
    gy += offset
    gz += offset
    # Clamp to grid bounds
    gx = max(0, min(gx, grid_extent - 1))
    gy = max(0, min(gy, grid_extent - 1))
    gz = max(0, min(gz, grid_extent - 1))
    # 3. Compute linear index and sample
    linear_idx = gx + gy * grid_extent + gz * grid_extent**2
    return voxels[linear_idx]
```

**Parameters:**
*   `offset`: Small value (e.g., 0.001) to prevent sampling on voxel boundaries [S2, unofficial].
*   `step_size`: Distance advanced along the ray per traversal step [G].

**Edge Cases:**
*   **Interpolation Noise:** GPU texture sampling interpolates coordinates, causing random rounding that produces noise for binary occupancy [S2, unofficial]. Use `Load` with integer coordinates or apply an offset [S1, S2, unofficial].
*   **Boundary Conditions:** Ensure ray positions are clamped to the grid bounds before sampling to avoid out-of-bounds errors [G].

## Subtopics

### 3D Array Storage
Stores voxel data in a 3D matrix (array) where each element corresponds to a voxel [S3, unofficial]. It is memory intensive, requiring 8x storage for doubled resolution, making it inefficient for large datasets compared to octrees [S3, unofficial]. Suitable for small examples or dense data where octree overhead is prohibitive [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for a dense grid [S3, unofficial].
*   **Performance:** Reduces GPU walltime by 14.2% and increases FPS by 10.3% on a MacBook Air M2 compared to `ByteAddressBuffer` due to better cache utilization [S1, unofficial].
*   **Strengths:** Hardware-accelerated 3D coordinate indexing; better cache locality for spatially adjacent data [S1, S2, unofficial].
*   **Limitations:** Memory intensive for large datasets; interpolation noise for binary data if not handled correctly [S2, S3, unofficial].
*   **When to Use:** Small to medium dense grids; when hardware texture caching is beneficial; when avoiding manual cache management [S1, S2, unofficial].
*   **When Not to Use:** Large sparse datasets (use Sparse Voxel Octrees); when exact binary occupancy is required without offset handling [S2, S3, unofficial].

## Background
3D texture storage for voxel data emerged as a method to leverage GPU hardware acceleration for 3D coordinate indexing, replacing manual linear indexing in buffers [S2, unofficial]. It was adopted in voxel raytracing implementations to improve cache locality and simplify sampling code [S1, unofficial]. The approach contrasts with 3D arrays, which are noted for their poor scalability [S3, unofficial].

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
[S2] VOXEL Rendering And Traversal Algorithms | Devlog #7, https://www.youtube.com/watch?v=NzVOPyWvBcw, fetched 2026-10-25 (unofficial)
[S3] How do you store voxel data?, https://stackoverflow.com/questions/27810937/how-do-you-store-voxel-data, fetched 2026-10-28 (unofficial)
