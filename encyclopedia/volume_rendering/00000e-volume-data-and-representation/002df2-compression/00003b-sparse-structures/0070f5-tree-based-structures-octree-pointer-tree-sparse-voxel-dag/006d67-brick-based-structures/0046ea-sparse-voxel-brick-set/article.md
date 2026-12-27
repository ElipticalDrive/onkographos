# Sparse Voxel Brick Set

Also called: Brick-based SDF, Dreams-style SDF, Sparse Brick Set

## Overview
The Sparse Voxel Brick Set is a sparse volume representation that groups Signed Distance Field (SDF) data into fixed-size cubic blocks called "bricks," each associated with a raytracing Axis-Aligned Bounding Box (AABB) [S1, unofficial]. It balances memory efficiency and real-time constructibility, primarily used in user-generated content sculpting where rapid GPU-side updates are required [S1, unofficial]. It sets itself apart from Sparse Voxel Octrees (SVOs) by using uniform brick sizes to improve cache coherency and reduce memory overhead, while avoiding the boundary interpolation artifacts of raw sparse voxel grids through explicit neighborhood padding [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of analytical SDF primitives (edits) and a spatial domain to be discretized [S1, unofficial].
*   **Output:** A sparse set of active bricks, where each brick contains a 3D texture of SDF values and a bounding volume [S1, unofficial].

**Data Structures:**
1.  **Brick:** A cubic volume of discrete distance field data [S1, unofficial].
    *   **Total Size:** $8 \times 8 \times 8 = 512$ voxels [S1, unofficial].
    *   **Inner Core:** $6 \times 6 \times 6 = 216$ voxels. These are the samples used for sphere tracing [S1, unofficial].
    *   **Padding:** A one-voxel thick shell surrounds the core. This shell duplicates the adjacent voxels from neighboring bricks to support hardware linear filtering without crossing brick boundaries [S1, unofficial].
    *   **AABB:** Each brick is associated with a single raytracing AABB that encloses the $8^3$ volume [S1, unofficial].
2.  **Sparse Index:** A low-resolution grid or sparse structure maps spatial regions to active bricks, allowing empty space to be skipped [G].

**Parameters:**
*   **Brick Dimensions:** $8 \times 8 \times 8$ voxels [S1, unofficial].
*   **Inner Usable Samples:** $6 \times 6 \times 6$ voxels [S1, unofficial].
*   **Padding:** 1 voxel on all sides [S1, unofficial].
*   **Thread Group Size:** $8^3 = 512$ threads (matching the brick size for parallel construction) [S1, unofficial].

**Steps:**
1.  **Initialization:** Allocate two full sets of resources (double buffering) to allow simultaneous construction and rendering without stalls [S1, unofficial].
2.  **Construction:** For each active region, dispatch a thread group of 512 threads. Each thread computes the SDF value for one voxel in the $8^3$ brick based on the analytical primitive edits [S1, unofficial].
3.  **Padding:** Duplicate the outermost layer of computed voxels to form the 1-voxel neighborhood padding. This ensures that linear texture sampling within the brick does not access invalid memory or incorrect values from adjacent bricks [S1, unofficial].
4.  **Indexing:** Insert the brick into the sparse index structure with its corresponding AABB [G].
5.  **Rendering:** During ray traversal, use the AABB to cull inactive bricks. For active bricks, sample the $8^3$ texture using hardware linear filtering. The filter operates on the padded volume, effectively interpolating across the inner $6^3$ core safely [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_brick(primitives, brick_origin, brick_size=8):
    # Allocate 8x8x8 array for the brick
    brick = [[[0.0 for _ in range(brick_size)] for _ in range(brick_size)] for _ in range(brick_size)]
    
    # Each thread computes one voxel (i, j, k)
    for i in range(brick_size):
        for j in range(brick_size):
            for k in range(brick_size):
                # Compute world position
                world_pos = (brick_origin[0] + i, brick_origin[1] + j, brick_origin[2] + k)
                
                # Evaluate analytical SDF primitives (union/subtraction)
                val = primitives[0](world_pos)
                for p in primitives[1:]:
                    val = min(val, p(world_pos))
                brick[i][j][k] = val

    # Duplicate the 1-voxel shell for linear filtering safety
    padded = [[[0.0 for _ in range(brick_size)] for _ in range(brick_size)] for _ in range(brick_size)]
    for i in range(brick_size):
        for j in range(brick_size):
            for k in range(brick_size):
                # Map boundary indices to the inner 6x6x6 core [1..6]
                ci = max(1, min(6, i))
                cj = max(1, min(6, j))
                ck = max(1, min(6, k))
                padded[i][j][k] = brick[ci][cj][ck]
    return padded

def trace_ray(ray_origin, ray_dir, bricks):
    t = 0.0
    for _ in range(100):
        # Find active brick containing the current ray position
        brick = None
        for b in bricks:
            if b.aabb.contains(ray_origin + ray_dir * t):
                brick = b
                break
        if brick is None:
            return float('inf')  # Ray escaped all bricks
        
        # Sample the 8x8x8 texture at local coordinates
        local = (ray_origin + ray_dir * t) - brick.origin
        # Clamp to [0, 7] to stay within the padded volume
        x = max(0.0, min(7.0, local[0]))
        y = max(0.0, min(7.0, local[1]))
        z = max(0.0, min(7.0, local[2]))
        
        # Hardware linear filtering interpolates the 8^3 texture
        sdf = trilinear_sample(brick.texture, x, y, z)
        
        if sdf < 0.0:
            return t  # Hit surface
        t += sdf  # Step forward by distance
    return float('inf')  # Max steps reached

def trilinear_sample(tex, x, y, z):
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    def v(i, j, k): return tex[max(0, min(7, i))][max(0, min(7, j))][max(0, min(7, k))]
    c000, c100, c010, c110 = v(ix, iy, iz), v(ix+1, iy, iz), v(ix, iy+1, iz), v(ix+1, iy+1, iz)
    c001, c101, c011, c111 = v(ix, iy, iz+1), v(ix+1, iy, iz+1), v(ix, iy+1, iz+1), v(ix+1, iy+1, iz+1)
    c00 = c000*(1-fx) + c100*fx
    c10 = c010*(1-fx) + c110*fx
    c01 = c001*(1-fx) + c101*fx
    c11 = c011*(1-fx) + c111*fx
    return c00*(1-fy) + c10*fy
```

**Edge Cases and Pitfalls:**
*   **Linear Filtering Artifacts:** Sampling across brick boundaries causes incorrect interpolation if the padding is not present. The 1-voxel neighborhood must be duplicated for each brick to ensure the texture sampler only accesses valid data within the padded volume [S1, unofficial].
*   **Memory Overhead:** 58% of each brick is dedicated to adjacency/padding data. This is a significant memory cost but is necessary for hardware filtering [S1, unofficial].
*   **Double Buffering:** To support asynchronous construction and rendering, two full sets of resources are required, doubling the memory usage per object [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N)$ where $N$ is the number of voxels in active bricks, parallelized efficiently on GPU thread groups of 512 [S1, unofficial].
*   **Memory Complexity:** Higher than raw sparse voxel sets due to 58% padding overhead, but lower than dense grids. It uses less memory than SVOs in memory-constrained scenarios [S1, unofficial].
*   **Performance:** Performs well in complex scenes due to improved cache coherency from compact data storage [S1, unofficial]. SVOs outperform brick sets when leveraging DXR hardware acceleration [S1, unofficial].
*   **Strengths:** Real-time constructibility, cache coherency, simple hardware filtering [S1, unofficial].
*   **Limitations:** High memory overhead for padding, less flexible than octrees for highly anisotropic or sparse data [G].
*   **When to use:** Complex scenes with user-generated content requiring real-time modification and sculpting (e.g., Dreams) [S1, unofficial].
*   **When not to use:** Open/simple scenes (use Grid Sphere Tracing) or when hardware ray tracing acceleration is available and memory is not constrained (SVO may be better) [S1, unofficial].

## Background
The Sparse Voxel Brick Set was popularized by the game *Dreams* (Evans, 2015) for its user-generated content sculpting tools [S1, unofficial]. It is based on the concept of grouping SDF data into cubic bricks, a technique also explored in Gigavoxels (Crassin, 2009) for out-of-core rendering [S1, unofficial]. The method was further analyzed in a dissertation that compared it to Grid Sphere Tracing and Sparse Voxel Octrees, noting its suitability for memory-constrained, real-time GPU construction [S1, unofficial].

## Sources
[S1] Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
