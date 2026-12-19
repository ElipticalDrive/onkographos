# Brick Map

Also called: Sparse Voxel Octree alternative, Two-level sparse voxel grid

## Overview
A Brick Map is a two-level sparse spatial data structure for ray tracing that combines a low-resolution full voxel grid with high-resolution sparse 'bricks' to store triangle indices, avoiding the traversal complexity of BVHs and SVOs while skipping free space [S1, unofficial]. It is designed primarily for secondary rays (reflections/refractions) starting from surfaces, supporting dynamic content and allowing ray bouncing with controlled execution time [S1, unofficial]. Unlike SVOs which require deep tree traversal, the Brick Map’s fixed two-level hierarchy allows hard-coded traversal with minimal divergence, making it suitable for real-time ray tracing where ray bending is frequent [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured buffer containing all scene triangles (captured from skins, deformers, instancing, or generated geometry like marching cubes) [S1, unofficial].
*   **Output:** A low-resolution volume texture (the sparse index) and a structured buffer (the brick data) containing linked lists of triangle indices [S1, unofficial].

**Data Structures:**
1.  **Low-Resolution Grid:** A volume texture where each cell contains a `uint` index [S1, unofficial].
    *   Value `0`: The cell is empty [S1, unofficial].
    *   Value `>0`: The index points to a specific brick in the Brick Data buffer [S1, unofficial].
2.  **Brick Data:** A structured buffer (or volume texture) split into uniform cubic bricks [S1, unofficial].
    *   Each brick covers a fixed region of high-resolution space (e.g., $8 \times 8 \times 8$ cells) [S1, unofficial].
    *   Inside a brick, each cell contains a `uint` pointing to the head of a linked list of triangle indices [S1, unofficial].
3.  **Triangle Linked Lists:** Stored in a separate buffer or within the brick data, containing indices into the global triangle structured buffer [S1, unofficial].

**Parameters:**
*   **Low-resolution grid size:** Typically $64 \times 64 \times 64$ cells [S1, unofficial].
*   **Brick dimensions:** Typically $8 \times 8 \times 8$ cells per brick, though the author's implementation used $4 \times 4 \times 4$ bricks [S1, unofficial].
*   **Effective resolution:** Low-res size $\times$ brick size (e.g., $64 \times 4 = 256$, resulting in $256 \times 256 \times 256$ effective resolution) [S1, unofficial].
*   **Brick buffer allocation:** Preallocated based on expected fill rate, typically 10-20% of the low-res grid cells [S1, unofficial].
*   **Coordinate space:** Can be generated in camera space, world space, or a moving grid [S1, unofficial].

**Build Steps:**
1.  **Geometry Capture:** Run a first pass to capture all scene triangles into a single structured buffer [S1, unofficial]. This handles skins, deformers, instancing, and generated geometry [S1, unofficial]. Time: ~0.3 ms/frame [S1, unofficial].
2.  **Low-Res Grid Population:** Render the geometry to the low-resolution voxel grid to mark which cells are filled [S1, unofficial]. This is typically done using a geometry shader and pixel shader combination to balance workload via the rasterizer [S1, unofficial].
3.  **Brick Allocation:** Post-process the low-res grid to allocate bricks for filled cells [S1, unofficial]. Store the brick indices in the low-res volume texture [S1, unofficial]. The brick buffer is preallocated based on the expected fill rate (10-20%) [S1, unofficial].
4.  **High-Res Grid Population (Brick Filling):** Render the geometry as if rendering to a high-resolution grid (dimensions: low-res size $\times$ brick size) [S1, unofficial].
    *   For each rasterized fragment, read the low-res grid to find the corresponding brick [S1, unofficial].
    *   Determine the position within the brick [S1, unofficial].
    *   Atomically append the triangle index to the cell's linked list within the brick data [S1, unofficial].
    *   *Optimization:* To reduce atomic contention, the author eventually used 2 passes over the geometry instead of 1, though 1 pass is possible [S1, unofficial].
    *   *Triangle Rasterization Fix:* Small or perpendicular triangles may not cover pixels [S1, unofficial]. Expand triangles in the geometry shader and perform a distance-from-triangle test in the pixel shader to ensure proper processing [S1, unofficial].

**Ray Traversal Steps:**
1.  **Step along Low-Res Grid:** Use DDA to step along the low-resolution voxel grid [S1, unofficial].
2.  **Check for Brick:** If the current low-res cell is empty, continue stepping [S1, unofficial]. If filled, read the brick index [S1, unofficial].
3.  **Step along High-Res Brick:** Look up the brick data and step along the high-resolution brick cells [S1, unofficial].
    *   *Crucial Detail:* Always read the low-res cell at every iteration to determine if a brick is present (to handle cases where the ray exits the brick volume back into empty space) [S1, unofficial].
4.  **Intersection Test:** When a brick cell contains triangles (linked list is not empty), trace against the linked list of triangles in that cell [S1, unofficial].
5.  **Ray Bending:** To bounce a ray, change the ray direction and DDA coefficients, then continue stepping through the same two-level structure [S1, unofficial]. The shader execution loop can be limited by the number of cells marched rather than the number of bounces to prevent infinite loops from quick local bounces [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_brick_map(ray, low_res_grid, brick_indices, brick_buffer, brick_size, low_res_dim):
    # Initialize 3D DDA for low-res grid [G]
    step = [1 if ray.dir[i] > 0 else -1 for i in range(3)]
    t_max = [0.0] * 3
    for i in range(3):
        boundary = low_res_dim if step[i] > 0 else 0
        t_max[i] = (boundary - ray.origin[i]) / ray.dir[i] if ray.dir[i] != 0 else float('inf')
    t = 0.0

    while t < ray.max_dist:
        # Step 1 & 2: Step along low-res grid, check if empty [S1, unofficial]
        low_res_cell = [int(ray.origin[i] + ray.dir[i] * t) for i in range(3)]
        low_res_cell = [max(0, min(low_res_dim - 1, c)) for c in low_res_cell]
        cell_idx = low_res_cell[0] * low_res_dim**2 + low_res_cell[1] * low_res_dim + low_res_cell[2]

        if low_res_grid[cell_idx] == 0:
            # Empty low-res cell, continue stepping [S1, unofficial]
            t = min(t_max)
            for i in range(3):
                if t_max[i] == t:
                    t_max[i] += step[i] / ray.dir[i] if ray.dir[i] != 0 else float('inf')
            continue

        # Filled low-res cell, read brick index [S1, unofficial]
        brick_idx = low_res_grid[cell_idx]
        brick = brick_buffer[brick_idx - 1]

        # Step 3: Look up brick data and step along high-res brick cells [S1, unofficial]
        while t < ray.max_dist:
            # Always read the low-res cell at every iteration [S1, unofficial]
            current_low_res_cell = [int(ray.origin[i] + ray.dir[i] * t) for i in range(3)]
            current_low_res_cell = [max(0, min(low_res_dim - 1, c)) for c in current_low_res_cell]
            current_cell_idx = current_low_res_cell[0] * low_res_dim**2 + current_low_res_cell[1] * low_res_dim + current_low_res_cell[2]

            if current_cell_idx != cell_idx:
                break # Exited the current brick's low-res cell

            # Calculate local index within the brick [G]
            local_idx = (current_low_res_cell[0] % brick_size) * brick_size**2 + \
                        (current_low_res_cell[1] % brick_size) * brick_size + \
                        (current_low_res_cell[2] % brick_size)

            # Step 4: Intersection test [S1, unofficial]
            tri_head = brick[local_idx]
            if tri_head != 0:
                hit = intersect_triangles(ray, tri_head) # Standard triangle intersection test [G]
                if hit is not None:
                    return hit

            # Advance DDA
            t = min(t_max)
            for i in range(3):
                if t_max[i] == t:
                    t_max[i] += step[i] / ray.dir[i] if ray.dir[i] != 0 else float('inf')

        # Exit brick, continue low-res stepping
        t = min(t_max)
        for i in range(3):
            if t_max[i] == t:
                t_max[i] += step[i] / ray.dir[i] if ray.dir[i] != 0 else float('inf')

    return None
```

**Edge Cases and Pitfalls:**
*   **Memory Limit:** High-resolution grids consume significant VRAM [S1, unofficial]. The author notes running out of VRAM if managing different allocation sizes dynamically [S1, unofficial].
*   **Concurrency:** Updating triangle linked lists during brick map generation requires atomic operations to handle contention, especially within a wavefront [S1, unofficial].
*   **List Head Contention:** Writing triangles into the grid from multiple threads causes contention on the grid-sized spatial buffer, particularly inside one wavefront if using mutexes [S1, unofficial].
*   **Small/Perpendicular Triangles:** Triangles that are too small (far away in perspective) or perpendicular to the XY plane may not cover any pixels, causing them to be skipped by the fragment shader unless expanded in the geometry shader [S1, unofficial].
*   **GPU Debugging:** GPU code is opaque; standard tools like PIX are used sparingly [S1, unofficial]. Debugging relies on GPU time stamp queries, 'printf' via RWStructuredBuffers copied to staging buffers, and iterative shader reloading [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Build time is 2-10 ms per frame for scenes in '5 Faces', depending on triangle count and contention [S1, unofficial]. Geometry capture takes ~0.3 ms/frame [S1, unofficial].
*   **Memory Complexity:** High-resolution grids consume significant VRAM [S1, unofficial]. The author notes running out of VRAM if managing different allocation sizes dynamically [S1, unofficial].
*   **Strengths:**
    *   Simple and fast to build, much like a regular voxel grid [S1, unofficial].
    *   Much more memory-efficient than a regular voxel grid for high resolution grids [S1, unofficial].
    *   Skips (some) free space [S1, unofficial].
    *   Efficient, simple shader with no complex tree traversal necessary, and relatively little divergence [S1, unofficial].
    *   You can find the exact leaf cell any point in space is in in 2 steps – useful for secondary rays [S1, unofficial].
    *   You can easily bend or bounce the ray in flight just like you could with a regular voxel grid [S1, unofficial]. Very important for multi-bounce reflections and refractions [S1, unofficial].
    *   No groupshared memory requirement and low register usage, allowing many wavefronts to be in flight [S1, unofficial].
*   **Limitations:**
    *   Hard limited on scene complexity; too many triangles per cell degrades performance [S1, unofficial].
    *   Concurrency: Updating triangle linked lists during brick map generation requires atomic operations to handle contention, especially within a wavefront [S1, unofficial].
    *   Small/perpendicular triangles may not cover any pixels, causing them to be skipped by the fragment shader unless expanded [S1, unofficial].
    *   Not expected to replace structures used in Octane or Optix, as it is tailored to specific use cases (secondary rays, dynamic, solid, low divergence) [S1, unofficial].
*   **When to use:** Real-time ray tracing for secondary rays (reflections/refractions) starting from surfaces, where dynamic content is required and ray bending is frequent [S1, unofficial].
*   **When not to use:** Primary camera rays, scenes with millions of triangles, or when using static scenes where BVHs or SVOs might be more optimal [S1, unofficial].

## Background
The Brick Map was introduced by the author of the "direct to video" blog in 2013 as part of a real-time ray tracing series [S1, unofficial]. It was used in the '5 Faces' demo and production settings by the author [S1, unofficial]. The structure is also used by Pixar's RenderMan for Global Illumination (GI) and by Marcos Fajardo in the Arnold renderer (using uniform grids as a 2-level hierarchy of ugrids) [S1, unofficial]. The author notes that while the structure is simple, it provides a fast, efficient way of managing triangles for real-time ray tracing with specific limitations (secondary rays only, dynamic content, solid geometry) [S1, unofficial].

## Sources
[S1] real time ray tracing part 2. | direct to video, https://directtovideo.wordpress.com/2013/05/08/real-time-ray-tracing-part-2/, fetched 2026-10-24 (unofficial)
