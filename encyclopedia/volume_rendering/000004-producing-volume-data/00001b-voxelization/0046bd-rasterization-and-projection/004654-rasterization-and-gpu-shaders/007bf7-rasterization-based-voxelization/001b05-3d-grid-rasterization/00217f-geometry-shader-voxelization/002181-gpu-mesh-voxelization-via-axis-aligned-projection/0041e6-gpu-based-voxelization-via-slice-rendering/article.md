# GPU-based Voxelization via Slice Rendering

Also called: Hardware Rasterization Voxelization

## Overview
GPU-based Voxelization via Slice Rendering computes the voxelization of a triangle mesh by leveraging hardware rasterization to fill a 3D grid [S1, unofficial]. It solves the surface-to-volume conversion problem by rendering the mesh slice-by-slice along a chosen axis, adjusting near and far clipping planes for each slice to correctly compute boundary voxels [S2, unofficial]. Unlike CPU-based voxelization, all computation runs on the GPU and the result is stored directly in a 3D volume texture or structured buffer for immediate hardware use [S1, S2, unofficial]. It differs from [GPU Mesh Voxelization via Axis-Aligned Projection](2561-gpu-mesh-voxelization-via-axis-aligned-projection.md) by using explicit depth slicing and clipping planes rather than projecting triangles onto dominant axes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh (vertices, normals, indices) and a target resolution (grid dimensions) [S1, unofficial].
*   **Output:** A 3D voxel grid. The grid can be stored as a 3D volume texture [S2, unofficial] or a bit-packed `std::vector<uint32_t>` [S1, unofficial].

**Data Structures:**
1.  **3D Volume Texture:** Stores volumetric data where each texel corresponds to a voxel [S2, unofficial]. The origin is at the top-left corner. The center location of a voxel in camera coordinates is computed by transforming its texture coordinate using the formula $\text{center} = (\text{index} + 0.5) \times \text{voxel\_physical\_size}$ [S2, unofficial].
    *   *Example:* If voxel physical size is $0.5 \times 0.5 \times 0.5$, voxel indices $(1,1,0)$ and $(4,3,2)$ correspond to center positions $(0.75, 0.75, 0.25)$ and $(2.25, 1.75, 1.25)$ [S2, unofficial].
2.  **Bit-Packed Grid (Alternative):** A `std::vector<uint32_t>` where each `uint32_t` contains the state of 32 voxels (1 bit per voxel) [S1, unofficial].
    *   *Layout:* Grid dimensions must be multiples of 32 to align with the bit-packing scheme [S1, unofficial].
    *   *Order:* `(X0,Y0,Z00-31) | (X1,Y0,Z00-31) | ... | (Xmax,Y0,Z00-31)` for the first Z-block, then `(X0,Y1,Z00-31) | ...` for the next Y, up to `(X0,Ymax,Z00-31)` [S1, unofficial]. This pattern repeats for subsequent Z-blocks (Z32-63, etc.) [S1, unofficial].

**Parameters:**
*   `resolution`: The target resolution for the voxel grid [S1, unofficial].
*   `_precision`: Default precision/resolution used in the Scene class, typically set to 32 [S1, unofficial].
*   `voxel_physical_size`: Physical dimensions of each voxel (e.g., $0.5 \times 0.5 \times 0.5$) [S2, unofficial].

**Algorithm Steps:**
1.  **Compute Grid Dimensions:** Determine the optimal 3D grid dimensions based on the mesh bounds and target resolution [S1, unofficial].
2.  **Transform Vertices:** Transform vertex positions into camera coordinates and compute the depth value $Z(v)$ for each vertex [S2, unofficial].
3.  **Iterate Slices:** Fill the 3D grid by iterating through slices along a chosen axis [S1, unofficial].
4.  **Determine Slice Range:** For each triangle, calculate the range of slices in the 3D volume texture that possibly intersect the triangle using the depth of all three vertices [S2, unofficial].
5.  **Duplicate Triangles:** In the geometry shader, duplicate the triangle once for each slice in the possible range [S2, unofficial].
6.  **Set Clipping Planes:** For each duplicated triangle instance destined for a specific slice index, set up the far and near clipping planes according to that slice index to correctly compute boundary voxels [S2, unofficial].
7.  **Rasterize:** Render the clipped triangles using hardware rasterization to fill the corresponding voxels [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_slice_rendering(mesh, resolution, voxel_size=0.5, axis='Z'):
    # 1. Compute grid dimensions (align to 32 for bit-packing)
    grid_dims = [(d + 31) // 32 * 32 for d in resolution]
    grid = [0] * (grid_dims[0] * grid_dims[1] * grid_dims[2] // 32)

    # 2. Transform vertices to camera coordinates
    camera_triangles = []
    for tri in mesh:
        # [G] Apply view matrix to transform world coordinates to camera space
        cam_tri = [apply_view_matrix(v) for v in tri]
        camera_triangles.append(cam_tri)

    axis_idx = {'X': 0, 'Y': 1, 'Z': 2}[axis]

    # 3. Iterate through slices along the chosen axis
    for slice_idx in range(grid_dims[axis_idx]):
        z_near = slice_idx * voxel_size
        z_far = (slice_idx + 1) * voxel_size

        # 4. Determine slice range & 5. Duplicate triangles
        for cam_tri in camera_triangles:
            depths = [v[axis_idx] for v in cam_tri]
            min_depth, max_depth = min(depths), max(depths)

            # Check intersection with slice
            if max_depth >= z_near and min_depth <= z_far:
                # 6. Set clipping planes & clip triangle
                clipped = clip_triangle_to_slice(cam_tri, z_near, z_far, axis_idx)
                if clipped is not None:
                    # 7. Rasterize to 2D plane perpendicular to axis
                    rasterize_triangle_to_grid(clipped, slice_idx, grid, grid_dims, axis_idx, voxel_size)

    return grid

def apply_view_matrix(v):
    # [G] Standard view transformation: applies the inverse view matrix to world coordinates
    return v

def clip_triangle_to_slice(tri, z_near, z_far, axis_idx):
    # [G] Standard Sutherland-Hodgman clipping against two parallel planes along the specified axis
    clipped = tri
    for plane in [z_near, z_far]:
        new_clipped = []
        for i in range(len(clipped)):
            curr = clipped[i]
            prev = clipped[i-1]
            curr_inside = curr[axis_idx] >= z_near and curr[axis_idx] <= z_far
            prev_inside = prev[axis_idx] >= z_near and prev[axis_idx] <= z_far
            if curr_inside:
                if not prev_inside:
                    t = (plane - prev[axis_idx]) / (curr[axis_idx] - prev[axis_idx])
                    new_clipped.append(prev + t * (curr - prev))
                new_clipped.append(curr)
            elif prev_inside:
                t = (plane - prev[axis_idx]) / (curr[axis_idx] - prev[axis_idx])
                new_clipped.append(prev + t * (curr - prev))
        clipped = new_clipped
    return clipped if len(clipped) >= 3 else None

def rasterize_triangle_to_grid(tri, slice_idx, grid, grid_dims, axis_idx, voxel_size):
    # [G] Project to 2D plane, rasterize using standard scanline algorithm, mark voxels
    v2d = []
    for v in tri:
        coords = [v[j] for j in range(3) if j != axis_idx]
        v2d.append((coords[0] / voxel_size, coords[1] / voxel_size))
    min_x, max_x = int(min(p[0] for p in v2d)), int(max(p[0] for p in v2d))
    min_y, max_y = int(min(p[1] for p in v2d)), int(max(p[1] for p in v2d))
    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            if point_in_triangle((x, y), v2d):
                idx = (x + y * grid_dims[0] + slice_idx * grid_dims[0] * grid_dims[1]) // 32
                bit = (x + y * grid_dims[0] + slice_idx * grid_dims[0] * grid_dims[1]) % 32
                grid[idx] |= (1 << bit)

def point_in_triangle(p, tri):
    # [G] Barycentric coordinate test
    x, y = p
    x0, y0 = tri[0]
    x1, y1 = tri[1]
    x2, y2 = tri[2]
    d1 = (x - x1) * (y0 - y1) - (x0 - x1) * (y - y1)
    d2 = (x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)
    d3 = (x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg or has_pos)
```

**Edge Cases and Pitfalls:**
*   Grid dimensions must be multiples of 32 to align with the bit-packing scheme if using `uint32_t` storage [S1, unofficial].
*   Precision issues may arise when computing boundary voxels if clipping planes are not set correctly [S2, unofficial].

## Subtopics

### GPU Voxelization via Stencil Buffer Slicing
Converts high-poly convex/concave meshes into a 1024x1024x256 voxel format by slicing the scene into 256 depth slices and using the stencil buffer to generate silhouettes [S3, unofficial]. It renders slices on the GPU, downloads and processes stencil buffer contents on the CPU, and uploads processed data back to the GPU [S3, unofficial]. GPU memory footprint is ~4MB at any point [S3, unofficial]. Pitfalls include floodfilled voxels near mesh edges requiring the same normal as the voxels forming the edges, and the renderer being based on Bresenham, requiring extra work for 'inner' mesh voxels [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Proportional to the grid size (3D texture or bit-packed array) [S1, S2, unofficial]. Stencil buffer variant uses ~4MB [S3, unofficial].
*   **Strengths:** All computation on GPU; result stored in 3D texture for direct hardware use; handles complex meshes via rasterization [S1, S2, unofficial].
*   **Limitations:** Requires multiple passes (one per slice) and potential for overdraw [S1, S2, unofficial]. Stencil buffer variant requires CPU-GPU data transfer [S3, unofficial].
*   **When to use:** When real-time voxelization is needed and GPU resources are available; when the result needs to be used directly in hardware rendering pipelines [S1, S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Developed as an alternative to CPU-based voxelization, leveraging hardware rasterization for significant performance gains [S1, unofficial]. The technique adapts the graphics pipeline's clipping and rasterization capabilities for volumetric representation [S1, S2, unofficial]. The stencil buffer variant was explored for specific use cases like dynamic voxel generation and animation pipelines [S3, unofficial].

## Sources
[S1] piellardj/voxelizer-gpu, https://github.com/piellardj/voxelizer-gpu, fetched 2026-10-26 (unofficial)
[S2] Real-time GPU-Based Voxelization and Applications, https://minds.wisc.edu/items/e8fdcf0a-3edc-4603-82ef-f91f70900877, fetched 2026-10-29 (unofficial)
[S3] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
