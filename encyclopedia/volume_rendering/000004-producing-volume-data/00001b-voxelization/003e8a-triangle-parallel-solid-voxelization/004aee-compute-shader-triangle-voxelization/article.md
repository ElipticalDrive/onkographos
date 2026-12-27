# Compute Shader Triangle Voxelization

Also called: Large Triangle DDA Voxelization

## Overview
A compute shader technique for voxelizing large triangles by iterating over a 2D bounding box in the plane of the triangle and testing for collisions, designed to handle triangles that span many voxels more efficiently than per-voxel rasterization [S1, unofficial]. It builds on [Triangle-Parallel Solid Voxelization](9770-triangle-parallel-solid-voxelization.md) by dedicating one workgroup per triangle to process its footprint directly [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Triangle vertex positions, triangle indices, texture atlas (diffuse color), scene AABB (`ubo.aabb_min`, `ubo.aabb_max`), and voxel texture dimensions (`imageSize(voxelTexture).x`) [S1, unofficial].
*   **Output:** A 3D `voxelTexture` (storage image) where each occupied voxel stores a color (diffuse + alpha 1.0) [S1, unofficial].

**Data Structures:**
*   `large_triangles`: A buffer containing indices of triangles to process, accessed via `large_triangles[gl_WorkGroupID.x].triangle_index` [S1, unofficial].
*   `vertices`: Global array of vertex positions.
*   `indices`: Global array of triangle indices.
*   `triangle_map`: Array mapping triangle index to texture index [S1, unofficial].
*   `ubo`: Uniform buffer object containing `aabb_min`, `aabb_max`, and other scene parameters.
*   `shared uint triangle_index`: Shared memory within a workgroup to broadcast the triangle index from thread 0 to all other threads [S1, unofficial].

**Parameters:**
*   `NUM_THREADS`: Number of threads per workgroup, set to 64 [S1, unofficial].

**Steps:**
1.  **Triangle Index Broadcast:** Thread 0 (local ID 0) loads the triangle index from `large_triangles[gl_WorkGroupID.x].triangle_index` into the shared variable `triangle_index` [S1, unofficial]. All threads in the workgroup synchronize using a barrier to ensure the index is available to all [G].
2.  **Vertex Retrieval and Transformation:** All threads retrieve the three vertex positions from the global `vertices` array using the shared `triangle_index` [S1, unofficial]. They also retrieve the associated texture index from `triangle_map[triangle_index]` [S1, unofficial].
3.  **Coordinate Space Conversion:** Vertices are transformed from object space to world space using the model matrix `pc.model` [S1, unofficial]. They are then converted to voxel space using `_min` and `voxel_width` derived from `ubo.aabb_min`, `ubo.aabb_max`, and `imageSize(voxelTexture).x` [S1, unofficial].
4.  **Bounding Box Calculation:** The 3D bounding box of the triangle in world space is calculated (min_x, max_x, min_y, max_y, min_z, max_z) [S1, unofficial]. The dimensions `x_dim`, `y_dim`, and `z_dim` are derived from these bounds [S1, unofficial].
5.  **Plane Equation:** The plane equation of the triangle is computed in voxel space [S1, unofficial]. The normal vector is calculated via the cross product of two edge vectors [S1, unofficial]. The coefficients `plane_x_coefficient`, `plane_y_coefficient`, and `plane_constant` are derived from the normal and the distance $D$ from the origin [S1, unofficial].
6.  **2D Bounding Box:** The 2D bounding box in voxel coordinates for the $x$ and $y$ axes is determined (`min_x_voxel`, `max_x_voxel`, `min_y_voxel`, `max_y_voxel`) [S1, unofficial]. The total number of voxels to process is calculated [S1, unofficial].
7.  **Voxel Iteration:** Each thread in the workgroup processes a subset of the voxels within the 2D bounding box [G]. For each $(i, j)$ position in the 2D bounding box:
    *   Calculate the $z$ coordinate on the triangle plane using the plane equation coefficients [S1, unofficial].
    *   Construct the voxel coordinate `voxel_coord` using $i$, $j$, and the calculated $z\_value$ [S1, unofficial].
    *   Perform a collision test `voxel_triangle_collision_test` to verify if the voxel center (or relevant point) lies within the triangle [S1, unofficial].
8.  **Texture Sampling:** If the collision test passes, barycentric coordinates are calculated in voxel space [S1, unofficial]. Texture coordinates are interpolated using these barycentric weights [S1, unofficial]. The diffuse color is sampled from the texture atlas using the texture index retrieved in step 2 [S1, unofficial].
9.  **Voxel Storage:** The resulting voxel color (diffuse color with alpha 1.0) is stored into the `voxelTexture` at `voxel_coord` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Shared memory declaration (conceptual)
# shared uint triangle_index

# Thread 0 loads the triangle index
if gl_LocalInvocationID.x == 0:
    triangle_index = large_triangles[gl_WorkGroupID.x].triangle_index

# Synchronize all threads in the workgroup
barrier()

# Retrieve triangle data
tri_idx = triangle_index
v0 = vertices[indices[tri_idx * 3]]
v1 = vertices[indices[tri_idx * 3 + 1]]
v2 = vertices[indices[tri_idx * 3 + 2]]
tex_idx = triangle_map[tri_idx]

# Transform to world space
v0_world = pc.model * v0
v1_world = pc.model * v1
v2_world = pc.model * v2

# Convert to voxel space
aabb_min = ubo.aabb_min
aabb_max = ubo.aabb_max
voxel_size = imageSize(voxelTexture).x
voxel_width = (aabb_max - aabb_min) / voxel_size

def world_to_voxel(world_pos):
    return (world_pos - aabb_min) / voxel_width

v0_voxel = world_to_voxel(v0_world)
v1_voxel = world_to_voxel(v1_world)
v2_voxel = world_to_voxel(v2_world)

# Calculate plane equation in voxel space
edge1 = v1_voxel - v0_voxel
edge2 = v2_voxel - v0_voxel
normal = cross(edge1, edge2)

# Normalize normal
normal_len = length(normal)
if normal_len > 0.0:
    normal = normal / normal_len

# Plane equation: normal.x * x + normal.y * y + normal.z * z = D
D = dot(normal, v0_voxel)

# Map normal components to the coefficients named in the source
plane_x_coefficient = normal.x
plane_y_coefficient = normal.y
plane_constant = D

# Determine 2D bounding box in voxel coordinates for x and y axes
min_x_voxel = floor(min(v0_voxel.x, v1_voxel.x, v2_voxel.x))
max_x_voxel = ceil(max(v0_voxel.x, v1_voxel.x, v2_voxel.x))
min_y_voxel = floor(min(v0_voxel.y, v1_voxel.y, v2_voxel.y))
max_y_voxel = ceil(max(v0_voxel.y, v1_voxel.y, v2_voxel.y))

# Calculate total voxel count
x_span = max_x_voxel - min_x_voxel + 1
y_span = max_y_voxel - min_y_voxel + 1
total_voxels = x_span * y_span

# Each thread processes a subset of the voxels
stride = total_voxels // NUM_THREADS
start_idx = gl_LocalInvocationID.x * stride
end_idx = min(start_idx + stride, total_voxels)

for k in range(start_idx, end_idx):
    j = k // x_span
    i = k % x_span

    x = min_x_voxel + i
    y = min_y_voxel + j

    # Calculate z on the plane using the plane equation coefficients
    if abs(normal.z) > 1e-6:
        z = (plane_constant - plane_x_coefficient * x - plane_y_coefficient * y) / normal.z
    else:
        continue # Skip if plane is parallel to XY

    voxel_coord = vec3(x, y, z)

    # Perform collision test
    # Sources do not provide the collision test implementation [G].
    if voxel_triangle_collision_test(v0_voxel, v1_voxel, v2_voxel, voxel_coord):
        # Compute barycentric coordinates in voxel space and interpolate texture coordinates
        # to sample the diffuse color from the texture atlas [S1, unofficial].
        # uv = u * u0 + v * u1 + w * u2
        # color = texture(voxelTexture, uv)
        # Store voxel color
        voxelTexture[voxel_coord] = vec4(color.rgb, 1.0)
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision issues in plane equation calculation can lead to missed voxels or false positives. Using double precision or careful normalization is recommended [G].
*   **Boundary Conditions:** Triangles exactly on voxel boundaries may be missed or double-counted. Consistent rounding rules (e.g., floor for min, ceil for max) are critical [G].
*   **Degenerate Triangles:** Triangles with zero area (collinear vertices) should be skipped to avoid division by zero in plane equation calculation [G].
*   **Thread Workload Imbalance:** If the triangle's footprint is not evenly divisible by `NUM_THREADS`, some threads may process more voxels than others. The loop bounds handle this by capping `end_idx` at `total_voxels` [G].

## Subtopics

### [Hybrid Triangle Voxelization](19407-hybrid-triangle-voxelization.md)
Hybrid Triangle Voxelization is a compute-shader-based technique for voxelizing triangles that dynamically selects between direct voxel filling and a two-stage binning process based on triangle size. It solves the problem of workload imbalance in parallel voxelization by avoiding the overhead of binning for small triangles while preventing excessive memory usage and atomic contention for large triangles. It builds on [Compute Shader Triangle Voxelization](12867-compute-shader-triangle-voxelization.md) by introducing a spatial binning stage for triangles that span more than two voxels.

### Correct Texture Coordinates Voxelization
Correct Texture Coordinates Voxelization is a compute shader variant for voxelizing triangles with correct texture coordinate interpolation, processing one triangle per thread group (or per invocation depending on launch configuration), focusing on accurate UV mapping [S1, unofficial]. It calculates global index `index` from `gl_GlobalInvocationID.x` and returns if it exceeds `pc.triangle_count` [S1, unofficial]. It retrieves vertices and texture index similar to the large triangle method, transforming to world and voxel space [S1, unofficial]. It computes the plane equation in voxel space using the normal and distance D [S1, unofficial]. Local size is 32 threads per workgroup [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Efficient for large triangles that would otherwise cause excessive overdraw in rasterization-based voxelization [S1, unofficial].
*   **Strengths:** Avoids atomic contention for large triangles by dedicating a workgroup. Simple implementation compared to hierarchical methods [G].
*   **Limitations:** Not suitable for small triangles due to overhead. Requires careful handling of precision and boundary conditions [G].
*   **When to Use:** When the scene contains a mix of small and large triangles, and the large triangles are the primary source of overdraw [G].
*   **When Not to Use:** When the scene consists mostly of small triangles, or when memory bandwidth is a critical bottleneck [G].

## Background
Not given in the sources.

## Sources
[S1] Oshanath/Voxel-Cone-Tracing, https://github.com/Oshanath/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
