# Voxelization Optimization
## Overview
Voxelization Optimization reduces the computational cost and draw-call overhead of converting geometric primitives into voxel grids for real-time rendering [S1, S2, unofficial]. Unlike methods that optimize storage density or compression, it accelerates the generation pipeline through GPU-specific features like stream output caching, instanced rendering, level-of-detail simplification, and precomputed transformations [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input:** 3D mesh data (vertices, indices), transformation matrices, voxel grid resolution, and slice configuration (e.g., number of depth slices for 3D texture generation) [S1, unofficial].
- **Output:** A 3D voxel grid (volume texture or structured array) representing occupancy, density, or normals [S1, unofficial].

### Data Structures
1. **Stream Output Buffer:** A GPU buffer storing transformed vertex positions and attributes to avoid per-slice recomputation [S1, unofficial].
2. **Instance Buffer:** Per-instance data specifying the target slice index or transformation offset for each draw call [S1, unofficial].
3. **LOD Mesh:** A simplified version of the input mesh with reduced vertex/face count for the voxelization pass [S1, unofficial].

### Steps
1. **Mesh Simplification (LOD):** Replace the high-fidelity input mesh with a low-polygon approximation to speed up rasterization [S1, unofficial].
2. **Stream Output Caching:** For deforming meshes (e.g., skinned characters), render the mesh once to a stream output buffer to cache transformed vertices, avoiding recomputation for each slice [S1, unofficial].
3. **Instanced Rendering Setup:** Configure the draw call to use instancing, using the instance ID to specify the target slice to draw all slices in a single draw call [S1, unofficial].
4. **Voxelization Pass:** Rasterize the simplified mesh or cached vertices for each instance, converting fragments into voxel values written to the 3D volume texture [S1, unofficial].
5. **Static Object Handling:** Do not re-voxelize static objects unless necessary, but dynamic lights intersecting static objects should force re-voxelization [S2, unofficial].
6. **Precomputed Transformations:** For obstacles with simple analytic transformations (rigid translation/rotation), precompute the voxelization and apply the inverse transformation at access time rather than re-voxelizing [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_voxelization(mesh, slices, is_deforming, is_static, dynamic_lights):
    # Step 1: Mesh simplification (LOD)
    lod_mesh = mesh.simplify(target_ratio=0.1)  # Standard mesh decimation [G]

    # Step 2 & 3: Stream output or instancing
    if is_deforming:
        # Apply skinning matrices once and capture to stream output buffer [S1, unofficial]
        transformed_vertices = [v.transform(lod_mesh.skinning_matrix) for v in lod_mesh.vertices]
    else:
        transformed_vertices = lod_mesh.vertices

    instance_data = [slice_params for slice_params in slices]
    voxel_grid = rasterize_instanced(transformed_vertices, lod_mesh.indices, instance_data)

    # Step 5: Static object handling
    if is_static:
        # Check intersection with dynamic lights [S2, unofficial]
        needs_revoxel = any(light.ray_intersects_bounding_box(voxel_grid.bbox) for light in dynamic_lights)
        if needs_revoxel:
            voxel_grid = rasterize_instanced(transformed_vertices, lod_mesh.indices, instance_data)
    else:
        # Step 6: Precomputed transformations for rigid bodies [S1, unofficial]
        voxel_grid.access_transform = lod_mesh.model_matrix.inverse()

    return voxel_grid

def rasterize_instanced(vertices, indices, instance_data):
    # Standard GPU instanced rasterization [G]
    width, height, depth = 64, 64, 64  # Example resolution [G]
    grid = [[[0] * depth for _ in range(height)] for _ in range(width)]
    for instance in instance_data:
        slice_transform = instance.matrix
        slice_idx = instance.slice_index
        for i in range(0, len(indices), 3):
            v0, v1, v2 = vertices[indices[i]], vertices[indices[i+1]], vertices[indices[i+2]]
            projected = [v.transform(slice_transform) for v in (v0, v1, v2)]
            rasterize_triangle(projected, slice_idx, grid)
    return grid

def rasterize_triangle(v0, v1, v2, slice_idx, grid):
    # Standard triangle rasterization [G]
    min_x, max_x = max(0, int(min(v0.x, v1.x, v2.x))), min(len(grid)-1, int(max(v0.x, v1.x, v2.x)))
    min_y, max_y = max(0, int(min(v0.y, v1.y, v2.y))), min(len(grid[0])-1, int(max(v0.y, v1.y, v2.y)))
    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            if is_point_in_triangle((x, y), v0, v1, v2):
                grid[x][y][slice_idx] = 1

def is_point_in_triangle(p, v0, v1, v2):
    # Barycentric coordinate test [G]
    denom = (v1.y - v2.y) * (v0.x - v2.x) + (v2.x - v1.x) * (v0.y - v2.y)
    if denom == 0: return False
    w0 = ((v1.y - v2.y) * (p[0] - v2.x) + (v2.x - v1.x) * (p[1] - v2.y)) / denom
    w1 = ((v2.y - v0.y) * (p[0] - v2.x) + (v0.x - v2.x) * (p[1] - v2.y)) / denom
    w2 = 1.0 - w0 - w1
    return w0 >= 0 and w1 >= 0 and w2 >= 0
```

### Parameters
- **LOD Reduction Factor:** Not given in the sources. [G]
- **Slice Count:** Determined by the required Z-resolution of the 3D texture. [G]

### Edge Cases and Pitfalls
- **Dynamic Lights:** Dynamic lights intersecting static objects should force re-voxelization to maintain correct lighting contributions [S2, unofficial].
- **Rigid Transformations:** Precomputed voxelization for rigid bodies requires applying the inverse transformation at access time to maintain correct spatial alignment [S1, unofficial].

## Subtopics

### [32nd Bit Avoidance Modification](3351-32nd-bit-avoidance-modification.md)
The 32nd Bit Avoidance Modification adjusts the solid voxelization and density computation pipelines to exclude the highest bit of 32-bit storage formats, which is reserved for other purposes. It restricts voxel and density data to the lower bits, distinguishing it from general sparse voxelization by targeting bit-packing constraints in dense grids.

### [Sparse Voxelization with Oracle and Parallel Scan](3687-sparse-voxelization-with-oracle-and-parallel-scan.md)
Sparse Voxelization with Oracle and Parallel Scan is a real-time, high-resolution technique for reconstructing 3D surface models from image-based inputs using a coarse-to-fine voxel hierarchy. It solves the problem of on-the-fly surface reconstruction by iteratively refining a sparse list of voxels, using an oracle kernel to cull empty space and a parallel prefix sum scan to compact the list. Unlike bottom-up approaches or methods designed for static models, this method is top-down and optimized for interactive rates by leveraging GPU parallelism for both computation and rendering.

### [Greedy Voxel Mesh Optimization](3979-greedy-voxel-mesh-optimization.md)
Greedy Voxel Mesh Optimization is a greedy algorithm that optimizes voxel mesh generation by merging adjacent identical tiles into larger rectangular quads to reduce draw calls. It operates on 2D slices (e.g., the XZ plane) of solid voxels, differing from its parent [Voxelization Optimization](3191-voxelization-optimization.md) by focusing on the geometric merging phase after occlusion culling. It differs from [Disjoint Set Mesh Optimization](4495-disjoint-set-mesh-optimization.md) by using a simple iterative expansion rather than a Disjoint Set Union structure for the merging logic.

### Stream Output for Voxelization
A technique to optimize voxelization of deforming meshes by caching transformed vertices, avoiding recomputation for each slice [S1, unofficial]. It uses stream output to cache an entire buffer of transformed vertices during the voxelization of deforming meshes (e.g., skinned characters) [S1, unofficial].

### Min/Max Altitude Heightmap Optimization
Stores per-column minimum and maximum occupied voxel heights to skip empty or fully occupied columns during meshing [S3, unofficial]. On voxel addition (index > 0), `OnVoxelAdded(i, j, k)` updates the heightmaps to reflect the new occupied column [S3, unofficial]. On voxel removal (index == 0), `OnVoxelRemoved(i, j, k)` updates the heightmaps to reflect the cleared column [S3, unofficial]. Initialize `minAltitude` array to `Constants.ChunkSize` (32) for all columns, indicating initially empty columns [S3, unofficial]. `minAltitude` is a byte array of size `ChunkSizeSquared` (1024 bytes), storing the lowest occupied Y index per XZ column [S3, unofficial]. `maxAltitude` is a byte array of size `ChunkSizeSquared` (1024 bytes), storing the highest occupied Y index per XZ column [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Enables real-time voxelization on fast GPUs. Techniques are used in games like *Rise of Tomb Raider* (voxel AO) and *The Tomorrow Children* (consoles) [S2, unofficial].
- **Strengths:** Significant reduction in draw calls and vertex transformation overhead.
- **Limitations:** Requires GPU support for stream output and instancing. Dynamic light interactions complicate static object optimization [S2, unofficial].
- **Scaling:** Sparse Voxel Octrees can reduce memory requirements, and voxel cascades can improve framerates through clever updating frequency changes [S2, unofficial].

## Background
The use of stream output for caching transformed vertices was introduced to handle deforming meshes efficiently [S1, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Voxel-based Global Illumination – Wicked Engine, https://turanszkij.wordpress.com/2017/08/30/voxel-based-global-illumination/, fetched 2026-10-28 (unofficial)
[S3] vercidium-patreon/meshing, https://github.com/vercidium-patreon/meshing, fetched 2026-10-26 (unofficial)
