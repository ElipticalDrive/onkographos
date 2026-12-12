# Voxelization Optimization


## Overview
Voxelization Optimization encompasses techniques to reduce the computational cost and memory bandwidth of converting geometric primitives into voxel grids, particularly in real-time applications. It addresses the bottleneck of high draw-call counts and redundant vertex transformation during the rasterization-to-voxel pipeline. Unlike general sparse structures that focus on storage density, this method focuses on the *process* of voxelization itself, using GPU-specific features like stream output and instancing to accelerate the generation phase [S1, S2, unofficial].

## How it works
The method optimizes the standard voxelization pipeline (typically a geometry shader or compute shader approach) through four primary mechanisms: stream output caching, instanced rendering, level-of-detail (LOD) simplification, and precomputed transformations.

### Inputs and Outputs
- **Input:** 3D mesh data (vertices, indices), transformation matrices (model, view, projection), voxel grid resolution, and slice configuration (e.g., number of depth slices for 3D texture generation).
- **Output:** A 3D voxel grid (volume texture or structured array) representing occupancy, density, or normals.

### Data Structures
1.  **Stream Output Buffer:** A GPU buffer storing transformed vertex positions and attributes. Size depends on the mesh vertex count and number of slices if caching per-slice data, or just the mesh size if caching global transformations [S1, unofficial].
2.  **Instance Buffer:** Contains per-instance data specifying the target slice index or transformation offset for each draw call [S1, unofficial].
3.  **LOD Mesh:** A simplified version of the input mesh with reduced vertex/face count, used for the voxelization pass [S1, unofficial].

### Steps
1.  **Mesh Simplification (LOD):** Replace the high-fidelity input mesh with a low-polygon approximation. This reduces the number of primitives processed by the geometry/compute shader, lowering rasterization overhead [S1, unofficial].
2.  **Stream Output Caching (for Deforming Meshes):**
    - If the mesh is static, skip this step.
    - If the mesh is deforming (e.g., skinned), render the mesh once to a stream output buffer. This caches the transformed vertices in world/view space, avoiding the recomputation of skinning matrices and vertex transformations for every subsequent voxel slice [S1, unofficial].
3.  **Instanced Rendering Setup:**
    - Configure the draw call to use instancing.
    - The instance buffer defines the parameters for each slice (e.g., the Z-depth or specific transformation matrix for that slice).
    - This reduces $N$ draw calls (one per slice) to a single draw call with $N$ instances [S1, unofficial].
4.  **Voxelization Pass:**
    - The GPU rasterizes the simplified mesh (or cached vertices) for each instance.
    - Fragments are converted into voxel values (occupancy/density) and written to the 3D volume texture or structured buffer.
5.  **Static Object Handling:**
    - Do not re-voxelize static objects unless their environment changes.
    - Note: Dynamic lights intersecting static objects may necessitate re-voxelization of the affected static volumes to update lighting contributions [S2, unofficial].
6.  **Precomputed Transformations (for Rigid Bodies):**
    - If an obstacle undergoes simple analytic transformations (rigid translation/rotation), precompute the voxelization.
    - Apply the inverse transformation at access time rather than re-voxelizing [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_voxelization(mesh, slices, is_deforming, is_static):
    """
    Optimizes the voxelization process based on mesh type and scene state.
    """
    # Step 1: Simplify mesh for performance
    lod_mesh = simplify_mesh(mesh, target_poly_count=mesh.poly_count / 10)
    
    # Step 2: Handle Deforming Meshes with Stream Output
    if is_deforming:
        # Cache transformed vertices to avoid per-slice skinning computation
        transformed_vertices = render_to_stream_output(lod_mesh)
        # Use cached vertices for subsequent slices
        voxel_grid = voxelize_from_cached_vertices(transformed_vertices, slices)
    else:
        # Step 3: Use Instancing for Single Draw Call
        instance_data = create_instance_buffer(slices)
        voxel_grid = voxelize_instanced(lod_mesh, instance_data)
        
    # Step 4: Handle Static Objects
    if is_static:
        # Do not re-voxelize unless necessary (e.g., dynamic light intersection)
        if dynamic_light_intersects_static(voxel_grid):
            voxel_grid = revoxelize_static_object(lod_mesh)
        else:
            # Use cached voxel grid
            pass
            
    return voxel_grid
```

### Parameters
- **LOD Reduction Factor:** Typically 10:1 or higher for obstacles, balancing accuracy with speed [S1, unofficial].
- **Slice Count:** Determined by the required Z-resolution of the 3D texture.

### Edge Cases and Pitfalls
- **Dynamic Lights:** Failing to re-voxelize static objects when dynamic lights intersect them leads to incorrect lighting (shadows/occlusion) [S2, unofficial].
- **Memory Bandwidth:** Stream output buffers consume GPU memory; ensure sufficient VRAM for large meshes [S1, unofficial].
- **Precision:** Precomputed transformations for rigid bodies must handle inverse transformations carefully to avoid floating-point artifacts [S1, unofficial].

## Subtopics

### [32nd Bit Avoidance Modification](3351-32nd-bit-avoidance-modification.md)
The 32nd Bit Avoidance Modification adjusts the solid voxelization and density computation pipelines to exclude the highest bit of 32-bit storage formats, which is reserved for other purposes. It restricts voxel and density data to the lower bits, distinguishing it from general sparse voxelization by targeting bit-packing constraints in dense grids.

### [Sparse Voxelization with Oracle and Parallel Scan](3687-sparse-voxelization-with-oracle-and-parallel-scan.md)
Sparse Voxelization with Oracle and Parallel Scan is a real-time, high-resolution technique for reconstructing 3D surface models from image-based inputs (calibrated RGB camera streams) using a coarse-to-fine voxel hierarchy. It solves the problem of on-the-fly surface reconstruction by iteratively refining a sparse list of voxels, using an oracle kernel to cull empty space and a parallel prefix sum scan to compact the list, ensuring that only relevant voxels are subdivided. Unlike bottom-up approaches or methods designed for static models, this method is top-down and optimized for interactive rates (e.g., >30 fps at 1024^3 resolution) by leveraging GPU parallelism for both computation and rendering.

### [Greedy Voxel Mesh Optimization](3979-greedy-voxel-mesh-optimization.md)
Greedy Voxel Mesh Optimization is a greedy algorithm that optimizes voxel mesh generation by merging adjacent identical tiles into larger rectangular quads to reduce draw calls. It operates on 2D slices (e.g., the XZ plane) of solid voxels, differing from its parent [Voxelization Optimization](3191-voxelization-optimization.md) by focusing on the geometric merging phase after occlusion culling. It differs from [Disjoint Set Mesh Optimization](4495-disjoint-set-mesh-optimization.md) by using a simple iterative expansion rather than a Disjoint Set Union structure for the merging logic.

### Stream Output for Voxelization
A technique to optimize voxelization of deforming meshes by caching transformed vertices, avoiding recomputation for each slice [S1, unofficial]. It uses stream output to cache an entire buffer of transformed vertices during the voxelization of deforming meshes (e.g., skinned characters) [S1, unofficial].

### Min/Max Altitude Heightmap Optimization
Stores per-column minimum and maximum occupied voxel heights to skip empty or fully occupied columns during meshing [S3, unofficial]. On voxel addition (index > 0), `OnVoxelAdded(i, j, k)` updates the heightmaps to reflect the new occupied column. On voxel removal (index == 0), `OnVoxelRemoved(i, j, k)` updates the heightmaps to reflect the cleared column. Initialize `minAltitude` array to `Constants.ChunkSize` (32) for all columns, indicating initially empty columns. `minAltitude` is a byte array of size `ChunkSizeSquared` (1024 bytes), storing the lowest occupied Y index per XZ column. `maxAltitude` is a byte array of size `ChunkSizeSquared` (1024 bytes), storing the highest occupied Y index per XZ column [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Reduces voxelization time from $O(N \cdot S)$ (where $N$ is primitives and $S$ is slices) to $O(N + S)$ for static/rigid cases, and $O(V + S)$ for deforming cases with stream output, where $V$ is vertex count [S1, unofficial].
- **Memory Complexity:** Increases memory usage due to stream output buffers and instance buffers. The LOD mesh reduces vertex memory footprint during processing [S1, unofficial].
- **Performance:** Enables real-time voxelization on fast GPUs. Techniques are used in games like *Rise of Tomb Raider* (voxel AO) and *The Tomorrow Children* (consoles) [S2, unofficial].
- **Strengths:** Significant reduction in draw calls and vertex transformation overhead.
- **Limitations:** Requires GPU support for stream output and instancing. Dynamic light interactions complicate static object optimization [S2, unofficial].

## Background
Voxelization optimization techniques have evolved alongside real-time global illumination and voxel cone tracing. Early implementations suffered from high draw-call overhead. The use of stream output for caching transformed vertices was introduced to handle deforming meshes efficiently [S1, unofficial]. Sparse Voxel Octrees and voxel cascades were later integrated to manage memory and update frequencies, as seen in implementations like the Wicked Engine [S2, unofficial]. These methods are critical for real-time applications requiring dynamic voxel-based lighting and shadows.

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Voxel-based Global Illumination – Wicked Engine, https://turanszkij.wordpress.com/2017/08/30/voxel-based-global-illumination/, fetched 2026-10-28 (unofficial)
[S3] vercidium-patreon/meshing, https://github.com/vercidium-patreon/meshing, fetched 2026-10-26 (unofficial)
