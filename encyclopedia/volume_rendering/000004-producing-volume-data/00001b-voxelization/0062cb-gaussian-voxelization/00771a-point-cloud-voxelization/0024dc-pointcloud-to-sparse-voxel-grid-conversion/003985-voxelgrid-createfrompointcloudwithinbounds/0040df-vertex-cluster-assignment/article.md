# Vertex Cluster Assignment

Also called: RegularGrid::queryCluster, Thermal Grid Filling, points variant

## Overview
Vertex Cluster Assignment maps a set of 3D points (vertices) to discrete voxel cluster IDs based on their spatial occupancy within a regular 3D grid [S1, unofficial]. It serves as the final step in point cloud voxelization pipelines, converting continuous point coordinates into a sparse or dense grid structure where each point is associated with a specific voxel index [S1, unofficial]. Unlike methods that aggregate data values (such as thermal readings) during the mapping process, this specific variant focuses solely on assigning the geometric cluster identity, though it is often paired with aggregation steps in thermal visualization contexts [S2, unofficial]. It builds on [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md) by refining the initial bound-based mapping into explicit cluster IDs for each vertex.

## How it works
**Inputs:**
- `vertices`: A buffer of 3D points (positions), typically stored in a `std::vector` or GPU buffer.
- `aabbMin`: The minimum corner of the voxel grid's axis-aligned bounding box (AABB).
- `cellSize`: The side length of a single voxel (uniform in all dimensions).
- `gridDims`: The dimensions of the grid (width, height, depth) in number of voxels.
- `numVertices`: The total count of input points.

**Outputs:**
- `clusterSSBO`: A buffer containing the assigned cluster ID for each vertex.
- `clusterIdx`: A vector populated with the cluster IDs read back from `clusterSSBO`.

**Data Structures:**
- `vertexSSBO`: GPU buffer storing vertex positions.
- `gridSSBO`: GPU buffer storing grid metadata or auxiliary data (read-only for this step).
- `clusterSSBO`: GPU buffer storing the resulting cluster IDs (write-only for this step).

**Parameters:**
- `aabbMin`: `vec3` representing the lower bound of the grid.
- `cellSize`: `float` representing voxel edge length.
- `gridDims`: `ivec3` representing the number of voxels in x, y, and z.
- `numVertices`: `GLuint` representing the number of points to process.

**Steps:**
1. **Buffer Setup:** Bind the vertex positions to `vertexSSBO`, the grid data to `gridSSBO`, and prepare `clusterSSBO` for writing.
   - `vertexSSBO` is set as a read buffer with `GL_STATIC_DRAW`.
   - `gridSSBO` is set as a read buffer with `GL_DYNAMIC_DRAW`.
   - `clusterSSBO` is prepared for write access.
2. **Uniform Configuration:** Set the compute shader uniforms:
   - `aabbMin`: The minimum bounds of the grid.
   - `cellSize`: The size of each voxel.
   - `gridDims`: The dimensions of the grid.
   - `numVertices`: The number of vertices to process.
3. **Shader Execution:** Dispatch the compute shader `_assignVertexClusterShader`.
   - The shader processes each vertex in parallel.
   - For each vertex, it calculates the voxel index by subtracting `aabbMin` from the vertex position, dividing by `cellSize`, and casting to an integer index.
   - The calculated index (cluster ID) is written to `clusterSSBO` at the corresponding vertex index.
4. **Result Retrieval:** Read back the `clusterSSBO` to populate the `clusterIdx` vector on the CPU side.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_vertex_clusters(vertices, aabb_min, cell_size, grid_dims):
    """
    Assigns a cluster ID to each vertex based on its position in the regular grid.
    
    Args:
        vertices: List of (x, y, z) coordinates.
        aabb_min: (x, y, z) minimum bounds of the grid.
        cell_size: Float size of each voxel.
        grid_dims: (width, height, depth) in voxels.
        
    Returns:
        cluster_ids: List of integer cluster IDs for each vertex.
    """
    num_vertices = len(vertices)
    cluster_ids = [0] * num_vertices
    
    # Calculate inverse cell size for efficiency
    inv_cell_size = 1.0 / cell_size
    
    for i in range(num_vertices):
        x, y, z = vertices[i]
        
        # Calculate relative position within the grid
        rel_x = x - aabb_min[0]
        rel_y = y - aabb_min[1]
        rel_z = z - aabb_min[2]
        
        # Calculate voxel indices
        idx_x = int(rel_x * inv_cell_size)
        idx_y = int(rel_y * inv_cell_size)
        idx_z = int(rel_z * inv_cell_size)
        
        # Combine indices into a single cluster ID (assuming row-major or similar layout)
        # Note: Exact layout depends on grid_dims and memory layout. 
        # A common 3D to 1D mapping is:
        # cluster_id = idx_x + idx_y * grid_dims[0] + idx_z * grid_dims[0] * grid_dims[1]
        
        cluster_id = idx_x + idx_y * grid_dims[0] + idx_z * grid_dims[0] * grid_dims[1]
        
        cluster_ids[i] = cluster_id
        
    return cluster_ids
```

**Edge Cases and Pitfalls:**
- **Out-of-Bounds Vertices:** Vertices outside the `aabbMin` and `aabbMin + grid_dims * cell_size` range will produce negative or excessive indices. The implementation must clamp indices or handle out-of-bounds cases explicitly to avoid memory access violations [G].
- **Precision Issues:** Floating-point precision in position calculations can lead to inconsistent cluster assignments for vertices very close to voxel boundaries. Using consistent casting (e.g., truncation vs. rounding) is critical [G].
- **Grid Dimensions:** The `grid_dims` must be consistent with the `cell_size` and the expected data extent. Mismatches can lead to incorrect cluster IDs or wasted memory [G].

## Subtopics

### [Voxel Fragmentation via Grid Clustering](10530-voxel-fragmentation-via-grid-clustering.md)
Assigns a discrete voxel cluster ID to each triangle face by statistically sampling intersections with a regular voxel grid. It determines which continuous surface fragment primarily occupies a specific voxel value, enabling triangle mesh conversion into sparse voxel grids for volume rendering. Choose this when working with triangle meshes rather than point clouds.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of vertices. Each vertex is processed independently in constant time.
- **Memory Complexity:** $O(N)$ for storing the output cluster IDs. The grid storage is $O(W \times H \times D)$, where $W, H, D$ are grid dimensions.
- **Performance:** The method is highly parallelizable and efficient on GPU architectures using compute shaders. The primary bottleneck is memory bandwidth when reading/writing large buffers.
- **Strengths:** Simple, fast, and deterministic mapping. Suitable for real-time applications.
- **Limitations:** Does not handle overlapping points or density estimation directly. Requires pre-defined grid bounds and cell size.
- **When to Use:** When converting point clouds to a grid structure for further processing (e.g., sparse voxel octrees, volume rendering).
- **When Not to Use:** When the input data is a triangle mesh (use Voxel Fragmentation via Grid Clustering instead) or when density-based voxelization is required.

## Background
The method originates from implementations in thermal point cloud voxelization pipelines, specifically within the `tpc-anomalies` project [S2, unofficial]. It is also referenced in the context of voxel fragmentation for mesh conversion in `VoxelFragmentML` [S1, unofficial]. The technique is a fundamental building block in GPU-accelerated voxelization, leveraging compute shaders for parallel assignment.

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] AlfonsoLRz/tpc-anomalies, https://github.com/AlfonsoLRz/tpc-anomalies, fetched 2026-10-07 (unofficial)
