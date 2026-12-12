# Vertex Cluster Assignment

Also called: RegularGrid::queryCluster, Thermal Grid Filling, points variant

## Overview
Vertex Cluster Assignment maps a set of 3D points to discrete voxel cluster IDs based on their spatial occupancy within a regular 3D grid [S1, unofficial]. It serves as the final step in point cloud voxelization pipelines, converting continuous point coordinates into a sparse or dense grid structure where each point is associated with a specific voxel index [S1, unofficial]. The method is frequently paired with thermal data aggregation steps in GPU compute shader pipelines [S2, unofficial]. It builds on [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md) by refining the initial bound-based mapping into explicit cluster IDs for each vertex [S1, unofficial].

## How it works
**Inputs:**
- `vertices`: A buffer of 3D point positions [S1, unofficial].
- `aabbMin`: The minimum corner of the voxel grid's axis-aligned bounding box (AABB) [S1, unofficial].
- `cellSize`: The uniform side length of a single voxel [S1, unofficial].
- `gridDims`: The dimensions of the grid in number of voxels [S1, unofficial].
- `numVertices`: The total count of input points [S1, unofficial].

**Outputs:**
- `clusterSSBO`: A GPU buffer containing the assigned cluster ID for each vertex [S1, unofficial].
- `clusterIdx`: A CPU-side vector populated with the cluster IDs read back from `clusterSSBO` [S1, unofficial].

**Data Structures:**
- `vertexSSBO`: GPU buffer storing vertex positions, bound as a read buffer [S1, unofficial].
- `gridSSBO`: GPU buffer storing grid metadata, bound as a read buffer [S1, unofficial].
- `clusterSSBO`: GPU buffer storing the resulting cluster IDs, bound for write access [S1, unofficial].

**Parameters:**
- `aabbMin`: `vec3` representing the lower bound of the grid [S1, unofficial].
- `cellSize`: `float` representing voxel edge length [S1, unofficial].
- `gridDims`: `ivec3` representing the number of voxels in x, y, and z [S1, unofficial].
- `numVertices`: `GLuint` representing the number of points to process [S1, unofficial].

**Steps:**
1. **Buffer Setup:** Bind `vertexSSBO` (points), `gridSSBO`, and `clusterSSBO` (write) [S1, unofficial].
2. **Uniform Configuration:** Set the compute shader uniforms: `aabbMin`, `cellSize`, `gridDims`, and `numVertices` [S1, unofficial].
3. **Shader Execution:** Dispatch the compute shader `_assignVertexClusterShader` [S1, unofficial].
4. **Result Retrieval:** Read cluster IDs from `clusterSSBO` and populate `clusterIdx` vector [S1, unofficial].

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
    inv_cell_size = 1.0 / cell_size
    
    for i in range(num_vertices):
        x, y, z = vertices[i]
        
        # Calculate voxel indices by subtracting aabbMin, dividing by cellSize, and casting to integer
        idx_x = int((x - aabb_min[0]) * inv_cell_size)
        idx_y = int((y - aabb_min[1]) * inv_cell_size)
        idx_z = int((z - aabb_min[2]) * inv_cell_size)
        
        # Combine indices into a single cluster ID (exact 1D layout depends on grid implementation [G])
        cluster_id = idx_x + idx_y * grid_dims[0] + idx_z * grid_dims[0] * grid_dims[1]
        
        cluster_ids[i] = cluster_id
        
    return cluster_ids
```

**Edge Cases and Pitfalls:**
- **Out-of-Bounds Vertices:** Vertices outside the `aabbMin` and `aabbMin + grid_dims * cell_size` range will produce negative or excessive indices; the implementation must clamp indices or handle out-of-bounds cases explicitly [G].
- **Precision Issues:** Floating-point precision in position calculations can lead to inconsistent cluster assignments for vertices very close to voxel boundaries; using consistent casting (e.g., truncation) is critical [G].
- **Grid Dimensions:** The `grid_dims` must be consistent with the `cell_size` and the expected data extent to avoid incorrect cluster IDs or wasted memory [G].

## Subtopics

### [Voxel Fragmentation via Grid Clustering](10530-voxel-fragmentation-via-grid-clustering.md)
Assigns a discrete voxel cluster ID to each triangle face by statistically sampling intersections with a regular voxel grid. It determines which continuous surface fragment primarily occupies a specific voxel value, enabling triangle mesh conversion into sparse voxel grids for volume rendering. Choose this when working with triangle meshes rather than point clouds.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of vertices, as each vertex is processed independently in constant time [G].
- **Memory Complexity:** $O(N)$ for storing the output cluster IDs, plus $O(W \times H \times D)$ for the grid storage [G].
- **Performance:** The method is highly parallelizable and efficient on GPU architectures using compute shaders [S2, unofficial]. The primary bottleneck is memory bandwidth when reading/writing large buffers [G].
- **Strengths:** Simple, fast, and deterministic mapping [G].
- **Limitations:** Does not handle overlapping points or density estimation directly [G]. Requires pre-defined grid bounds and cell size [S1, unofficial].
- **When to Use:** When converting point clouds to a grid structure for further processing [G].
- **When Not to Use:** When the input data is a triangle mesh (use Voxel Fragmentation via Grid Clustering instead) or when density-based voxelization is required [G].

## Background
The method originates from GPU compute shader implementations for thermal point cloud voxelization [S2, unofficial]. It is used to assign cluster IDs to vertices based on their occupancy in a regular grid [S1, unofficial]. The technique is a fundamental building block in GPU-accelerated voxelization pipelines.

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] AlfonsoLRz/tpc-anomalies, https://github.com/AlfonsoLRz/tpc-anomalies, fetched 2026-10-27 (unofficial)
