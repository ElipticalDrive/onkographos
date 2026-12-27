# VoxelGrid Mesh Generation

Also called: getAllCellMeshWithCond, getAllCellMeshWithIds

## Overview
VoxelGrid Mesh Generation constructs a combined triangle mesh from a list of voxel linear IDs by transforming a base voxel mesh and adjusting triangle indices to maintain connectivity [S1, S2, unofficial]. It generates a triangle mesh from a set of voxels in a VoxelGrid that satisfy a specific condition or are identified by a list of IDs, transforming a base cell mesh (wireframe or faceted) into world space for each selected voxel [S2, unofficial]. Unlike [Naive Voxel Mesh Generation (All Faces)](21928-naive-voxel-mesh-generation-all-faces.md) which renders every face regardless of occlusion, this method skips fully internal voxels entirely, generating a complete cube mesh only for voxels adjacent to air or transparent blocks [S3, S4, unofficial]. It does not share vertices between adjacent voxels, resulting in a non-indexed or per-voxel indexed structure with significant vertex duplication [S2, unofficial].

## How it works
**Inputs:**
- A list of voxel linear IDs (`cell_ids`) or a predicate function (`func`) to identify voxels [S1, S2, unofficial].
- A base voxel mesh geometry, which can be a wireframe or a faceted (filled) mesh [S1, S2, unofficial].
- The voxel grid cell size (`cellSize`) [S2, unofficial].
- The voxel grid origin (implicit in coordinate calculations) [S5, unofficial].

**Outputs:**
- A combined triangle mesh containing vertices and triangles for all selected voxels [S1, S2, unofficial].

**Data Structures:**
- **Base Mesh:** Contains an array of vertices `baseMesh->vertices()` of size $N_v$ and an array of triangles `baseMesh->triangles()` of size $N_t$ [S1, unofficial]. Each triangle is defined by 3 vertex indices [S1, S2, unofficial].
- **Output Vertex Array:** A flattened array `vs` of size $N_{v,total} = N_{nonZero} \times N_v$, where $N_{nonZero}$ is the number of selected voxels [S1, S2, unofficial].
- **Output Triangle Array:** A flattened array `ts` of size $N_{t,total} = N_{nonZero} \times N_t$ [S1, S2, unofficial].
- **Index Offset Vector:** A 3-component unsigned integer vector `offsetT` with components $(N_v, N_v, N_v)$, used to offset triangle vertex indices [S1, S2, unofficial].

**Steps:**
1. **Identify Voxels:** Determine the set of voxel indices to process. This can be done by iterating all cells and checking a predicate function `detect_non_empty_cells(func)` or by using a provided list of linear indices `cell_ids` [S2, unofficial]. Let $N_{nonZero}$ be the count of selected voxels [S1, S2, unofficial].
2. **Select Base Geometry:** Choose the base mesh geometry. If the `filled` flag is true, use the faceted (solid faces) mesh; otherwise, use the wireframe mesh [S1, S2, unofficial]. Let $N_v$ be the number of vertices and $N_t$ be the number of triangles in the selected base mesh [S1, S2, unofficial].
3. **Allocate Output Arrays:** Initialize the output vertex array `vs` with size $N_{v,total} = N_{nonZero} \times N_v$ and the triangle array `ts` with size $N_{t,total} = N_{nonZero} \times N_t$ [S1, S2, unofficial].
4. **Compute Index Offset:** Calculate the triangle index offset vector `offsetT` as $(N_v, N_v, N_v)$ [S1, S2, unofficial].
5. **Process Each Voxel:** For each selected voxel index $i$ from $0$ to $N_{nonZero} - 1$:
    a. Retrieve the voxel's integer 3D coordinates `cell` $(x, y, z)$ [S1, S2, unofficial].
    b. Compute the world-space vertex offset: `offsetV` = `cell` $\times$ `cellSize` [S1, S2, unofficial].
    c. Transform Vertices: For each vertex $v$ in the base mesh ($0 \le v < N_v$):
       $$v_{out}[i \cdot N_v + v] = v_{base}[v] + \text{offsetV}$$
       [S1, S2, unofficial]
    d. Transform Triangles: For each triangle $t$ in the base mesh ($0 \le t < N_t$):
       $$t_{out}[i \cdot N_t + t] = t_{base}[t] + i \cdot N_v$$
       [S1, S2, unofficial]
       Note: The triangle indices are incremented by $i \cdot N_v$ to prevent triangles from referencing vertices belonging to previously processed cells [S1, S2, unofficial].
6. **Assign Output:** Assign the filled vertex and triangle arrays to the output mesh object and return it [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_grid_mesh(cell_ids, base_vertices, base_triangles, cell_size, filled=False):
    """
    Generates a combined triangle mesh from a list of voxel linear IDs.
    """
    num_non_zero = len(cell_ids)
    
    # Select base mesh geometry based on 'filled' flag
    if filled:
        bv = base_vertices.faceted
        bt = base_triangles.faceted
    else:
        bv = base_vertices.wireframe
        bt = base_triangles.wireframe
        
    num_v = len(bv)
    num_t = len(bt)
    
    # Allocate output arrays
    total_vertices = num_non_zero * num_v
    total_triangles = num_non_zero * num_t
    vertices = [None] * total_vertices
    triangles = [None] * total_triangles
    
    # Index offset for triangles
    offset_t = num_v
    
    # Process each voxel
    for i, cell_id in enumerate(cell_ids):
        # a. Retrieve integer 3D coordinates from linear ID
        # [G] Linear ID to 3D conversion depends on grid dimensions and memory layout (e.g., row-major).
        # Implementation not provided in sources.
        # cell_coords = get_cell_coords_from_linear_id(cell_id)
        cell_coords = [0, 0, 0]
        
        # b. Compute world-space vertex offset
        offset_v = [coord * cell_size for coord in cell_coords]
        
        # c. Transform Vertices
        for v in range(num_v):
            base_v = bv[v]
            vertices[i * num_v + v] = [base_v[j] + offset_v[j] for j in range(3)]
            
        # d. Transform Triangles
        for t in range(num_t):
            base_t = bt[t]
            triangles[i * num_t + t] = [idx + i * offset_t for idx in base_t]
            
    return vertices, triangles
```

**Parameters:**
- `filled`: Boolean flag. If true, generates a faceted mesh (solid faces); if false, generates a wireframe mesh [S1, S2, unofficial].
- `cell_ids`: A vector of linear voxel indices specifying which voxels to include in the output mesh [S1, S2, unofficial].
- `func`: A template predicate function that takes a `CellType` voxel and returns a boolean. Used to filter which voxels are included in the mesh [S2, unofficial].
- `cellSize`: The size of each voxel side in world units [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Index Offset:** Triangle vertex indices must be incremented by $i \cdot N_v$ (where $i$ is the current cell index and $N_v$ is the vertex count per voxel) to prevent triangles from referencing vertices belonging to previously processed cells [S1, S2, unofficial].
- **Vertex Duplication:** Since vertices are not shared between adjacent voxels, the resulting mesh has significant vertex duplication [S2, unofficial]. This can lead to larger file sizes and increased memory usage compared to shared-vertex approaches [S2, unofficial].
- **Linear ID to 3D Conversion:** The method requires converting linear voxel IDs to 3D coordinates. The exact conversion depends on the grid's memory layout (e.g., row-major, column-major) and dimensions, which must be known or passed to the conversion function [G].

## Subtopics

### Voxel Grid Selection by ID or Location
A filter that extracts specific cells from a hypertree grid based on their IDs or spatial locations [S3, unofficial]. This variant allows for selective mesh generation based on user-defined criteria or spatial queries, rather than processing all voxels or a fixed list [S1, S2, unofficial].

### Submerged Basin Mesh Generation
A specific application of voxel mesh generation for creating a submerged basin geometry [S4, unofficial]. It calculates voxel dimensions (`bnX`, `bnZ`, `bnY`) and defines the geometry origin [S4, unofficial]. The voxel presence function `get` determines solidity: Layer 0 is solid (floor), and layers $y>0$ are solid only if they are in the perimeter columns (walls), with interior voxels empty [S4, unofficial]. Voxels are colored using `jitteredColor` based on `basinColor` [S4, unofficial].

### Voxels Grid to Point Cloud Conversion
Converts a voxel grid into a point cloud representation, where each occupied voxel is represented by a single point at its center [S5, unofficial]. It pre-allocates space for the maximum possible vertices, iterates through all voxels, and for each occupied voxel, computes the center position and color (using SDF to RGB conversion) before adding it to the mesh [S5, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is referenced in the context of hypertree grid visualization in "Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry" [S3, unofficial].

## Sources
[S1] 3DGS-FLoD/flod, https://github.com/3DGS-FLoD/flod, fetched 2026-10-27 (unofficial)
[S2] whu-lyh/flod, https://github.com/whu-lyh/flod, fetched 2026-10-27 (unofficial)
[S3] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
[S4] JerzySukiennik/voxel-demolition, https://github.com/JerzySukiennik/voxel-demolition, fetched 2026-10-28 (unofficial)
[S5] bigmat18/cuda-mesh-voxelization, https://github.com/bigmat18/cuda-mesh-voxelization, fetched 2026-10-26 (unofficial)
