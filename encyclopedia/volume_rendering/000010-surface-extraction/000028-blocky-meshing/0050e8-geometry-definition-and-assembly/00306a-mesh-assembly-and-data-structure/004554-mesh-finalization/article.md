# Mesh Finalization
Also called: VTK Mesh Finalization
## Overview
Mesh Finalization prepares a raw `RenderMesh` structure for visualization by validating topology, extrapolating cell-centered data to vertices, computing geometric attributes (normals, bounds, cell centers), and organizing scalar/vector fields for rendering [S1, unofficial].
## How it works
### Inputs and Outputs
- **Input**: A `RenderMesh` object containing raw `vertices`, `indices`, `cellConnectivity`, `cellTypes`, `cellOffsets`, and optional scalar/vector arrays [S1, unofficial].
- **Output**: The same `RenderMesh` object, now populated with `normals`, `bounds`, `cellCenters`, `pointVectorsData`, `cellVectorsData`, and validated scalar fields [S1, unofficial].

### Data Structures
The `RenderMesh` structure includes:
- `vertices`: flat float array [S1, unofficial].
- `indices`: uint32 array [S1, unofficial].
- `cellConnectivity`: concatenated vertex indices for all cells [S1, unofficial].
- `cellTypes`: cell type codes [S1, unofficial].
- `cellOffsets`: offsets into `cellConnectivity` [S1, unofficial].
- `pointScalars`: map of scalar names to float arrays [S1, unofficial].
- `pointVectors`: map of vector names to float arrays [S1, unofficial].
- `cellScalars`: map of scalar names to float arrays [S1, unofficial].
- `cellVectors`: map of vector names to float arrays [S1, unofficial].
- `pointVectorsData`: contiguous buffer for all point vectors [S1, unofficial].
- `pointVectorOffset`: map of field names to byte offsets into `pointVectorsData` [S1, unofficial].
- `pointVectorCount`: set to `perVertex` (the vertex count) [S1, unofficial].
- `cellVectorsData`: contiguous buffer for all cell vectors [S1, unofficial].
- `cellVectorOffset`: map of field names to byte offsets into `cellVectorsData` [S1, unofficial].
- `cellVectorCount`: set to `cellCount` [S1, unofficial].
- `cellVectorName`: name of the active cell vector, defaults to the first available if unset [S1, unofficial].
- `normals`: vertex normals [S1, unofficial].
- `bounds`: axis-aligned bounding box [S1, unofficial].
- `cellCenters`: computed cell centers [S1, unofficial].
- `scalarName`: name of the active scalar [S1, unofficial].

### Steps
1. **Validation**:
   - If `vertices` is empty, log error and return [S1, unofficial].
   - If `indices` is empty and the mesh is not `POLYDATA` and not `renderAsPoints`, log error and return [S1, unofficial].
   - Validate indices: if any index $\ge$ vertex count, log error, clear `indices`, and return to prevent GPU out-of-range fetch [S1, unofficial].
2. **Extrapolate Cell Data to Points**:
   - Call `mesh_utils::extrapolateCellDataToPoints` to transfer cell-centered data to vertices [S1, unofficial]. [G] The exact algorithm is not specified in the source; a standard implementation averages values from all cells sharing a vertex.
3. **Flatten Point Vectors**:
   - Concatenate all point vector fields into `pointVectorsData` with per-field offsets in `pointVectorOffset` [S1, unofficial].
   - Set `pointVectorCount` to `perVertex` (the number of vertices) [S1, unofficial].
4. **Flatten Cell Vectors**:
   - Concatenate all cell vector fields into `cellVectorsData` with per-field offsets [S1, unofficial].
   - Set `cellVectorCount` to `cellCount` [S1, unofficial].
   - Record available cell vector names [S1, unofficial]. If `cellVectorName` is unset, default to the first available cell vector name [S1, unofficial].
5. **Compute Cell Centers**:
   - For each cell, compute the center as the average of its vertex positions [S1, unofficial].
   - $$ \mathbf{c}_i = \frac{1}{k} \sum_{j=1}^{k} \mathbf{v}_{ij} $$ [S1, unofficial]
   - where $k$ is the number of vertices in cell $i$, and $\mathbf{v}_{ij}$ is the position of the $j$-th vertex of cell $i$ [S1, unofficial].
6. **Select Active Scalar**:
   - If `scalarName` is empty or not in `pointScalars`, default to the first point scalar [S1, unofficial].
   - Validate size: if the selected scalar's size does not match the vertex count, clear scalars and log error [S1, unofficial].
7. **Populate UI Data**:
   - Sort available scalar and vector names alphabetically for UI display [S1, unofficial].
   - If `vectorName` is unset, default to the first available vector name [S1, unofficial].
8. **Compute Normals**:
   - Compute vertex normals [S1, unofficial]. [G] The source calls `mesh_utils::computeNormals` but does not specify the algorithm; a standard implementation averages face normals weighted by area.
   - If normals are empty and vertices exist, assign default normals (e.g., [0,0,1]) [S1, unofficial].
9. **Compute Bounds**:
   - Compute axis-aligned bounding box from `vertices` [S1, unofficial]. [G] The source calls `mesh_utils::computeBounds` but does not specify the algorithm; a standard implementation computes per-axis minimum and maximum coordinates.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def log_error(msg):
    print(f"ERROR: {msg}")

def extrapolate_cell_data_to_points(mesh):
    # [G] Standard implementation averages cell values for shared vertices.
    # The source calls mesh_utils::extrapolateCellDataToPoints but does not specify the algorithm.
    vertex_count = len(mesh.vertices) // 3
    for name, cell_data in mesh.cell_scalars.items():
        point_data = [0.0] * vertex_count
        counts = [0] * vertex_count
        for c_idx in range(len(mesh.cell_offsets) - 1):
            start = mesh.cell_offsets[c_idx]
            end = mesh.cell_offsets[c_idx + 1]
            verts = mesh.cell_connectivity[start:end]
            val = cell_data[c_idx]
            for v in verts:
                point_data[v] += val
                counts[v] += 1
        for v in range(vertex_count):
            if counts[v] > 0:
                point_data[v] /= counts[v]
        mesh.point_scalars[name] = point_data

def compute_normals(mesh):
    # [G] Average face normals weighted by area.
    vertex_count = len(mesh.vertices) // 3
    normals = [0.0, 0.0, 0.0] * vertex_count
    for i in range(0, len(mesh.indices) - 2, 3):
        v0 = mesh.indices[i]
        v1 = mesh.indices[i + 1]
        v2 = mesh.indices[i + 2]
        p0 = mesh.vertices[v0 * 3:v0 * 3 + 3]
        p1 = mesh.vertices[v1 * 3:v1 * 3 + 3]
        p2 = mesh.vertices[v2 * 3:v2 * 3 + 3]
        e1 = [p1[j] - p0[j] for j in range(3)]
        e2 = [p2[j] - p0[j] for j in range(3)]
        n = [e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0]]
        area = (n[0]**2 + n[1]**2 + n[2]**2)**0.5
        for v in [v0, v1, v2]:
            normals[v * 3] += n[0] * area
            normals[v * 3 + 1] += n[1] * area
            normals[v * 3 + 2] += n[2] * area
    mesh.normals = normals

def compute_bounds(mesh):
    # [G] Compute axis-aligned bounding box.
    if not mesh.vertices:
        mesh.bounds = [0, 0, 0, 0, 0, 0]
        return
    mins = [float('inf')] * 3
    maxs = [float('-inf')] * 3
    for i in range(0, len(mesh.vertices), 3):
        for d in range(3):
            if mesh.vertices[i + d] < mins[d]: mins[d] = mesh.vertices[i + d]
            if mesh.vertices[i + d] > maxs[d]: maxs[d] = mesh.vertices[i + d]
    mesh.bounds = mins + maxs

def finalize_mesh(mesh):
    # 1. Validation
    if len(mesh.vertices) == 0:
        log_error("Empty vertices")
        return
    if len(mesh.indices) == 0 and not mesh.is_polydata and not mesh.render_as_points:
        log_error("Empty indices")
        return
    vertex_count = len(mesh.vertices) // 3
    for idx in mesh.indices:
        if idx >= vertex_count:
            log_error("Index out of range")
            mesh.indices = []
            return

    # 2. Extrapolate Cell Data to Points
    extrapolate_cell_data_to_points(mesh)

    # 3. Flatten Point Vectors
    mesh.point_vectors_data = []
    mesh.point_vector_offset = {}
    offset = 0
    for name, vec in mesh.point_vectors.items():
        mesh.point_vector_offset[name] = offset
        mesh.point_vectors_data.extend(vec)
        offset += len(vec)
    mesh.point_vector_count = vertex_count

    # 4. Flatten Cell Vectors
    mesh.cell_vectors_data = []
    mesh.cell_vector_offset = {}
    offset = 0
    for name, vec in mesh.cell_vectors.items():
        mesh.cell_vector_offset[name] = offset
        mesh.cell_vectors_data.extend(vec)
        offset += len(vec)
    cell_count = len(mesh.cell_offsets) - 1
    mesh.cell_vector_count = cell_count
    if not mesh.cell_vector_name:
        if mesh.cell_vectors:
            mesh.cell_vector_name = sorted(mesh.cell_vectors.keys())[0]

    # 5. Compute Cell Centers
    mesh.cell_centers = []
    for i in range(cell_count):
        start = mesh.cell_offsets[i]
        end = mesh.cell_offsets[i+1]
        cell_verts = mesh.cell_connectivity[start:end]
        center = [0.0, 0.0, 0.0]
        for v_idx in cell_verts:
            v = mesh.vertices[v_idx*3 : v_idx*3+3]
            center[0] += v[0]
            center[1] += v[1]
            center[2] += v[2]
        k = len(cell_verts)
        if k > 0:
            center[0] /= k
            center[1] /= k
            center[2] /= k
        mesh.cell_centers.append(center)

    # 6. Select Active Scalar
    if not mesh.scalar_name or mesh.scalar_name not in mesh.point_scalars:
        if mesh.point_scalars:
            mesh.scalar_name = sorted(mesh.point_scalars.keys())[0]
        else:
            mesh.point_scalars = {}
    else:
        if len(mesh.point_scalars[mesh.scalar_name]) != vertex_count:
            log_error("Scalar size mismatch")
            mesh.point_scalars = {}

    # 7. Populate UI Data
    mesh.available_scalars = sorted(mesh.point_scalars.keys())
    mesh.available_vectors = sorted(mesh.point_vectors.keys())
    if not mesh.vector_name:
        if mesh.point_vectors:
            mesh.vector_name = sorted(mesh.point_vectors.keys())[0]

    # 8. Compute Normals
    if not mesh.normals:
        compute_normals(mesh)
    if not mesh.normals and len(mesh.vertices) > 0:
        mesh.normals = [0.0, 0.0, 1.0] * vertex_count

    # 9. Compute Bounds
    compute_bounds(mesh)
```

### Edge Cases and Pitfalls
- **Empty Vertices**: Immediate return with error [S1, unofficial].
- **Empty Indices**: Only allowed for `POLYDATA` or `renderAsPoints` [S1, unofficial].
- **Index Out of Range**: Clear indices and return to avoid GPU errors [S1, unofficial].
- **Scalar Size Mismatch**: Clear scalars if size does not match vertex count [S1, unofficial].
- **Missing Cell Vector Name**: Defaults to first available [S1, unofficial].
- **Missing Vector Name**: Defaults to first available [S1, unofficial].
- **Missing Normals**: Defaults to [0,0,1] if computation fails [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [S1, unofficial].
- **Memory Complexity**: Not given in the sources. [S1, unofficial].
- **Strengths**: Ensures data consistency, enables UI-driven scalar selection, computes necessary geometric attributes [S1, unofficial].
- **Limitations**: Does not optimize geometry for rendering (e.g., does not merge vertices) [G].
- **When to Use**: After geometry generation, before GPU upload [G].
- **When Not to Use**: If raw mesh data is sufficient for debugging, or if custom normalization is required [G].

## Background
Part of the SciRender project [S1, unofficial]. It is designed to bridge CFD mesh data with visualization pipelines, handling the transition from cell-centered to point-centered data [S1, unofficial].

## Sources
[S1] thermeng/SciRender, https://github.com/thermeng/SciRender, fetched 2026-10-26 (unofficial)
