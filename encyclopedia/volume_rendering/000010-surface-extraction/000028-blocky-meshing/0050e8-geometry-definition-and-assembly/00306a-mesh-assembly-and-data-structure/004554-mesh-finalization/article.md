# Mesh Finalization
Also called: VTK Mesh Finalization

## Overview
Finalizes a `RenderMesh` by validating data, extrapolating cell data to points, flattening vector buffers, computing cell centers, selecting active scalars/vectors, and computing normals/bounds [S1, unofficial].

## How it works
**Inputs:** A `RenderMesh` structure containing raw vertices, indices, cell connectivity, and optional scalar/vector fields [S1, unofficial].
**Outputs:** A validated `RenderMesh` with contiguous data buffers, computed normals, bounds, and active scalar/vector selections [S1, unofficial].

**Data Structures:**
The `RenderMesh` object contains the following fields [S1, unofficial]:
- `vertices`: `std::vector<float>` (interleaved x,y,z or separate).
- `indices`: `std::vector<uint32_t>`.
- `pointScalars`: `std::vector<float>` per scalar field.
- `cellScalars`: `std::vector<float>` per scalar field.
- `pointVectorsData`: Contiguous buffer for all point vectors.
- `pointVectorOffset`: Offsets into `pointVectorsData` per field.
- `cellVectorsData`: Contiguous buffer for all cell vectors.
- `cellVectorOffset`: Offsets into `cellVectorsData` per field.
- `cellCenters`: `std::vector<Vec3>` (computed).
- `normals`: `std::vector<Vec3>` (computed).
- `bounds`: Axis-aligned bounding box (computed).

**Steps:**
1. **Validation:** Check for empty vertices or indices (unless `POLYDATA` or `renderAsPoints`), and verify all indices are within the vertex count range [S1, unofficial].
2. **Cell-to-Point Data Extrapolation:** Call `mesh_utils::extrapolateCellDataToPoints(mesh)` to transfer cell-centered data to vertex positions [S1, unofficial].
3. **Flatten Point Vectors:** Flatten point vectors into a contiguous buffer `mesh.pointVectorsData` with per-field offsets `mesh.pointVectorOffset`, and set `mesh.pointVectorCount` to the number of vertices [S1, unofficial].
4. **Flatten Cell Vectors:** Flatten cell vectors into a contiguous buffer `mesh.cellVectorsData` with per-field offsets, set `mesh.cellVectorCount` to the number of cells, and record available cell vector names [S1, unofficial].
5. **Compute Cell Centers:** Compute cell centers by averaging the vertex positions of each cell's corners [S1, unofficial].
6. **Select Active Scalars:** If `scalarName` is empty or missing, default to the first point scalar. Validate that the scalar size matches the vertex count; if not, clear scalars. Populate available scalar names sorted alphabetically [S1, unofficial].
7. **Select Active Vectors:** If `vectorName` is empty, default to the first available vector name. Populate available vector names sorted alphabetically [S1, unofficial].
8. **Compute Normals and Bounds:** Compute vertex normals and the axis-aligned bounding box. If normals are empty but vertices exist, assign default normals [S1, unofficial].

**Formulas:**
- Cell center: $C_c = \frac{1}{N_v} \sum_{v \in \text{vertices}(c)} P_v$, where $N_v$ is the number of vertices in cell $c$, and $P_v$ is the position of vertex $v$ [S1, unofficial].

**Parameters:**
- Not given in the sources.

**Edge cases and pitfalls:**
- If `mesh.vertices` is empty, log error and return [S1, unofficial].
- If `mesh.indices` is empty and the mesh is not `POLYDATA` and not `renderAsPoints`, log error and return [S1, unofficial].
- If any index is $\ge$ vertex count, log error, clear indices, and return to prevent GPU out-of-range fetch [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def finalize_mesh(mesh):
    # 1. Validation
    if len(mesh.vertices) == 0:
        print("Error: Empty vertices")
        return False
    
    vertex_count = len(mesh.vertices) // 3
    if len(mesh.indices) == 0 and not mesh.is_polydata and not mesh.render_as_points:
        print("Error: Empty indices for non-polydata/non-point mesh")
        return False
    
    for idx in mesh.indices:
        if idx >= vertex_count:
            print("Error: Index out of range")
            mesh.indices = []
            return False

    # 2. Extrapolate Cell Data to Points
    # Sources do not specify the extrapolation algorithm; typically averages cell values to connected vertices.
    # extrapolate_cell_data_to_points(mesh)

    # 3. Flatten Point Vectors
    mesh.point_vectors_data = []
    mesh.point_vector_offset = {}
    for field_name, field_data in mesh.point_vectors.items():
        mesh.point_vector_offset[field_name] = len(mesh.point_vectors_data)
        mesh.point_vectors_data.extend(field_data)
    mesh.point_vector_count = vertex_count

    # 4. Flatten Cell Vectors
    mesh.cell_vectors_data = []
    mesh.cell_vector_offset = {}
    mesh.cell_vector_names = []
    for field_name, field_data in mesh.cell_vectors.items():
        mesh.cell_vector_offset[field_name] = len(mesh.cell_vectors_data)
        mesh.cell_vectors_data.extend(field_data)
        mesh.cell_vector_names.append(field_name)
    mesh.cell_vector_count = len(mesh.cells)

    # 5. Compute Cell Centers
    mesh.cell_centers = []
    for cell in mesh.cells:
        vertices = [mesh.vertices[v*3:v*3+3] for v in cell]
        center = [sum(v[i] for v in vertices) / len(vertices) for i in range(3)]
        mesh.cell_centers.append(center)

    # 6. Select Active Scalars
    if not mesh.scalar_name or mesh.scalar_name not in mesh.point_scalars:
        if mesh.point_scalars:
            mesh.scalar_name = sorted(mesh.point_scalars.keys())[0]
        else:
            mesh.scalar_name = None
    else:
        if len(mesh.point_scalars[mesh.scalar_name]) != vertex_count:
            mesh.point_scalars = {}
            mesh.scalar_name = None

    # 7. Select Active Vectors
    if not mesh.vector_name:
        all_vectors = {**mesh.point_vectors, **mesh.cell_vectors}
        if all_vectors:
            mesh.vector_name = sorted(all_vectors.keys())[0]
        else:
            mesh.vector_name = None

    # 8. Compute Normals and Bounds
    # Compute bounds
    if mesh.vertices:
        xs = [mesh.vertices[i] for i in range(0, len(mesh.vertices), 3)]
        ys = [mesh.vertices[i] for i in range(1, len(mesh.vertices), 3)]
        zs = [mesh.vertices[i] for i in range(2, len(mesh.vertices), 3)]
        mesh.bounds = {'min': [min(xs), min(ys), min(zs)], 'max': [max(xs), max(ys), max(zs)]}
    
    # Compute normals (fallback if library call not available)
    if not mesh.normals and mesh.vertices:
        mesh.normals = [0.0, 0.0, 1.0] * vertex_count

    return True
```

## Operating characteristics
Not given in the sources.

## Background
Implemented in the SciRender project (thermeng/SciRender) for CFD visualization [S1, unofficial].

## Sources
[S1] thermeng/SciRender, https://github.com/thermeng/SciRender, fetched 2026-10-26 (unofficial)
