# Material-Based Mesh Sectioning

Also called: GenerateTriangles, Mesh Splitting by Material

## Overview
Material-Based Mesh Sectioning splits a decoded mesh into separate sections (arrays of triangles) based on the material ID associated with each triangle's vertices [S1, unofficial]. It builds on [Mesh Assembly and Data Structure](6268-mesh-assembly-and-data-structure.md) by routing geometry into distinct buffers based on material properties.

## How it works
**Inputs:** A decoded mesh object containing vertex positions, vertex material IDs, an index buffer, and a mesh offset [S1, unofficial].
**Outputs:** An array of mesh sections, where each section contains triangles belonging to a specific material ID [S1, unofficial].

**Data Structures:**
* `Vertex`: Contains a position vector and a material ID integer [S1, unofficial].
* `Triangle`: A tuple of three vertices [S1, unofficial].
* `MeshSections`: An array of lists of triangles, indexed directly by material ID [S1, unofficial].

**Steps:**
1. Decode the input mesh using `GetDecodedMesh` to obtain raw vertex and index data [S1, unofficial].
2. Perform a sanity check: if the number of indices is less than 3, return an empty mesh sections array [S1, unofficial].
3. Iterate through the decoded mesh indices in steps of 3 to process each triangle [S1, unofficial].
4. Retrieve the three vertices for the current triangle using the indices and add the mesh offset to each vertex's position [S1, unofficial].
5. Determine the material ID for the triangle by starting with Vertex 0's material ID, and using Vertex 1's material ID if Vertex 1 and Vertex 2 share the same ID [S1, unofficial].
6. Ensure the mesh sections array is large enough to hold the material ID by resizing it to `materialID + 1` with zeroed elements if `materialID` is greater than or equal to the current number of sections [S1, unofficial].
7. Add the triangle to the section corresponding to its material ID [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def material_based_mesh_sectioning(decoded_mesh):
    vertices = decoded_mesh.vertices
    indices = decoded_mesh.indices
    mesh_offset = decoded_mesh.offset
    if len(indices) < 3:
        return []
    sections = []
    for i in range(0, len(indices), 3):
        idx0, idx1, idx2 = indices[i], indices[i + 1], indices[i + 2]
        v0 = vertices[idx0].pos + mesh_offset
        v1 = vertices[idx1].pos + mesh_offset
        v2 = vertices[idx2].pos + mesh_offset
        mat_id_0 = vertices[idx0].material_id
        mat_id_1 = vertices[idx1].material_id
        mat_id_2 = vertices[idx2].material_id
        if mat_id_1 == mat_id_2:
            material_id = mat_id_1
        else:
            material_id = mat_id_0
        if material_id >= len(sections):
            sections += [None] * (material_id + 1 - len(sections))
        if sections[material_id] is None:
            sections[material_id] = []
        sections[material_id].append((v0, v1, v2))
    return sections
```

**Edge Cases and Pitfalls:**
* The material ID assignment rule prioritizes Vertex 0 unless Vertices 1 and 2 match, which may assign a material to a triangle spanning multiple materials [S1, unofficial].
* Not given in the sources.

## Subtopics

### [Material ID Assignment & Caching](13805-material-id-assignment-caching.md)
This method maps block material IDs to unique terrain material IDs to enable mesh merging, creating materials on demand and caching results to avoid redundant GPU allocations. It differs from sibling methods by handling material reference disambiguation and caching rather than geometric mesh assembly.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
