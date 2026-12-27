# Material-Based Mesh Sectioning

Also called: GenerateTriangles, Mesh Splitting by Material

## Overview
Material-Based Mesh Sectioning splits a decoded mesh into separate sections (arrays of triangles) based on the material ID associated with each triangle's vertices [S1, unofficial]. It takes a decoded mesh containing vertex positions, an index buffer, and per-vertex material IDs as input [S1, unofficial]. It outputs an array of mesh sections, where each section contains a list of triangle indices belonging to a specific material ID [S1, unofficial]. The algorithm processes each triangle independently to assign it to a material group [S1, unofficial].

## How it works
**Inputs:** A decoded mesh containing vertex positions, an index buffer, and per-vertex material IDs [S1, unofficial].
**Outputs:** An array of mesh sections, where each section contains a list of triangle indices belonging to a specific material ID [S1, unofficial].

**Data Structures:**
* `MeshSection`: A container with a single field `triangles`, which is a list of 3-tuples storing vertex indices for each triangle [S1, unofficial].
* `sections`: A dynamic array of `MeshSection` objects, indexed directly by material ID [S1, unofficial].

**Steps:**
1. **Decode:** Decode the input mesh using a standard decoding routine [S1, unofficial].
2. **Sanity Check:** If the number of indices is less than 3, return an empty `sections` array [S1, unofficial].
3. **Iterate:** Loop through the index buffer in steps of 3 to process each triangle [S1, unofficial].
4. **Retrieve Vertices:** For the current triangle, get the three vertex indices and retrieve their positions [S1, unofficial]. Add the mesh offset to each vertex's position to transform them into world space [S1, unofficial].
5. **Determine Material ID:** Start with the material ID of Vertex 0 [S1, unofficial]. If Vertex 1 and Vertex 2 have the same material ID, use that ID instead [S1, unofficial].
6. **Resize Sections:** If the `materialID` is greater than or equal to the current size of the `sections` array, resize the array to `materialID + 1`, initializing new elements as empty `MeshSection` objects [S1, unofficial].
7. **Add Triangle:** Append the current triangle's indices to the `MeshSection` at `sections[materialID]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def material_based_mesh_sectioning(input_mesh):
    mesh = GetDecodedMesh(input_mesh)  # [G] Standard decoding routine
    if len(mesh.indices) < 3:
        return []
    sections = []
    mesh_offset = mesh.offset  # [G] Assumed field from decoded mesh
    for i in range(0, len(mesh.indices), 3):
        v0_idx = mesh.indices[i]
        v1_idx = mesh.indices[i + 1]
        v2_idx = mesh.indices[i + 2]
        v0 = mesh.vertices[v0_idx] + mesh_offset
        v1 = mesh.vertices[v1_idx] + mesh_offset
        v2 = mesh.vertices[v2_idx] + mesh_offset
        mat_id_0 = mesh.material_ids[v0_idx]
        mat_id_1 = mesh.material_ids[v1_idx]
        mat_id_2 = mesh.material_ids[v2_idx]
        if mat_id_1 == mat_id_2:
            material_id = mat_id_1
        else:
            material_id = mat_id_0
        if material_id >= len(sections):
            sections.extend([MeshSection()] * (material_id + 1 - len(sections)))
        sections[material_id].triangles.append((v0_idx, v1_idx, v2_idx))
    return sections

class MeshSection:
    def __init__(self):
        self.triangles = []
```

**Edge Cases and Pitfalls:**
* **Mixed Materials:** The rule for determining material ID when vertices have different IDs is specific [S1, unofficial]. If `mat_id_1 != mat_id_2`, it defaults to `mat_id_0` [S1, unofficial].
* **Empty Mesh:** Handling meshes with fewer than 3 indices prevents crashes but results in no output [S1, unofficial].

## Subtopics

### [Material ID Assignment & Caching](13805-material-id-assignment-caching.md)
Maps block material IDs to unique terrain material IDs to enable mesh merging, creating materials on demand and caching results to avoid redundant GPU allocations. It differs from sibling methods by handling material reference disambiguation and caching rather than geometric mesh assembly.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
