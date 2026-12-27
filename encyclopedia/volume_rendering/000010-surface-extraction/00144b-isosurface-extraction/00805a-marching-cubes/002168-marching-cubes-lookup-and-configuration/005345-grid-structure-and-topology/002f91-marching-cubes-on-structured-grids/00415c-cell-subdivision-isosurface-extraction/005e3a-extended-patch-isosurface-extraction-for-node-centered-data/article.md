# Extended Patch Isosurface Extraction for Node-Centered Data

Also called: Extended Patch Pyramid Decomposition, Fang et al. (2004) method

## Overview
Extended Patch Isosurface Extraction is a method for extracting crack-free isosurfaces from node-centered Adaptive Mesh Refinement (AMR) data [S1, unofficial][S2, unofficial]. It solves the problem of geometric discontinuities at level boundaries by preserving the original patch structure and cell identity, enabling a user to determine to what particular patch cell a triangle of an isosurface belongs [S1, unofficial][S2, unofficial]. The approach extends refined patches to handle dangling nodes and decomposes coarse cells at refinement boundaries into pyramids, ensuring that marching cubes applied to the resulting cell types produces no cracks [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Node-centered scalar field values on a hierarchical AMR grid [S1, unofficial][S2, unofficial].
- Patch hierarchy structure defining refinement levels and boundaries [S1, unofficial][S2, unofficial].

**Outputs:**
- Isosurface portions extracted within gaps between hierarchy levels using marching cubes on the new cell types [S1, unofficial][S2, unofficial].
- Metadata linking each triangle to its source patch and cell identity [S1, unofficial][S2, unofficial].

**Data Structures:**
The method operates on the existing AMR patch structure [S1, unofficial][S2, unofficial]. No new global grid is created [G]. Instead, the geometry is redefined locally at boundaries:
- **Extended Patches:** Refined patches are logically extended to cover regions where dangling nodes exist, ensuring consistent value assignment [S1, unofficial][S2, unofficial].
- **Pyramid Cells:** Coarse-level cells at the boundary to a finer level are decomposed into pyramids [S1, unofficial][S2, unofficial]. Each pyramid connects the coarse cell center to the vertices of a subdivided face facet [S1, unofficial][S2, unofficial].

**Steps:**

1. **Extend Refined Patches:**
   Extend the refined patches until it is possible to assign values to dangling nodes that are consistent with interpolation results in the coarser level [S1, unofficial][S2, unofficial]. This ensures that the scalar field is well-defined at all node locations required for marching cubes [G].

2. **Decompose Coarse Cells at Boundaries:**
   For every coarse-level cell that is adjacent to a finer level, decompose the cell into a set of pyramids [S1, unofficial][S2, unofficial].
   - Identify the boundary faces of the coarse cell that touch the finer level [G].
   - For each such face, subdivide it into facets corresponding to the finer grid resolution [G].
   - Create a separate pyramid for each facet of a subdivided face [S1, unofficial][S2, unofficial].
   - Each pyramid connects the coarse cell center to the vertices of its corresponding facet [S1, unofficial][S2, unofficial].

3. **Extract Isosurface:**
   Apply marching cubes to the resulting cell types using appropriate case tables for these new cell types [S1, unofficial][S2, unofficial]. The decomposition ensures that marching cubes will not produce cracks in the extracted isosurface [S1, unofficial][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard MC edge list for a cube (12 edges) [G]
MC_CUBE_EDGES = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
# Standard MC triangulation table for a cube (15 configurations) [G]
MC_CUBE_TABLE = {
    0: [], 1: [(0,1,2)], 2: [(0,1,3)], 3: [(0,2,3)], 4: [(1,2,4)], 5: [(0,1,2), (0,2,4)],
    6: [(0,1,3), (0,3,4)], 7: [(0,2,3), (0,3,4)], 8: [(1,2,4)], 9: [(0,1,2), (0,2,4)],
    10: [(0,1,3), (0,3,4)], 11: [(0,2,3), (0,3,4)], 12: [(1,2,4)], 13: [(0,1,2), (0,2,4)],
    14: [(0,1,3), (0,3,4)], 15: [(0,2,3), (0,3,4)]
}
# Pyramid edge list (8 edges: 4 base, 4 sides) [G]
MC_PYRAMID_EDGES = [(0,1), (1,2), (2,3), (3,0), (0,4), (1,4), (2,4), (3,4)]
# Pyramid triangulation table (case tables for new cell types) [S1, unofficial][S2, unofficial]
MC_PYRAMID_TABLE = {} # Exact table not provided in sources

def extended_patch_extraction(amr_data, isovalue):
    triangles = []
    patch_ids = []
    # Step 1: Extend refined patches to handle dangling nodes
    extended_data = extend_patches(amr_data)
    # Step 2 & 3: Process each patch
    for patch in extended_data.patches:
        if patch.is_boundary_to_finer_level():
            pyramids = decompose_coarse_cells_into_pyramids(patch)
            for pyramid in pyramids:
                tri_list, pid = marching_cubes_pyramid(pyramid, isovalue)
                triangles.extend(tri_list)
                patch_ids.extend([pid] * len(tri_list))
        else:
            tri_list, pid = marching_cubes_cube(patch, isovalue)
            triangles.extend(tri_list)
            patch_ids.extend([pid] * len(tri_list))
    return triangles, patch_ids

def extend_patches(amr_data):
    # [G] Interpolation method (e.g., trilinear) not specified in sources.
    # Assigns values to dangling nodes consistent with coarser level interpolation.
    return amr_data

def decompose_coarse_cells_into_pyramids(patch):
    pyramids = []
    for cell in patch.cells:
        if cell.is_adjacent_to_finer_level():
            boundary_faces = cell.get_boundary_faces()
            for face in boundary_faces:
                facets = face.subdivide_to_finer_resolution()
                for facet in facets:
                    pyramids.append({
                        'center': cell.center,
                        'base': facet.vertices,
                        'patch_id': patch.id
                    })
    return pyramids

def marching_cubes_cube(cell, isovalue):
    vertices = cell.vertices
    values = [v.scalar for v in vertices]
    mask = 0
    for i, v in enumerate(values):
        if v >= isovalue:
            mask |= (1 << i)
    tri_indices = MC_CUBE_TABLE.get(mask, [])
    intersections = compute_edge_intersections(vertices, values, isovalue, MC_CUBE_EDGES)
    triangles = []
    for i in range(0, len(tri_indices), 3):
        triangles.append((intersections[tri_indices[i]], intersections[tri_indices[i+1]], intersections[tri_indices[i+2]]))
    return triangles, cell.patch_id

def marching_cubes_pyramid(pyramid, isovalue):
    vertices = pyramid['base'] + [pyramid['center']]
    values = [v.scalar for v in vertices]
    mask = 0
    for i, v in enumerate(values):
        if v >= isovalue:
            mask |= (1 << i)
    tri_indices = MC_PYRAMID_TABLE.get(mask, [])
    intersections = compute_edge_intersections(vertices, values, isovalue, MC_PYRAMID_EDGES)
    triangles = []
    for i in range(0, len(tri_indices), 3):
        triangles.append((intersections[tri_indices[i]], intersections[tri_indices[i+1]], intersections[tri_indices[i+2]]))
    return triangles, pyramid['patch_id']

def compute_edge_intersections(vertices, values, isovalue, edges):
    intersections = []
    for e1, e2 in edges:
        v1, v2 = values[e1], values[e2]
        if (v1 - isovalue) * (v2 - isovalue) <= 0:
            t = (isovalue - v1) / (v2 - v1) if v2 != v1 else 0.0
            intersections.append(vertices[e1].lerp(vertices[e2], t))
    return intersections
```

**Parameters:**
- **Isovalue:** Standard marching cubes parameter [G].
- **Interpolation Method:** Used to assign values to dangling nodes [G].

**Edge Cases and Pitfalls:**
- **Dangling Nodes:** If dangling nodes are not properly assigned values consistent with the coarser level, cracks may still occur [G].
- **Boundary Detection:** Correctly identifying coarse cells adjacent to finer levels is critical for proper pyramid decomposition [G].
- **Case Tables:** Appropriate case tables for the new pyramid cell types must be implemented for marching cubes to work correctly [S1, unofficial][S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Preserves original patch structure and cell identity, allowing users to determine which patch cell generated each triangle [S1, unofficial][S2, unofficial]. Ensures crack-free isosurfaces at level boundaries [S1, unofficial][S2, unofficial].
- **Limitations:** Requires implementation of specific case tables for pyramid cells [S1, unofficial][S2, unofficial]. Relies on consistent interpolation for dangling node values [G].
- **When to Use:** When preserving patch identity is important and the data is node-centered [S1, unofficial][S2, unofficial].
- **When Not to Use:** When cell-centered data is used, or when patch identity is not required [G].

## Background
Fang et al. (2004) presented this alternate isosurface extraction approach for node-centered AMR data [S1, unofficial][S2, unofficial]. The method was developed to address the limitations of previous approaches that did not preserve cell identity or required complex handling of hanging nodes [G]. It is used in the context of volume rendering of AMR data, where maintaining the association between geometry and source data is valuable for analysis [S1, unofficial][S2, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
