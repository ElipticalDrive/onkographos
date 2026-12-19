# Interior Volume Tetrahedralization

Also called: dual contouring interior tets, pyramid subdivision tets

## Overview
Interior Volume Tetrahedralization is a mesh generation technique that converts the interior of a discretized grid volume into a tetrahedral mesh by subdividing pyramids around surface edges and connecting inside cubes to adjacent cells [S1, unofficial]. It solves the problem of creating a volumetric representation from scalar field data where the volume interior must be explicitly meshed, rather than just the surface [S1, unofficial]. It differs from standard surface extraction methods like [Marching Cubes](23845-marching-cubes.md) by generating a 3D tetrahedral mesh that fills the space, and from [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by explicitly handling the interior connectivity through cube-center connections rather than just dual vertices [S1, unofficial].

## How it works
The method operates on a regular grid where each cell (cube) has scalar values at its 8 vertices [G]. The goal is to produce a set of vertices and tetrahedra that represent the volume [S1, unofficial].

**Inputs:**
- `s_n`: Scalar field values at grid vertices, shape $(N, 1)$.
- `x_nx3`: Grid vertex positions, shape $(N, 3)$.
- `cube_fx8`: Indices of the 8 vertices for each cube, shape $(M, 8)$.
- `grad_func`: Optional function to compute gradients at zero-crossings [S1, unofficial].

**Outputs:**
- `vertices`: Concatenated array of grid vertices, dual vertices, inside vertices, and cube centers.
- `tets`: Array of tetrahedra indices, shape $(K, 4)$.

**Data Structures:**
- `occ_n`: Boolean mask of negative scalar values (`s_n < 0`).
- `occ_fx8`: Boolean mask of occupancy for each cube vertex, shape $(M, 8)$.
- `inside_cubes`: Boolean mask for cubes where all 8 vertices are inside (`occ_sum == 8`).
- `surf_cubes`: Boolean mask for cubes intersecting the surface (`0 < occ_sum < 8`).
- `vd_idx_map`: Lookup table mapping cube cases and edge indices to dual vertex indices [S1, unofficial].
- `tet_table`, `dir_faces_table`, `edge_dir_table`: Precomputed lookup tables for deterministic tetrahedralization [S1, unofficial].

**Steps:**

1. **Identify Cube Types:**
   Compute occupancy for each cube vertex:
   $$ \text{occ\_fx8} = (\text{s\_n}[\text{cube\_fx8}] < 0). \text{reshape}(M, 8) $$
   Identify surface cubes (intersecting) and inside cubes (fully enclosed):
   $$ \text{occ\_sum} = \sum_{j=0}^{7} \text{occ\_fx8}_{:, j} $$
   $$ \text{surf\_cubes} = (\text{occ\_sum} > 0) \land (\text{occ\_sum} < 8) $$
   $$ \text{inside\_cubes} = (\text{occ\_sum} == 8) $$ [S1, unofficial].

2. **Generate Surface Dual Vertices:**
   For each surface cube, determine the case based on vertex occupancy [S1, unofficial]. Use a dual contouring table (`dmc_table`) to identify which edges intersect the surface [S1, unofficial]. For each intersecting edge, compute a dual vertex position [S1, unofficial]. If `grad_func` is provided, the dual vertex position is computed using linear interpolation of zero-crossings weighted by gradients; otherwise, it is the centroid of zero-crossings on the edges [S1, unofficial].
   $$ \text{vd} = \frac{\sum \beta_i \mathbf{u}_i}{\sum \beta_i} $$
   where $\mathbf{u}_i$ is the interpolated zero-crossing on edge $i$, and $\beta_i$ is a weight derived from the scalar values [S1, unofficial]. Map these dual vertices to global indices using `vd_idx_map` [S1, unofficial].

3. **Create Inside Vertex Mapping:**
   Identify grid vertices that are inside the volume (`occ_n`) [S1, unofficial]. Assign them new mesh vertex indices starting after the existing grid and dual vertices:
   $$ \text{mapping\_inside\_verts}[\text{occ\_n}] = \text{arange}(\text{sum}(\text{occ\_n})) + \text{vertices.shape}[0] $$ [S1, unofficial].

4. **Generate Surface Tetrahedra (Pyramid Subdivision):**
   For each surface cube, identify the edges connecting vertices with different signs [S1, unofficial]. For each such edge, connect the two grid vertices (or one grid vertex and one dual vertex, depending on implementation specifics in [S1, unofficial]) to the dual vertices associated with that edge. The source describes forming pyramids and splitting them into 2 tetrahedra per edge group [S1, unofficial].
   Specifically, for surface edges, form tetrahedra by connecting the dual vertices to the grid vertices or other dual vertices as defined by the `dmc_table` logic, resulting in `tets_surface` [S1, unofficial].

5. **Compute Inside Cube Centers:**
   For each `inside_cubes`, compute the center position:
   $$ \mathbf{c}_k = \frac{1}{8} \sum_{j=0}^{7} \mathbf{x}_{\text{cube\_fx8}[k, j]} $$
   Assign new indices to these centers, starting after the inside vertices [S1, unofficial].

6. **Build Edge-to-Vertex Lookup:**
   Create a lookup table `edge_center_vertex_idx` of shape $(-1, 13)$ [S1, unofficial]. Indices 0-11 correspond to dual vertex indices from `vd_idx_map` for surface cubes [S1, unofficial]. Index 12 corresponds to the inside cube center index [S1, unofficial].

7. **Generate Inside Tetrahedra:**
   Identify shared faces between adjacent inside cubes using direction tables (`dir_faces_table`) [S1, unofficial]. For each pair of adjacent inside cubes, determine the mesh vertex on the shared face using `tet_table` and `cases` [S1, unofficial].
   Construct tetrahedra by connecting the inside cube centers to the vertices on the shared faces [S1, unofficial]. Filter valid tetrahedra where all quad edges are valid (not -1):
   $$ \text{mask} = (\text{quad\_edge} == -1). \text{sum}(-1) == 0 $$
   $$ \text{tets\_inside} = \text{cat}([\text{quad\_edge}, \text{inside\_edge}], -1)[\text{mask}] $$ [S1, unofficial].

8. **Final Assembly:**
   Concatenate all vertex types:
   $$ \text{vertices} = \text{cat}([\text{grid\_vertices}, \text{dual\_vertices}, \text{inside\_vertices}, \text{inside\_cube\_centers}]) $$
   Concatenate all tetrahedra:
   $$ \text{tets} = \text{cat}([\text{tets\_surface}, \text{tets\_inside}]) $$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interior_volume_tetrahedralization(s_n, x_nx3, cube_fx8, dmc_table, tet_table, dir_faces_table, edge_dir_table, adj_pairs, cube_edges, grad_func=None):
    # Initialize vertices with grid vertices
    vertices = x_nx3.clone()

    # 1. Identify cube types
    occ_n = s_n < 0
    occ_fx8 = occ_n[cube_fx8.reshape(-1)].reshape(-1, 8)
    occ_sum = occ_fx8.sum(dim=1)
    surf_cubes = (occ_sum > 0) & (occ_sum < 8)
    inside_cubes = (occ_sum == 8)

    # 2. Generate surface dual vertices
    # [S1, unofficial] Batch by num_vd, use dmc_table to map cases to edges
    # Compute dual vertex positions via linear interpolation of zero-crossings
    # Optionally weighted by gradients if grad_func is provided
    # Map to global indices via vd_idx_map
    # [Comment: Exact batching and interpolation logic from S1 is omitted]
    dual_vertices, vd_idx_map = None, None

    # 3. Create inside vertex mapping
    inside_vert_indices = torch.arange(occ_n.sum()) + vertices.shape[0]
    mapping_inside_verts = torch.full_like(occ_n, -1, dtype=torch.long)
    mapping_inside_verts[occ_n] = inside_vert_indices

    # 4. Generate surface tetrahedra
    # [S1, unofficial] For each grid edge connecting vertices with different signs,
    # connect one grid vertex to 4 mesh vertices corresponding to that edge,
    # then split into 2 tets: tets_surface = torch.cat([faces, inside_verts_idx.unsqueeze(-1)], -1)
    # [Comment: Exact surface tet generation logic from S1 is omitted]
    tets_surface = None

    # 5. Compute inside cube centers
    inside_cubes_center = x_nx3[cube_fx8[inside_cubes].reshape(-1)].reshape(-1, 8, 3).mean(dim=1)
    inside_center_indices = torch.arange(inside_cubes_center.shape[0]) + vertices.shape[0] + inside_vert_indices.shape[0]

    # 6. Build edge-to-vertex lookup
    # [S1, unofficial] Shape (-1, 13). Indices 0-11 from vd_idx_map, index 12 from inside centers
    edge_center_vertex_idx = torch.full((num_edges, 13), -1, dtype=torch.long)
    edge_center_vertex_idx[:, 0:12] = vd_idx_map
    edge_center_vertex_idx[:, 12] = inside_center_indices

    # 7. Generate inside tetrahedra
    # [S1, unofficial] Identify shared faces using dir_faces_table
    shared_faces_4x2 = dir_faces_table[edge_dir].reshape(-1)
    # [S1, unofficial] Use tet_table to find mesh vertex on shared face
    mesh_vertex_on_face = tet_table[cases, shared_faces_4x2]
    # [S1, unofficial] Filter valid tets where quad edges are valid
    # [Comment: Exact quad/inside edge derivation logic from S1 is omitted]
    quad_edge = None
    inside_edge = None
    mask = (quad_edge == -1).sum(dim=1) == 0
    tets_inside = torch.cat([quad_edge, inside_edge], dim=1)[mask]

    # 8. Final assembly
    # [S1, unofficial] Concatenate all vertex types and tetrahedra
    vertices = torch.cat([vertices, inside_vert_indices, inside_cubes_center])
    tets = torch.cat([tets_surface, tets_inside])
    return vertices, tets
```

**Parameters:**
- `tet_table`, `dir_faces_table`, `edge_dir_table`, `adj_pairs`, `cube_edges`: Precomputed lookup tables mapping edge directions, cube cases, and adjacency pairs to mesh vertex indices for deterministic tetrahedralization [S1, unofficial].

**Edge Cases and Pitfalls:**
- Cubes with all vertices on the same side of the isosurface are either fully inside or fully outside; fully outside cubes are ignored [S1, unofficial].

## Subtopics

### Tetrahedral Mesh Generation
This variant focuses on generating a tetrahedral mesh from an existing triangular mesh (cage) rather than a scalar grid [S2]. It is used to create an "effective space" for implicit volume editing [S2].
- **Definition:** The internal space of a cage mesh is regarded as the effective space of the implicit volume [S2].
- **Method:** Calculate a cage mesh that wraps the extracted triangular mesh $S$ by enlarging it by a distance offset in the normal direction [S2]. Use the TetWild algorithm to tetrahedronize the cage mesh to obtain a tetrahedral mesh representation $T$ [S2].
- **Parameters:** Cage offset distance is typically 5% of the averaged distance from the camera position to the object center [S2].
- **Comparison:** Unlike the grid-based method in [S1, unofficial], this method operates on a pre-existing surface mesh and uses an external tetrahedralization library (TetWild) [S2].

## Operating characteristics
Not given in the sources.

## Background
The method originates from techniques for converting grid-based scalar fields into tetrahedral meshes, often used in computer graphics for volume rendering and simulation [S1, unofficial]. The specific implementation details, including the use of dual vertices and pyramid subdivision for surface tets and cube-center connections for interior tets, are described in the context of isosurface extraction comparisons [S1, unofficial]. The variant involving cage mesh tetrahedralization is used in NeRF editing to deform the volume based on surface edits [S2].

## Sources
[S1] RomanKotov/isosurface-extraction-comparison, https://github.com/RomanKotov/isosurface-extraction-comparison, fetched 2026-10-27 (unofficial)
[S2] NeRF-Editing: Geometry Editing of Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01781, fetched 2026-10-26
