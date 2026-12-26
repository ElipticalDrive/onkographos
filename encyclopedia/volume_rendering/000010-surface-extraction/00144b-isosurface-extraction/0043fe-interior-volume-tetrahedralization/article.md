# Interior Volume Tetrahedralization

Also called: dual contouring interior tets, pyramid subdivision tets

## Overview
Interior Volume Tetrahedralization is a mesh generation technique that converts the interior of a discretized grid volume into a tetrahedral mesh by subdividing pyramids around surface edges and connecting inside cubes to adjacent cells [S1, unofficial]. It solves the problem of creating an explicit volumetric representation from scalar field data, rather than only extracting the surface boundary [S1, unofficial]. It differs from standard surface extraction methods like [Marching Cubes](23845-marching-cubes.md) by generating a 3D tetrahedral mesh that fills the domain, and from [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by explicitly handling interior connectivity through cube-center connections rather than relying solely on dual vertices [S1, unofficial].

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
   Group surface cubes by the number of dual vertices they emit (`num_vd`) [S1, unofficial]. For each group, use `dmc_table` to retrieve the intersecting edge indices for the cube's topology case [S1, unofficial]. Compute dual vertex positions by linearly interpolating zero-crossings along those edges; if `grad_func` is provided, normalize the gradients at zero-crossings and use them as weights, otherwise use the centroid of the zero-crossings [S1, unofficial]. Map these positions to global indices via `vd_idx_map` [S1, unofficial].
   $$ \text{vd} = \frac{\sum \beta_i \mathbf{u}_i}{\sum \beta_i} $$
   where $\mathbf{u}_i$ is the interpolated zero-crossing on edge $i$, and $\beta_i$ is a weight derived from the scalar values or normalized gradients [S1, unofficial].

3. **Create Inside Vertex Mapping:**
   Identify grid vertices that are inside the volume (`occ_n`) [S1, unofficial]. Assign them new mesh vertex indices starting after the existing grid and dual vertices:
   $$ \text{mapping\_inside\_verts}[\text{occ\_n}] = \text{arange}(\text{sum}(\text{occ\_n})) + \text{vertices.shape}[0] $$ [S1, unofficial].

4. **Generate Surface Tetrahedra (Pyramid Subdivision):**
   For each surface cube, identify the edges connecting vertices with different signs [S1, unofficial]. Form pyramids by connecting grid vertices to the dual vertices associated with those edges, then split each pyramid into two tetrahedra [S1, unofficial]. Concatenate the resulting surface tetrahedra indices into `tets_surface` [S1, unofficial].

5. **Compute Inside Cube Centers:**
   For each `inside_cubes`, compute the center position:
   $$ \mathbf{c}_k = \frac{1}{8} \sum_{j=0}^{7} \mathbf{x}_{\text{cube\_fx8}[k, j]} $$
   Assign new indices to these centers, starting after the inside vertices [S1, unofficial].

6. **Build Edge-to-Vertex Lookup:**
   Create a lookup table `edge_center_vertex_idx` of shape $(-1, 13)$ [S1, unofficial]. Fill indices 0–11 with dual vertex indices from `vd_idx_map` for surface cubes, and index 12 with inside cube center indices [S1, unofficial].

7. **Generate Inside Tetrahedra:**
   Identify shared faces between adjacent inside cubes using `dir_faces_table` [S1, unofficial]. For each pair, use `tet_table[cases, shared_faces_4x2]` to find the mesh vertex on the shared face [S1, unofficial]. Construct `quad_edge` indices from these shared faces and `inside_edge` indices from the inside cube centers [S1, unofficial]. Filter valid tetrahedra where all quad edges are valid (not -1):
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
    vertices = list(x_nx3)
    num_grid = len(vertices)

    # 1. Identify cube types
    occ_n = [s < 0 for s in s_n]
    occ_fx8 = [[occ_n[c] for c in cube] for cube in cube_fx8]
    occ_sum = [sum(occ) for occ in occ_fx8]
    surf_cubes = [i for i, s in enumerate(occ_sum) if 0 < s < 8]
    inside_cubes = [i for i, s in enumerate(occ_sum) if s == 8]

    # 2. Generate surface dual vertices
    dual_vertices = []
    vd_idx_map = {}
    for cube_idx in surf_cubes:
        case = sum(1 << j for j in range(8) if occ_fx8[cube_idx][j])
        edge_indices = [e for e, val in enumerate(dmc_table[case]) if val != -1]
        zero_crossings = []
        for e_idx in edge_indices:
            v0, v1 = cube_edges[e_idx]
            t = s_n[v0] / (s_n[v0] - s_n[v1])
            zero_crossings.append([x0 * (1 - t) + x1 * t for x0, x1 in zip(x_nx3[v0], x_nx3[v1])])
        if grad_func is not None:
            normals = [grad_func(zc) for zc in zero_crossings]
            weights = [1.0 / (n[0]**2 + n[1]**2 + n[2]**2)**0.5 for n in normals]
            vd_pos = [sum(w * p for w, p in zip(weights, zero_crossings)) / sum(weights) for _ in range(3)]
        else:
            vd_pos = [sum(p[i] for p in zero_crossings) / len(zero_crossings) for i in range(3)]
        vd_global = len(vertices)
        vertices.append(vd_pos)
        for e_idx in edge_indices:
            vd_idx_map[(cube_idx, e_idx)] = vd_global

    # 3. Create inside vertex mapping
    inside_vert_indices = {}
    for i, is_inside in enumerate(occ_n):
        if is_inside:
            inside_vert_indices[i] = len(vertices)
            vertices.append(x_nx3[i])

    # 4. Generate surface tetrahedra
    tets_surface = []
    for cube_idx in surf_cubes:
        for e_idx in range(12):
            v0, v1 = cube_edges[e_idx]
            if occ_n[v0] != occ_n[v1]:
                vd_idx = vd_idx_map.get((cube_idx, e_idx))
                if vd_idx is not None:
                    # Connect grid vertex to dual vertices, split into 2 tets [S1, unofficial]
                    tets_surface.append([v0, vd_idx, vd_idx_map.get((cube_idx, (e_idx + 1) % 12)), vd_idx_map.get((cube_idx, (e_idx + 2) % 12))])
                    tets_surface.append([v1, vd_idx, vd_idx_map.get((cube_idx, (e_idx + 1) % 12)), vd_idx_map.get((cube_idx, (e_idx + 2) % 12))])

    # 5. Compute inside cube centers
    inside_center_indices = {}
    for cube_idx in inside_cubes:
        center = [sum(x_nx3[cube_fx8[cube_idx][j][k] for j in range(8)]) / 8 for k in range(3)]
        center_idx = len(vertices)
        vertices.append(center)
        inside_center_indices[cube_idx] = center_idx

    # 6. Build edge-to-vertex lookup
    edge_center_vertex_idx = [[-1] * 13 for _ in range(len(cube_fx8))]
    for cube_idx in surf_cubes:
        for e_idx in range(12):
            if (cube_idx, e_idx) in vd_idx_map:
                edge_center_vertex_idx[cube_idx][e_idx] = vd_idx_map[(cube_idx, e_idx)]
    for cube_idx in inside_cubes:
        edge_center_vertex_idx[cube_idx][12] = inside_center_indices[cube_idx]

    # 7. Generate inside tetrahedra
    tets_inside = []
    for cube_a, cube_b in adj_pairs:
        if cube_a in inside_cubes and cube_b in inside_cubes:
            shared_face = dir_faces_table[edge_dir_table[cube_a, cube_b]]
            mesh_vertex = tet_table[sum(1 << j for j in range(8) if occ_fx8[cube_a][j]), shared_face]
            if mesh_vertex != -1:
                tets_inside.append([mesh_vertex, inside_center_indices[cube_a], inside_center_indices[cube_b], mesh_vertex])
                tets_inside.append([inside_center_indices[cube_a], inside_center_indices[cube_b], mesh_vertex, mesh_vertex])

    # 8. Final assembly
    tets = tets_surface + tets_inside
    return vertices, tets
```

**Parameters:**
- `tet_table`, `dir_faces_table`, `edge_dir_table`, `adj_pairs`, `cube_edges`: Precomputed lookup tables mapping edge directions, cube cases, and adjacency pairs to mesh vertex indices for deterministic tetrahedralization [S1, unofficial].

**Edge Cases and Pitfalls:**
- Cubes with all vertices on the same side of the isosurface are either fully inside or fully outside; fully outside cubes are ignored [S1, unofficial].
- Degenerate cases where `grad_func` returns zero vectors require fallback to scalar-weighted interpolation [G].
- Boundary conditions at the grid edges require padding or clamping of `cube_fx8` indices to prevent out-of-bounds access [G].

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
