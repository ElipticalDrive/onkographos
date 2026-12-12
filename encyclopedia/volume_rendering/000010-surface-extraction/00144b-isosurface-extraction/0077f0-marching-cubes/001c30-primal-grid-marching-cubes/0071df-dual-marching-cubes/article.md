# Dual Marching Cubes

Also called: Dual MC, Nielson 2004 Dual MC, Nielson's Dual Marching Cubes, Primal Contouring of Dual Grids, Regular Octree Dual Vertex Placement

## Overview
Dual Marching Cubes (DMC) extracts a topological manifold isosurface from a scalar volume grid by constructing a mesh on a grid dual to the primal sampling grid [S11, unofficial][S9]. It solves the connectivity and non-manifold defects of standard Marching Cubes by replacing triangulated surface patches with single vertices and connecting them into quadrilaterals [S2, S10, unofficial]. Unlike standard MC, which outputs a primitive soup of triangles, DMC produces a connected quadrilateral mesh with full 1-ring connectivity, enabling smoothing and subdivision [S2, S8, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D scalar field $F$ defined on a regular grid of lattice points $(x_i, y_j, z_k)$ [S10, unofficial]. Optionally, gradient information (Hermite data) is available [S1, S7, unofficial].
- **Output:** A triangle mesh (quadrilaterals split into two triangles) representing the isosurface at a specified `isovalue` [S1, S6, unofficial].

**Data Structures:**
1.  **Dual Grid:** A grid topologically dual to the primal grid [S11, unofficial][S9]. For a primal grid of size $X \times Y \times Z$, the dual grid has dimensions $(X-1) \times (Y-1) \times (Z-1)$ [S11, unofficial]. Each dual cell corresponds to a primal voxel [S11, unofficial].
2.  **Dual Vertices:** One vertex is placed per dual cell (or per surface patch within a cell) [S2, S5, unofficial].
3.  **Lookup Table:** A table of 256 entries (derived from 23 canonical configurations) mapping an 8-bit key (based on vertex signs relative to isovalue) to the set of intersected edges and the resulting dual vertex positions [S3, S6, unofficial].

**Steps:**

1.  **Grid Construction:**
    If using an adaptive octree, construct the tree. Top-down construction checks corner values; bottom-up construction is preferred to detect small features missed by corner checks [S8, unofficial]. Subdivide cells if the error $E$ exceeds a tolerance $\epsilon$ [S9].
    [G] For a regular grid, simply define the bounding box and grid dimensions.

2.  **Classification:**
    For each primal voxel (or dual cell), identify the scalar values at its 8 corners [S11, unofficial]. Construct an 8-bit key $K$ where the $i$-th bit is 1 if $F_i \ge \text{isovalue}$, else 0 [S3, unofficial].

3.  **Dual Vertex Placement:**
    For each intersected lattice edge (where endpoints have different signs), associate it with the four primal cells sharing that edge [S2, unofficial].
    -   **Without Normals:** Place the dual vertex at the centroid of the intersection points of the isosurface with the edges of the patch [S5, unofficial].
    -   **With Normals (QEF):** Solve a Quadratic Error Function (QEF) minimization to place the vertex [S5, unofficial][S9]. The QEF is:
        $$ E(w, x, y, z) = \sum_i \frac{(w - T_i(x, y, z))^2}{1 + |\nabla f(x_i, y_i, z_i)|^2} $$
        where $T_i$ is the tangent plane at sample point $i$ [S9].
        [G] In practice, this is often solved via Singular Value Decomposition (SVD) of an overdetermined linear system $A\mathbf{x} = \mathbf{b}$ [S1, unofficial]. The matrix $A$ (size $11 \times 4$) includes 8 rows for corner gradients and 3 rows for regularization (diagonal `nominal_weight`) [S1, unofficial]. The vector $\mathbf{b}$ contains dot products of gradients and offsets [S1, unofficial].

4.  **Connectivity (Quad Formation):**
    For each lattice edge intersecting the isosurface, retrieve the four dual vertices corresponding to the four adjacent cells [S2, unofficial]. Connect these four vertices to form two triangles (a quadrilateral) [S3, unofficial].

5.  **Ambiguity Resolution:**
    Handle ambiguous configurations (2B or 3B) where a cell shares an ambiguous face with another cell of the same type. In these cases, return an alternative edge configuration to prevent non-manifold edges [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_marching_cubes(grid, isovalue, use_normals=False):
    """
    grid: 3D array of scalar values (X, Y, Z)
    isovalue: float threshold
    use_normals: bool, if True use QEF for vertex placement
    """
    X, Y, Z = grid.shape
    dx, dy, dz = X - 1, Y - 1, Z - 1
    dual_vertices = {}  # (x, y, z) -> vertex_position
    
    # Standard MC edge table: maps corner indices to edge indices (0-11)
    # and edge indices to corner pairs. Simplified for DMC:
    # We only need to know which edges intersect based on the 8-bit key.
    # For brevity, assume `get_intersected_edges(key)` returns a list of edge indices.
    # Each edge index corresponds to a specific pair of corner indices.
    edge_corners = [
        (0,1), (2,3), (4,5), (6,7),  # x-edges
        (0,2), (1,3), (4,6), (5,7),  # y-edges
        (0,4), (1,5), (2,6), (3,7)   # z-edges
    ]
    
    # Step 1: Classify cells and place vertices
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                corners = [
                    grid[x, y, z], grid[x+1, y, z], grid[x, y+1, z], grid[x+1, y+1, z],
                    grid[x, y, z+1], grid[x+1, y, z+1], grid[x, y+1, z+1], grid[x+1, y+1, z+1]
                ]
                key = 0
                for i in range(8):
                    if corners[i] >= isovalue:
                        key |= (1 << i)
                
                # Get intersected edges for this configuration
                intersected_edges = get_intersected_edges(key)
                if not intersected_edges:
                    continue
                
                points = []
                for edge_idx in intersected_edges:
                    c1, c2 = edge_corners[edge_idx]
                    p1, p2 = corners[c1], corners[c2]
                    denom = p2 - p1
                    t = (isovalue - p1) / denom if abs(denom) > 1e-9 else 0.5
                    
                    # Map corner index to local voxel coordinates (0 or 1)
                    coords = [
                        (0,0,0), (1,0,0), (0,1,0), (1,1,0),
                        (0,0,1), (1,0,1), (0,1,1), (1,1,1)
                    ]
                    ix, iy, iz = coords[c1]
                    jx, jy, jz = coords[c2]
                    hit_x = ix + t * (jx - ix)
                    hit_y = iy + t * (jy - iy)
                    hit_z = iz + t * (jz - iz)
                    points.append((x + hit_x, y + hit_y, z + hit_z))
                
                if points:
                    dual_vertices[(x, y, z)] = (
                        sum(p[0] for p in points) / len(points),
                        sum(p[1] for p in points) / len(points),
                        sum(p[2] for p in points) / len(points)
                    )

    # Step 2: Generate triangles from quads
    triangles = []
    # Iterate over all primal cells to find intersected edges
    # Each intersected edge is shared by 4 dual cells. We collect them.
    edge_to_vertices = {}  # (x, y, z, edge_idx) -> list of dual vertices
    
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                corners = [
                    grid[x, y, z], grid[x+1, y, z], grid[x, y+1, z], grid[x+1, y+1, z],
                    grid[x, y, z+1], grid[x+1, y, z+1], grid[x, y+1, z+1], grid[x+1, y+1, z+1]
                ]
                key = 0
                for i in range(8):
                    if corners[i] >= isovalue:
                        key |= (1 << i)
                
                for edge_idx in get_intersected_edges(key):
                    # Determine the 4 primal cells sharing this edge
                    # Edge indices map to global positions. For simplicity, we assume
                    # a helper `get_shared_cells(x, y, z, edge_idx)` returns the 4 cells.
                    # In a regular grid, this is deterministic.
                    shared_cells = get_shared_cells(x, y, z, edge_idx)
                    verts = []
                    for sx, sy, sz in shared_cells:
                        if (sx, sy, sz) in dual_vertices:
                            verts.append(dual_vertices[(sx, sy, sz)])
                    
                    if len(verts) == 4:
                        # Form quad -> 2 triangles
                        triangles.append((verts[0], verts[1], verts[2]))
                        triangles.append((verts[0], verts[2], verts[3]))
                        
    return triangles

def get_intersected_edges(key):
    # Simplified
    pass

def get_shared_cells(x, y, z, edge_idx):
    # Simplified
    pass
```

**Parameters:**
-   `isovalue`: The scalar threshold. Default 0.0 [S5, S7, unofficial].
-   `config_.tolerance`: Error threshold for octree leaf creation [S1, unofficial].
-   `config_.maximum_depth`: Max recursion depth for octree [S1, unofficial].
-   `config_.nominal_weight`: Weight for QEF regularization [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Boundary Conditions:** The dual grid is smaller than the primal grid. Ensure indices are valid when accessing neighbors [S4, S11, unofficial].
-   **Ambiguous Configurations:** Cells with configurations 2B or 3B sharing an ambiguous face must use alternative edge configurations to avoid non-manifold edges [S3, unofficial].
-   **Sliver Polygons:** Vertices placed via QEF may be very close, creating slivers. Solve by restricting QEF minimization to the cube boundary or using feature isolation [S9].
-   **Feature Vertex Outside Cube:** The QEF solution may lie outside the generating cube. Solve by minimizing over the cube boundary [S9].
-   **Top-Down Octree Failure:** Top-down construction may miss small objects. Use bottom-up construction [S8, unofficial].

## Subtopics

### [Dual Mesh Building](1423-dual-mesh-building.md)
Constructs a quadrilateral mesh by mapping MC polygon vertices to a dual mesh. Solves the problem of generating manifold, watertight meshes with better-shaped elements. Outputs quads by connecting vertex representatives from the four cells sharing an intersected grid edge. Differs from Manifold Dual Marching Cubes by using the asymptotic decider for topological consistency.

### [Parallel Dual Marching Cube](2131-parallel-dual-marching-cube.md)
An intersection-free iso-surface extraction method processing a 3D SDF grid on the GPU (CUDA). Produces triangle or quadrilateral meshes. Implemented as a PyTorch C++ extension.

### [Dual Marching Cubes Vertex Processing](3688-dual-marching-cubes-vertex-processing.md)
Processes a dual cell (8 nodes) to generate mesh vertices and triangles. Handles hierarchical subdivision by recursively resolving child nodes before generating geometry.

### [Dual Methods](8116-dual-methods.md)
A class of algorithms generating surface topology by creating an $(n-1)$-cell for every edge crossing the boundary. Resolves ambiguities by construction, though may produce non-manifold vertices.

### [Dual Marching Cubes with Ambiguity Resolution and Regularization](11165-dual-marching-cubes-with-ambiguity-resolution-and-regulariza.md)
Extends DMC by explicitly resolving topological ambiguities (cases C16 and C19) by checking adjacent cubes and optimizing vertex positions using QEF with gradient normals or linear interpolation.

### Generalized Symmetric Dual Marching Cubes
A method for extracting constant-wind-speed isosurfaces from 3D wind-field data (NetCDF) [S13, unofficial]. Computes case-indices using vectorized 8-bit computation [S13, unofficial]. Uses QEF minimization with Tikhonov regularization for rank-deficient cases [S13, unofficial]. Assembles the dual mesh by finding active primal edges and forming quads split into triangles [S13, unofficial]. Supports QEF and average-point modes for vertex placement [S13, unofficial]. The isovalue is typically a percentile (e.g., 90th) of the wind speed array [S13, unofficial].

### Novel Interpolation for Dual Marching Cubes on Octree Volume Fraction Data
A method for volume fraction data on octrees [S14]. Modifies vertex position computation by approximating octant shapes as spheres rather than cubes [S14]. Avoids artifacts from conventional linear interpolation on non-uniform octrees [S14]. Unlike Dual Contouring, it does not require gradient vectors, making it suitable for X-ray CT volumes where only scalar values are available [S14].

## Operating characteristics
-   **Time Complexity:** Linear in the size of the quadtree/octree for topology creation [S9].
-   **Memory Complexity:** Proportional to the number of dual vertices and triangles [S11, unofficial]. The dual grid is $(X-1) \times (Y-1) \times (Z-1)$ [S11, unofficial].
-   **Performance:** Feature isolation performance on a 3GHz Pentium: 0.1s for simple figures, 2.5s for complex ones [S9].
-   **Strengths:** Produces topological manifold surfaces naturally [S2, unofficial]. Adapts to features of the distance function, keeping polygon count constant for thin features where MC/DC increase dramatically [S9]. Eliminates poorly shaped triangles common in MC [S10, unofficial].
-   **Limitations:** May produce non-manifold edges in ambiguous configurations if not resolved [S3, unofficial]. The resulting mesh ends half a cell short of the grid boundary [S5, unofficial]. 1-voxel size holes may appear at specific grid locations (fixed in some implementations) [S8, unofficial].
-   **When to Use:** When manifold connectivity is required for smoothing/subdivision, or when extracting thin features from adaptive grids [S9].
-   **When Not to Use:** When true distance field assumptions are broken (e.g., 8-bit constrained fields prevent simplification beyond 2 cells) [S8, unofficial].

## Background
Dual Marching Cubes was introduced by Gregory Nielson in 2004 [S2, S10, unofficial]. It unifies Marching Cubes surface fragments into polygonal patches, replacing each patch with a vertex and each patch vertex with a quadrilateral face [S2, unofficial]. It is used in volume visualization, procedural terrain modeling, and medical imaging [S2, S10, unofficial]. Implementations exist in Godot Voxel plugin, Ogre3D, and various research repositories [S8, S10, unofficial].

## Sources
[S1] planaria/dmc, https://github.com/planaria/dmc, fetched 2026-10-26 (unofficial)
[S2] Generating Smooth High-Quality Isosurfaces for Interactive Modeling and Visualization of Complex Terrains, https://doi.org/10.2312/pe/vmv/vmv12/079-086, fetched 2026-10-26 (unofficial)
[S3] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
[S4] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S5] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S6] chrisj/dual-marching-cubes, https://github.com/chrisj/dual-marching-cubes, fetched 2026-10-27 (unofficial)
[S7] 2453852330/VoxelHelper, https://github.com/2453852330/VoxelHelper, fetched 2026-10-27 (unofficial)
[S8] Implement Support for Dual Marching Cubes, https://github.com/Zylann/godot_voxel/issues/15, fetched 2026-10-28 (unofficial)
[S9] PDF Dual Marching Cubes: Primal Contouring of Dual Grids, https://static.aminer.org/pdf/PDF/000/788/300/dual_marching_cubes_primal_contouring_of_dual_grids.pdf, fetched 2026-10-29
[S10] PDF Dual Marching Cubes - ResearchGate, https://www.researchgate.net/profile/Gregory-Nielson-2/publication/4112407_Dual_Marching_Cubes/links/55ac374e08ae481aa7ff4def/Dual-Marching-Cubes.pdf, fetched 2026-10-30 (unofficial)
[S11] Twinklebear/webgpu-isosurface-raycaster, https://github.com/Twinklebear/webgpu-isosurface-raycaster, fetched 2026-10-29 (unofficial)
[S12] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S13] Implement GSDMC wind-speed isosurface extraction from 3D NetCDF wind-field data, https://github.com/maroone718/GSDMC-WindField-Iso/pull/1, fetched 2026-10-27 (unofficial)
[S14] A novel interpolation scheme for dual marching cubes on octree volume fraction data, https://doi.org/10.1016/j.cag.2017.05.021, fetched 2026-10-27
