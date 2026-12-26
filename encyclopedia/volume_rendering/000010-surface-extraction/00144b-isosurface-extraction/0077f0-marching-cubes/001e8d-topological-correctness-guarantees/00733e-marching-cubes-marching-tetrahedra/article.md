# Marching Cubes / Marching Tetrahedra

Also called: Marching Tetrahedra

## Overview
Marching Tetrahedra (MT) is an isosurface extraction algorithm that resolves topological ambiguities inherent in the Marching Cubes (MC) method by decomposing each voxel into tetrahedra [S1]. Unlike MC, which operates on cubes and requires complex case tables to handle ambiguous edge configurations, MT relies on the unambiguous topology of tetrahedral cells to avoid these issues [S1]. The resulting mesh is always self-intersection-free and manifold [S2]. It is chosen when topological correctness is critical or when avoiding patent-encumbered MC logic is desired, though it incurs higher memory overhead and potential geometric artifacts due to tetrahedral orientation choices [S1].

## How it works
**Inputs:** A 3D scalar field defined on a regular grid of vertices $V$, and an isovalue $s_{iso}$ [G].
**Outputs:** A triangle mesh representing the isosurface $s(x) = s_{iso}$ [G].

**Data Structures:**
1.  **Grid:** A 3D array of scalar values $s(x_i)$ at integer coordinates [G].
2.  **Tetrahedron Set:** Each voxel (cube) is decomposed into 6 tetrahedra [S1]. The decomposition shares a single main diagonal for all tetrahedra within a cube [S1].
3.  **Edge Set:** Each tetrahedron has 6 edges [G]. Across the 6 tetrahedra in a cube, there are 19 unique edges: 12 original cube edges, 6 face diagonals, and 1 main cube diagonal [S1].
4.  **Lookup Table:** A table mapping the 16 possible sign configurations of a tetrahedron's vertices to a set of triangle indices [G].

**Steps:**
1.  **Decomposition:** For each voxel in the grid, split it into 6 tetrahedra [S1]. The standard decomposition cuts the cube in half three times, diagonally through opposing faces, such that all 6 tetrahedra share one main diagonal of the cube [S1].
2.  **Edge Intersection:** For each tetrahedron, determine which edges intersect the isosurface [S1]. An edge between vertices $x_a$ and $x_b$ with scalar values $s(x_a)$ and $s(x_b)$ intersects the isosurface if $(s(x_a) - s_{iso})$ and $(s(x_b) - s_{iso})$ have opposite signs [G].
3.  **Linear Interpolation:** Calculate the intersection point $u_e$ on the edge using linear interpolation [S2]:
    $$
    u_e = \frac{x_a \cdot s(x_b) - x_b \cdot s(x_a)}{s(x_b) - s(x_a)}
    $$
    Note: This formula has a singularity when $s(x_a) = s(x_b)$, but this condition is never evaluated during extraction because it implies no sign change (no intersection) [S2].
4.  **Configuration Lookup:** Determine the configuration of the tetrahedron based on the signs of its 4 vertices relative to $s_{iso}$ [G]. There are $2^4 = 16$ configurations [G].
5.  **Triangle Generation:** Map the configuration to a precomputed list of triangle vertex indices [S1]. The configurations fall into three classes: no intersection (0 triangles), intersection in one triangle (1 triangle), and intersection in two adjacent triangles (2 triangles) [S1].
6.  **Mesh Assembly:** Collect all generated triangles [S1]. Adjacent cubes share edges, including the face diagonals and the main diagonal, ensuring continuity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_tetrahedra(grid, isovalue):
    """
    grid: 3D numpy array or list of lists of lists of scalar values.
    isovalue: float, the threshold for surface extraction.
    Returns: list of triangles, where each triangle is a tuple of 3 3D coordinates.
    """
    triangles = []
    nx, ny, nz = grid.shape
    
    # Standard tetrahedral decomposition of a cube (vertices 0-7)
    # Sharing main diagonal 0-7 to ensure consistent edge sharing across voxels [S1]
    tets = [
        [0, 1, 2, 5], [0, 2, 6, 5], [0, 2, 3, 6],
        [0, 3, 7, 6], [0, 3, 1, 7], [0, 1, 5, 7]
    ]
    # Edge definitions for a tetrahedron (local indices 0-5)
    # 0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3)
    tet_edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    
    # Standard MT lookup table: config (0-15) -> list of triangles (each triangle is tuple of 3 edge indices)
    # Configurations map directly to the edges cut by the isosurface [G]
    mt_table = [
        [], [], [], [], [], [], [], [],
        [], [], [], [], [], [], [], []
    ]
    mt_table[1] = [(0, 1, 2)]
    mt_table[2] = [(0, 3, 4)]
    mt_table[3] = [(0, 1, 2), (1, 2, 3)]
    mt_table[4] = [(1, 3, 5)]
    mt_table[5] = [(0, 1, 3), (1, 3, 5)]
    mt_table[6] = [(0, 2, 3), (2, 3, 5)]
    mt_table[7] = [(0, 2, 4), (2, 4, 5)]
    mt_table[8] = [(0, 2, 4), (2, 4, 5)]
    mt_table[9] = [(0, 2, 3), (2, 3, 5)]
    mt_table[10] = [(0, 1, 3), (1, 3, 5)]
    mt_table[11] = [(1, 3, 5)]
    mt_table[12] = [(0, 1, 2), (1, 2, 3)]
    mt_table[13] = [(0, 3, 4)]
    mt_table[14] = [(0, 1, 2)]
    
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # Get scalar values for the 8 cube vertices
                vals = [
                    grid[x, y, z], grid[x+1, y, z], grid[x, y+1, z], grid[x+1, y+1, z],
                    grid[x, y, z+1], grid[x+1, y, z+1], grid[x, y+1, z+1], grid[x+1, y+1, z+1]
                ]
                # Compute 3D coordinates for the 8 vertices
                coords = [
                    (x, y, z), (x+1, y, z), (x, y+1, z), (x+1, y+1, z),
                    (x, y, z+1), (x+1, y, z+1), (x, y+1, z+1), (x+1, y+1, z+1)
                ]

                for tet in tets:
                    # Get local vertex values and coordinates
                    t_vals = [vals[v] for v in tet]
                    t_coords = [coords[v] for v in tet]

                    # Determine configuration (0-15) based on signs relative to isovalue
                    config = 0
                    for i, v in enumerate(t_vals):
                        if v > isovalue:
                            config |= (1 << i)
                    
                    # Find intersected edges and compute points
                    intersected_points = []
                    for e_idx, (v1, v2) in enumerate(tet_edges):
                        s1, s2 = t_vals[v1], t_vals[v2]
                        if (s1 - isovalue) * (s2 - isovalue) < 0:
                            # Linear interpolation to find intersection point [S2]
                            t = (isovalue - s1) / (s2 - s1)
                            p1, p2 = t_coords[v1], t_coords[v2]
                            intersection = (p1[0] + t*(p2[0]-p1[0]),
                                            p1[1] + t*(p2[1]-p1[1]),
                                            p1[2] + t*(p2[2]-p1[2]))
                            intersected_points.append(intersection)

                    # Map configuration to triangles using edge indices
                    for tri_edges in mt_table[config]:
                        triangles.append((intersected_points[tri_edges[0]],
                                          intersected_points[tri_edges[1]],
                                          intersected_points[tri_edges[2]]))
                            
    return triangles
```

**Parameters:**
*   **Isovalue:** The scalar threshold. Typical values depend on the data (e.g., 0.5 for normalized [0,1] data) [G].
*   **Tetrahedral Orientation:** The choice of which main diagonal to use for the cube decomposition [S1]. This choice is global or per-cube and affects the appearance of "bumps" [S1].

**Edge Cases and Pitfalls:**
*   **Singularity:** The interpolation formula is undefined when $s(x_a) = s(x_b)$, but this case corresponds to no sign change and thus no intersection, so it is not evaluated [S2].
*   **Artificial Bumps:** The tessellation requires a choice of tetrahedral orientation, which can introduce artificial bumps in the isosurface due to interpolation along face diagonals [S1].
*   **Memory Overhead:** Sharing edges on all faces of the cube (including diagonals) complicates the algorithm and increases memory requirements, as only one intersection (on the main diagonal) cannot be shared with an adjacent cube [S1].
*   **Sliver Triangles:** Like MC, MT vertices are restricted to grid edges, which can create poor-quality sliver triangles when the isosurface passes near a vertex [S2].

## Subtopics

### [Cage-Building Algorithm](23033-cage-building-algorithm.md)
The Cage-Building Algorithm is an automated pipeline that generates a simple, tight, and artifact-free deformation cage enclosing a 3D Gaussian Splatting (3DGS) scene. It solves the problem of creating a suitable proxy mesh for cage-based deformation by converting the scene into depth maps, reconstructing a solid voxel grid via Truncated Signed Distance Field (TSDF) integration, and simplifying it with a two-stage decimation process that enforces non-negative Mean Value Coordinates (MVCs). Unlike methods that treat the 3DGS scene directly as an opacity field, this approach extracts underlying geometry through a standardized render-reconstruct-simplify pipeline, making it robust against low-opacity floaters and applicable to both standard and non-volumetric 3DGS variants.

### TSDF-based Surface Extraction
This variant aggregates extracted depths using the Truncated Signed Distance Function (TSDF) algorithm before applying the Marching Cubes meshing algorithm to generate the final mesh [S3]. The TSDF implementation is typically based on Open3D, as used in 2DGS and GOF for fair comparison [S3]. This method enhances geometric consistency and smooths out noise and errors from individual depth profiles [S3].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels [G]. Each voxel is processed independently into 6 tetrahedra.
*   **Memory Complexity:** Higher than Marching Cubes due to the need to store 19 edges per cube and the complexity of sharing edges on all faces of the cube, which increases memory requirements considerably [S1].
*   **Performance:** Computes up to 19 edge intersections per cube compared to 12 in MC, providing slightly better sampling resolution [S1]. However, the additional complexity and memory requirements can offset this benefit [S1].
*   **Strengths:**
    *   Resolves topological ambiguities of MC, though tetrahedral orientation may introduce geometric artifacts ("bumps") [S1].
    *   Produces a manifold, self-intersection-free mesh [S2].
    *   Historically offered a patent-free alternative to MC [S1].
*   **Limitations:**
    *   Tessellation orientation can cause artificial "bumps" [S1].
    *   Vertices are restricted to grid edges, preventing sharp feature fitting and causing sliver triangles [S2].
    *   Higher memory usage due to edge sharing complexity [S1].
*   **When to Use:** When topological correctness is paramount, or when avoiding MC's ambiguity cases is necessary [G].
*   **When Not to Use:** When memory is constrained, or when the visual artifacts from tetrahedral orientation are unacceptable [G].

## Background
Marching Tetrahedra was originally introduced in 1991 by Akio Doi and Akio Koide in the paper "An Efficient Method of Triangulating Equi-Valued Surfaces by Using Tetrahedral Cells" published in IEICE Transactions of Information and Systems, Vol.E74-D No. 1 [S1]. It was developed as an alternative to the Marching Cubes algorithm, which was protected by a software patent filed in 1985 [S1]. While the MC patent has since expired, MT remains relevant for its topological guarantees and simpler case handling [S1].

## Sources
[S1] Marching tetrahedra, https://en.wikipedia.org/wiki/Marching_tetrahedra, fetched 2026-10-26
[S2] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
[S3] GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views, https://doi.org/10.1007/978-3-031-73024-5_13, fetched 2026-10-29
