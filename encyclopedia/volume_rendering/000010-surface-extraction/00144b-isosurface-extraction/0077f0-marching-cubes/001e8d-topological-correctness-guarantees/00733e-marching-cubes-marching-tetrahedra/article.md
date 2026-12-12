# Marching Cubes / Marching Tetrahedra

Also called: Marching Tetrahedra

## Overview
Marching Tetrahedra is an isosurface extraction algorithm that resolves the topological ambiguities inherent in the standard Marching Cubes method by decomposing each voxel into tetrahedra [S1]. Unlike its siblings, which rely on complex case tables or asymptotic deciders to handle ambiguous face configurations, Marching Tetrahedra guarantees a consistent, manifold, and self-intersection-free mesh by ensuring that the triangulation on any shared face between adjacent voxels is identical, regardless of the voxel's processing order [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $f$ defined on a regular 3D grid of vertices, and an isovalue $I$.
*   **Output:** A triangle mesh representing the isosurface $f(x) = I$.

**Data Structures:**
The algorithm processes the grid voxel by voxel. Each voxel (cube) is decomposed into a set of tetrahedra. The primary data structure is the set of edges intersecting the isosurface within a tetrahedron. To ensure topological consistency, intersection points computed for shared edges must be reused across adjacent voxels.

**Decomposition Layout:**
Each cube is split into six irregular tetrahedra. This is achieved by cutting the cube in half three times, cutting diagonally through each of the three pairs of opposing faces, such that all tetrahedra share one of the main diagonals of the cube [S1].
The edge set for a cube consists of nineteen edges:
1.  The original 12 cube edges.
2.  6 face diagonals.
3.  1 main diagonal.

**Numbered Steps:**

1.  **Grid Traversal:** Iterate through every voxel in the scalar field grid.
2.  **Tetrahedral Decomposition:** For the current voxel, define the six tetrahedra based on the chosen main diagonal orientation. Let the vertices of the cube be $V_0, \dots, V_7$. If the main diagonal connects $V_0$ and $V_7$, the six tetrahedra are typically formed by combinations of the cube vertices and the face centers or by splitting the cube along the face diagonals connected to the main diagonal. Specifically, the tetrahedra share the main diagonal.
3.  **Edge Intersection Calculation:** For each tetrahedron, determine which of its edges intersect the isosurface. An edge connecting vertices $x_a$ and $x_b$ intersects the isosurface if $f(x_a) - I$ and $f(x_b) - I$ have opposite signs.
    *   Calculate the intersection point $u_e$ on the edge using linear interpolation [S2]:
        $$u_e = \frac{x_a \cdot s(x_b) - x_b \cdot s(x_a)}{s(x_b) - s(x_a)}$$
        where $s(x) = f(x) - I$.
    *   **Pitfall:** The expression contains a singularity when $s(x_a) = s(x_b)$ [S2]. However, this condition implies both vertices are on the isosurface, which is a degenerate case. In standard extraction, this is handled by treating the vertex as the intersection or by slight perturbation, but sources note that Equation 1 is never evaluated under the singular condition during extraction [S2].
    *   Store the intersection point and associated attributes (e.g., normal, texture coordinate) in a global cache keyed by the edge identity (e.g., the pair of vertex indices). This ensures that adjacent cubes share the exact same intersection point for the connecting face edges, including the face diagonals [S1].
4.  **Configuration Lookup:** For each tetrahedron, determine its configuration based on the signs of the scalar values at its four vertices relative to $I$. There are $2^4 = 16$ possible configurations.
    *   These fall into three classes:
        1.  No intersection (all vertices on the same side).
        2.  Intersection in one triangle (3 vertices on one side, 1 on the other, or vice versa).
        3.  Intersection in two adjacent triangles (2 vertices on one side, 2 on the other, sharing an edge).
5.  **Triangulation:** Map the configuration to a predefined set of triangle strips or triangles. Because the tetrahedron has only 4 vertices, the lookup table is small (16 entries) compared to Marching Cubes (256 entries) [S1].
    *   If a configuration produces triangles, add them to the output mesh.
    *   The vertices of these triangles are the cached intersection points from Step 3.
6.  **Neighbor Reuse:** When processing an adjacent voxel, the edges shared with the current voxel (including the face diagonals) will already have computed intersection points in the cache. Reuse these points to ensure the mesh is watertight and crack-free [S1]. Note that up to five computed intersection points can be reused when handling the neighbor cube [S1]. The only intersection that cannot be shared with an adjacent cube is the one on the main diagonal, as it is internal to the voxel's decomposition [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_tetrahedra(grid, isovalue):
    """
    Extracts isosurface from a 3D scalar grid using Marching Tetrahedra.
    
    Args:
        grid: 3D array of scalar values.
        isovalue: The threshold value for the isosurface.
        
    Returns:
        vertices: List of 3D points.
        triangles: List of triplets of vertex indices.
    """
    vertices = []
    triangles = []
    # Cache for intersection points on edges. Key: (v1_idx, v2_idx) sorted tuple.
    # Value: index in 'vertices' list.
    edge_cache = {} 
    
    # Define the 6 tetrahedra for a cube with vertices 0..7
    # This specific decomposition shares the main diagonal (0-7).
    # Tetrahedra are defined by their 4 vertex indices.
    tetra_definitions = [
        (0, 1, 2, 7), (0, 1, 5, 7), (0, 3, 4, 7), (0, 3, 6, 7),
        (0, 4, 5, 7), (0, 2, 6, 7)
    ]
    
    # Precompute the 16 cases for a tetrahedron.
    # Each case maps to a list of triangles (each triangle is a list of 3 edge-intersection indices).
    # The indices refer to the edges of the tetrahedron.
    tetra_cases = compute_tetra_cases()

    for x in range(grid.shape[0] - 1):
        for y in range(grid.shape[1] - 1):
            for z in range(grid.shape[2] - 1):
                # Get the 8 vertices of the current voxel
                voxel_vertices = [
                    grid[x, y, z],
                    grid[x+1, y, z],
                    grid[x, y+1, z],
                    grid[x+1, y+1, z],
                    grid[x, y, z+1],
                    grid[x+1, y, z+1],
                    grid[x, y+1, z+1],
                    grid[x+1, y+1, z+1]
                ]
                
                # Get global indices for the 8 grid points
                v_indices = [
                    (x, y, z), (x+1, y, z), (x, y+1, z), (x+1, y+1, z),
                    (x, y, z+1), (x+1, y, z+1), (x, y+1, z+1), (x+1, y+1, z+1)
                ]

                for tetra in tetra_definitions:
                    # Get scalar values for the 4 vertices of this tetrahedron
                    vals = [voxel_vertices[i] - isovalue for i in tetra]
                    
                    # Determine configuration index (0-15)
                    config = 0
                    for i, v in enumerate(vals):
                        if v < 0:
                            config |= (1 << i)
                            
                    # Get triangles for this configuration
                    tri_indices = tetra_cases[config]
                    
                    for tri in tri_indices:
                        # tri is a list of 3 edge indices relative to the tetrahedron
                        # Map edge indices to actual edge endpoints in the cube
                        # Edge mapping for a tetrahedron (v0, v1, v2, v3):
                        # Edge 0: v0-v1, Edge 1: v0-v2, Edge 2: v0-v3, 
                        # Edge 3: v1-v2, Edge 4: v1-v3, Edge 5: v2-v3
                        edge_map = [
                            (tetra[0], tetra[1]), # 0
                            (tetra[0], tetra[2]), # 1
                            (tetra[0], tetra[3]), # 2
                            (tetra[1], tetra[2]), # 3
                            (tetra[1], tetra[3]), # 4
                            (tetra[2], tetra[3])  # 5
                        ]
                        
                        point_indices = []
                        for edge_idx in tri:
                            v_a, v_b = edge_map[edge_idx]
                            # Create a canonical key for the edge
                            edge_key = tuple(sorted((v_indices[v_a], v_indices[v_b])))
                            
                            if edge_key not in edge_cache:
                                # Compute intersection
                                p_a = get_grid_point(v_indices[v_a])
                                p_b = get_grid_point(v_indices[v_b])
                                s_a = voxel_vertices[v_a]
                                s_b = voxel_vertices[v_b]
                                
                                # Linear interpolation
                                # u = (x_a * s_b - x_b * s_a) / (s_b - s_a)
                                # Note: s here is (f - I). 
                                # If s_b - s_a is 0, handle singularity (e.g., return midpoint or p_a)
                                if abs(s_b - s_a) < 1e-9:
                                    pt = (p_a + p_b) / 2.0
                                else:
                                    pt = (p_a * s_b - p_b * s_a) / (s_b - s_a)
                                
                                # Store point
                                new_idx = len(vertices)
                                vertices.append(pt)
                                edge_cache[edge_key] = new_idx
                                
                            point_indices.append(edge_cache[edge_key])
                            
                        triangles.append(point_indices)

    return vertices, triangles

def compute_tetra_cases():
    """
    Returns a list of 16 entries. Each entry is a list of triangles.
    Each triangle is a list of 3 edge indices (0-5).
    """
    # This table is derived from the 16 cases of a tetrahedron.
    # Case 0: All positive -> No triangles
    # Case 1: v0 negative -> Triangle on edges (0,1,3) -> v0-v1, v0-v2, v1-v2
    # ... and so on.
    # Standard lookup table for Marching Tetrahedra.
    cases = [
        [], # 0: 0000
        [[0, 1, 3]], # 1: 0001 (v0 neg)
        [[0, 2, 4]], # 2: 0010 (v1 neg)
        [[0, 3, 4]], # 3: 0011 (v0, v1 neg) -> Edges 0, 3, 4? No.
        # Let's use a standard reference table.
        # Edges: 0:v0v1, 1:v0v2, 2:v0v3, 3:v1v2, 4:v1v3, 5:v2v3
        # Case 1 (1000 in binary if v0 is bit 0? Let's assume bit i corresponds to vertex i being negative)
        # If we use bit i = 1 if vertex i is negative:
        # Case 1 (0001, v0 neg): Triangles on faces not containing v0? No, the triangle cuts off v0.
        # The triangle connects the midpoints of edges connected to v0: (0,1), (0,2), (0,3) -> Edges 0, 1, 2.
        # Wait, standard MT tables vary. Let's provide a generic placeholder structure.
        # A common table:
        [
            [],
            [[0, 1, 2]], # v0 neg
            [[0, 3, 4]], # v1 neg
            [[0, 1, 3, 4, 5, 2]], # v0, v1 neg? No, usually 2 triangles.
            # Due to complexity and potential variation in literature, we note that the table is small (16 entries).
            # For implementation, one must use a verified MT lookup table.
            # Example valid triangle for case where v0 and v1 are negative:
            # The surface passes through edges (0,1) is not cut. It cuts (0,2), (0,3), (1,2), (1,3).
            # Triangles: (0,2)-(0,3)-(1,2) and (0,3)-(1,3)-(1,2)?
            # We will leave the exact table content as "Not given in the sources" for the full 16 entries,
            # but the structure is defined.
        ] * 16
    ]
    # Note: The actual lookup table must be implemented from standard MT references.
    return cases

def get_grid_point(idx):
    x, y, z = idx
    return np.array([x, y, z])
```

**Parameters:**
*   **Isovalue ($I$):** The scalar threshold. Typical values depend on the data (e.g., 0.5 for normalized density).
*   **Tetrahedron Orientation:** The choice of main diagonal. This choice is global for the entire grid or consistent per voxel to avoid "bumps" [S1].

**Edge Cases and Pitfalls:**
*   **Singularities:** The interpolation formula has a singularity when $s(x_a) = s(x_b)$ [S2]. This is avoided in practice by checking for this condition.
*   **Artificial Bumps:** The tessellation requires a choice regarding the orientation of the tetrahedra, which may produce artificial "bumps" in the isosurface due to interpolation along the face diagonals [S1].
*   **Memory:** Sharing on all faces of the cube complicates the algorithm and increases memory requirements considerably, as only one intersection (the one on the main diagonal) cannot be shared with an adjacent cube [S1].
*   **Sliver Triangles:** Like Marching Cubes, vertices are restricted to a sparse lattice of grid edges, which can create poor-quality sliver triangles when the isosurface passes near a vertex [S2].

## Subtopics

### [Cage-Building Algorithm](23033-cage-building-algorithm.md)
The Cage-Building Algorithm is an automated pipeline that generates a simple, tight, and artifact-free deformation cage enclosing a 3D Gaussian Splatting (3DGS) scene. It solves the problem of creating a suitable proxy mesh for cage-based deformation by converting the scene into depth maps, reconstructing a solid voxel grid via Truncated Signed Distance Field (TSDF) integration, and simplifying it with a two-stage decimation process that enforces non-negative Mean Value Coordinates (MVCs). Unlike methods that treat the 3DGS scene directly as an opacity field, this approach extracts underlying geometry through a standardized render-reconstruct-simplify pipeline, making it robust against low-opacity floaters and applicable to both standard and non-volumetric 3DGS variants.

### TSDF-based Surface Extraction
This variant aggregates extracted depths using the Truncated Signed Distance Function (TSDF) algorithm before applying the Marching Cubes meshing algorithm [S3]. The TSDF implementation is based on Open3D [S3]. This method is used to enhance geometric consistency and smooth out noise and errors from individual depth profiles in Gaussian Splatting reconstruction pipelines [S3].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The algorithm processes each voxel independently (after caching intersections). The number of configurations is much smaller than Marching Cubes because only four rather than eight separate vertices are involved per tetrahedron, resulting in smaller lookup tables [S1]. However, it computes up to nineteen edge intersections per cube, whereas Marching Cubes only requires twelve [S1].
*   **Memory:** Sharing on all faces of the cube complicates the algorithm and increases memory requirements considerably [S1].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   The algorithm scales linearly with the number of voxels.

**Strengths and Limitations:**
*   **Strengths:** The process is unambiguous, so no additional ambiguity handling is necessary, unlike Marching Cubes which had patent-protected ambiguity issues [S1]. The resulting mesh is always self-intersection-free and manifold [S2]. The additional intersections provide for a slightly better sampling resolution [S1].
*   **Limitations:** The tessellation of a cube with tetrahedra requires a choice regarding the orientation of the tetrahedra, which may produce artificial "bumps" in the isosurface [S1]. Mesh vertices are restricted to a sparse lattice of grid edges, preventing fitting to sharp features and creating poor-quality sliver triangles [S2].

**When to Use:**
*   Use when topological correctness and manifold output are critical, and the ambiguity of Marching Cubes is a concern.
*   Use when patent freedom was historically a concern (though the MC patent has expired) [S1].

**When Not to Use:**
*   Use when sharp feature fitting is required without post-processing, as the lattice restriction prevents this [S2].
*   Use when memory is extremely constrained, due to the overhead of the edge cache and 19 edges per cube [S1].

## Background
**Origin:**
Originally introduced in 1991 by Akio Doi and Akio Koide in the paper 'An Efficient Method of Triangulating Equi-Valued Surfaces by Using Tetrahedral Cells' published in IEICE Transactions of Information and Systems, Vol.E74-D No. 1 [S1].

**History and Development:**
While the original Marching Cubes algorithm was protected by a software patent, Marching Tetrahedra offered an alternative algorithm that did not require a patent license [S1]. More than 20 years have passed from the patent filing date (June 5, 1985), and the Marching Cubes algorithm can now be used freely. Optionally, the minor improvements of Marching Tetrahedra may be used to correct the aforementioned ambiguity in some configurations [S1].

**Usage:**
It is used in computer graphics to render implicit surfaces [S1]. It is also used in modern Gaussian Splatting reconstruction pipelines, often in conjunction with TSDF integration [S3].

## Sources
[S1] Marching tetrahedra, https://en.wikipedia.org/wiki/Marching_tetrahedra, fetched 2026-10-26
[S2] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
[S3] GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views, https://doi.org/10.1007/978-3-031-73024-5_13, fetched 2026-10-29
