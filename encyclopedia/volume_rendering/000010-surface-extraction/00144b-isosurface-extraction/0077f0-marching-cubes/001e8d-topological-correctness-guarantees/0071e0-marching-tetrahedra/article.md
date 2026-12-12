# Marching Tetrahedra

Also called: Marching Tets, Marching tetras, Tetrahedral Marching, Tetrahedral Marching Cubes

## Overview
Marching Tetrahedra (MT) is an isosurface extraction algorithm that decomposes each cubic voxel into tetrahedra to resolve the topological ambiguities inherent in Marching Cubes [S1, unofficial][S3, S6][S18, unofficial][S19]. By operating on tetrahedral cells where the sign pattern of four vertices uniquely determines the intersection topology, MT eliminates the saddle-point ambiguities and potential cracks found in standard cubic voxel processing [S1, unofficial][S3][S5, unofficial][S6][S18, unofficial][S19][S25, unofficial]. It produces a manifold mesh suitable for topological analysis, though it generates more triangles than Marching Cubes for the same grid resolution [S5, S8, S25, unofficial].

## How it works
**Inputs:** A 3D scalar field $V$ defined on a regular grid of dimensions $N_x \times N_y \times N_z$, an isovalue $I$, and a voxel size (typically unit spacing or physical dimensions) [S15, S18, unofficial].
**Outputs:** A triangle mesh representing the isosurface $V(x,y,z) = I$ [S2][S13, unofficial].

**Data Structures:**
1.  **Grid:** The scalar field values at integer coordinates $(i,j,k)$ [S15, unofficial].
2.  **Decomposition Table:** A static mapping defining how a cube's 8 vertices are grouped into tetrahedra. The standard MT6 scheme uses 6 tetrahedra per cube [S5, S8, S10, S11, S15, S18, unofficial][S19].
    *   Cube vertex indices (0-7) follow the layout:
        *   0: $(0,0,0)$, 1: $(1,0,0)$, 2: $(1,1,0)$, 3: $(0,1,0)$
        *   4: $(0,0,1)$, 5: $(1,0,1)$, 6: $(1,1,1)$, 7: $(0,1,1)$ [S18, unofficial]
    *   The 6 tetrahedra (MT6) are defined by vertex indices:
        1.  $\{0, 7, 3, 2\}$
        2.  $\{0, 7, 2, 6\}$
        3.  $\{0, 4, 6, 7\}$
        4.  $\{0, 6, 1, 2\}$
        5.  $\{0, 6, 1, 4\}$
        6.  $\{5, 6, 1, 4\}$ [S18, unofficial]
        *(Note: Variations exist, e.g., MT5 uses 5 tetrahedra, but MT6 is preferred for shared faces between neighbors [S5, S11, S18, unofficial])*
3.  **Edge-Vertex Mapping:** A table mapping the 6 edges of a tetrahedron to its 4 vertices. For a tetrahedron with vertices $T_0, T_1, T_2, T_3$, the edges are:
    *   $E_0: (T_0, T_1)$
    *   $E_1: (T_0, T_2)$
    *   $E_2: (T_0, T_3)$
    *   $E_3: (T_1, T_2)$
    *   $E_4: (T_1, T_3)$
    *   $E_5: (T_2, T_3)$ [S23, unofficial]
4.  **Triangle Lookup Table:** A table of size 16 (for $2^4$ cases) mapping the 4-bit vertex sign configuration to a list of triangle edge indices. Each entry contains up to two triangles (6 edge indices), terminated by -1 [S8, S23, unofficial].
    *   Example mapping for `tetrahedronTriangles` [S23, unofficial]:
        *   Case 0 (0000): No triangles.
        *   Case 1 (0001): Triangle on edges $(0,3), (0,2)$.
        *   Case 3 (0011): Triangles on edges $(3,0), (2,0)$ and $(2,0), (2,1), (1,3)$ (indices refer to tetrahedron edges).
5.  **Edge Cache:** A dictionary or hash map storing computed intersection points for shared edges to ensure geometric continuity (no cracks) between adjacent tetrahedra and voxels [S8, S18, unofficial]. Keyed by the pair of vertex indices defining the edge [S18, unofficial].

**Steps:**

1.  **Iterate Voxels:** Loop through all voxels $(i,j,k)$ in the grid [S8, unofficial].
2.  **Sample Vertices:** Retrieve the scalar values $v_0, \dots, v_7$ and positions $p_0, \dots, p_7$ for the 8 corners of the current voxel [S15, unofficial].
3.  **Decompose:** Split the voxel into 6 tetrahedra using the decomposition table [S15, unofficial].
4.  **Process Each Tetrahedron:** For each tetrahedron with vertices $T_0, \dots, T_3$ and values $val_0, \dots, val_3$:
    a.  **Compute Case Index:** Create a 4-bit integer `caseIndex` where bit $k$ is set if $val_k > I$ (or $\le I$, depending on convention; consistency is key) [S7, S10, S11, S13, S14, S18, unofficial].
        $$ \text{caseIndex} = \sum_{k=0}^{3} \begin{cases} 2^k & \text{if } val_k > I \\ 0 & \text{otherwise} \end{cases} $$
    b.  **Lookup Triangulation:** Use `caseIndex` to retrieve the list of triangle edge indices from the Triangle Lookup Table. If the list is empty, continue [S12, unofficial].
    c.  **Compute Intersections:** For each edge index $e$ in the triangle definition:
        i.  Identify the two vertex indices $u, v$ of the tetrahedron connected by edge $e$ [S7, unofficial].
        ii. Check if the intersection point for edge $(u,v)$ is already in the Edge Cache.
        iii. If not, compute the intersection point $P$ using linear interpolation:
            $$ t = \frac{I - val_u}{val_v - val_u} $$
            $$ P = p_u + t \cdot (p_v - p_u) $$
            *(Guard against division by zero if $val_u \approx val_v$) [S10, S18, unofficial]*
        iv. Store $P$ in the Edge Cache with key $(\min(u,v), \max(u,v))$ and return the index/pointer to $P$ [S18, unofficial].
    d.  **Generate Triangles:** For each triangle in the lookup result, create a triangle using the cached intersection points of its three edges [S18, unofficial].
5.  **Assemble Mesh:** Collect all generated triangles into a mesh structure [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_tetrahedra(grid, dims, isovalue, voxel_size=1.0):
    # Static data structures
    # tetra_list: 6 tetrahedra per cube, each is a tuple of 4 vertex indices (0-7)
    tetra_list = [
        (0, 7, 3, 2), (0, 7, 2, 6), (0, 4, 6, 7),
        (0, 6, 1, 2), (0, 6, 1, 4), (5, 6, 1, 4)
    ]
    # edge_to_verts: Maps edge index (0-5) to vertex indices (0-3) within a tetrahedron
    edge_to_verts = [
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3), (2, 3)
    ]
    # tri_lookup: Maps case index (0-15) to list of triangles. 
    # Each triangle is a list of 3 edge indices (0-5). Empty list if no intersection.
    # Standard 16-entry table required for implementation [S23, unofficial].
    tri_lookup = [
        [], # 0
        [(0, 3, 2)], # 1
        [(0, 1, 3)], # 2
        [(0, 1, 3), (1, 2, 3)], # 3
        [(1, 2, 0)], # 4
        [(1, 2, 0), (0, 3, 2)], # 5
        [(0, 1, 3), (0, 2, 3)], # 6
        [(1, 2, 3)], # 7
        [(1, 2, 3)], # 8
        [(0, 1, 3), (0, 2, 3)], # 9
        [(0, 1, 3), (1, 2, 3)], # 10
        [(1, 2, 0)], # 11
        [(0, 1, 3), (0, 3, 2)], # 12
        [(0, 1, 3)], # 13
        [(1, 2, 0)], # 14
        [] # 15
    ] 

    edge_cache = {} # Key: (global_vertex_idx_u, global_vertex_idx_v), Value: Point3D
    triangles = []

    # Helper to get global vertex index and position
    def get_global_idx_and_pos(i, j, k, local_v_idx):
        offsets = [
            (0,0,0), (1,0,0), (1,1,0), (0,1,0),
            (0,0,1), (1,0,1), (1,1,1), (0,1,1)
        ]
        gi, gj, gk = offsets[local_v_idx]
        global_idx = (i + gi, j + gj, k + gk)
        pos = (gi * voxel_size, gj * voxel_size, gk * voxel_size)
        return global_idx, pos

    # Vector helpers for valid Python arithmetic
    def vec_sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
    def vec_scale(v, s): return (v[0]*s, v[1]*s, v[2]*s)
    def vec_add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

    # Helper to get cached or computed intersection
    def get_intersection(p0, p1, v0, v1):
        key = (min(p0, p1), max(p0, p1)) # Using global vertex indices as key
        if key in edge_cache:
            return edge_cache[key]
        
        # Linear interpolation
        denom = v1 - v0
        if abs(denom) < 1e-9:
            return None 
        
        t = (isovalue - v0) / denom
        point = vec_add(p0, vec_scale(vec_sub(p1, p0), t))
        edge_cache[key] = point
        return point

    for i in range(dims[0] - 1):
        for j in range(dims[1] - 1):
            for k in range(dims[2] - 1):
                # Sample 8 corners
                corners = []
                values = []
                for v in range(8):
                    g_idx, pos = get_global_idx_and_pos(i, j, k, v)
                    corners.append(pos)
                    # Corrected indexing: use global grid coordinates (i+gi, j+gj, k+gk)
                    gx, gy, gz = g_idx
                    grid_val = grid[gx + gy * dims[0] + gz * dims[0] * dims[1]]
                    values.append(grid_val)

                # Process 6 tetrahedra
                for tet in tetra_list:
                    t0, t1, t2, t3 = tet
                    vals = [values[t0], values[t1], values[t2], values[t3]]
                    pos = [corners[t0], corners[t1], corners[t2], corners[t3]]
                    
                    # Compute case index
                    case_idx = 0
                    for b in range(4):
                        if vals[b] > isovalue:
                            case_idx |= (1 << b)
                    
                    # Lookup triangles
                    tri_edges = tri_lookup[case_idx]
                    if not tri_edges:
                        continue
                    
                    # Generate triangles
                    for tri in tri_edges:
                        pts = []
                        for e_idx in tri:
                            v_u, v_v = edge_to_verts[e_idx]
                            # Map local tetrahedron vertices to global grid vertices
                            g_u, p_u = get_global_idx_and_pos(i, j, k, tet[v_u])
                            g_v, p_v = get_global_idx_and_pos(i, j, k, tet[v_v])
                            val_u = vals[v_u]
                            val_v = vals[v_v]
                            
                            pt = get_intersection(g_u, g_v, val_u, val_v)
                            if pt is None:
                                break
                            pts.append(pt)
                        
                        if len(pts) == 3:
                            triangles.append(pts)

    return triangles
```

## Subtopics

### MT5 (5-Tetrahedra Scheme)
Decomposes the cube into 5 tetrahedra (4 identical corner tetrahedra and one larger centered tetrahedron) [S1, S5, S11, S18, unofficial]. It requires alternating splitting schemes between adjacent cubes to maintain surface continuity because the central tetrahedron does not share faces with neighbors in the same way MT6 does [S5, S21, unofficial]. It generates fewer triangles than MT6 but is more complex to implement for global consistency [S5, unofficial].

### MT6 (6-Tetrahedra Scheme)
The standard decomposition into 6 tetrahedra sharing a common main diagonal (e.g., vertices 0-6) [S5, S8, S10, S11, S15, S18, unofficial][S19]. This scheme ensures that adjacent voxels share the same diagonal on common faces, guaranteeing that edge intersections are computed consistently without cracks [S5, unofficial][S19]. It is preferred for its topological robustness and shared faces between neighbors [S5, S18, unofficial].

### Tetrahedralization-based Mesh Extraction
A variant applied to irregular or non-voxel data (e.g., Gaussian splats or point clouds) where the space is explicitly tetrahedralized [S26]. It classifies tetrahedra as inside/outside based on sampled interior points and extracts the boundary surface [S26]. This decouples mesh resolution from the underlying Gaussian distribution, allowing for finer detail in restricted scene segments [S26].

## Operating characteristics
**Time Complexity:** $O(N)$ where $N$ is the number of voxels. Each voxel is processed independently, but the overhead per voxel is higher than Marching Cubes due to the decomposition into 6 tetrahedra [S4, S5, unofficial].
**Memory Complexity:** $O(N)$ for the grid and output mesh. The edge cache stores computed intersection points for shared edges to ensure geometric continuity [S8, S18, unofficial].
**Performance:** Generates approximately 4 times more triangles than Marching Cubes for the same grid resolution [S25, unofficial]. Computational time is typically 2-4x slower than Marching Cubes on CPU implementations [S4, S5, unofficial].
**Strengths:**
*   **Topological Correctness:** Eliminates the saddle-point ambiguities of Marching Cubes [S1, unofficial][S3, S6][S18, unofficial][S19][S25, unofficial].
*   **Manifold Output:** Guarantees a manifold mesh without cracks or holes, provided the decomposition is consistent (e.g., MT6) [S2][S8, unofficial][S19][S25, unofficial].
*   **Generality:** Applicable to irregular tetrahedral meshes, not just structured grids [S2, S9][S20, unofficial].
**Limitations:**
*   **Performance:** Higher computational cost and memory usage due to more triangles and edge lookups [S4, S5, S25, unofficial].
*   **Ambiguity in MT5:** The 5-tet scheme can still have ambiguities if not handled with alternating schemes [S1, S21, unofficial].

## Background
Marching Tetrahedra was introduced in 1991 as an alternative to Marching Cubes [S19]. It was developed partly to circumvent the Marching Cubes patent (US 4,710,876) and to solve the topological ambiguity problem inherent in the cubic voxel approach [S3, S19]. The algorithm was popularized by researchers such as Doi and Koide, who also extended it to operate natively on tetrahedral meshes [S20, unofficial]. It is widely used in medical imaging and scientific visualization where topological correctness is critical [S2, S9].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S2] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S3] Marching Cubes algorithm, https://en.wikipedia.org/wiki/Marching_cubes, fetched 2026-10-26
[S4] How to speed up marching cubes?, https://stackoverflow.com/questions/868831/how-to-speed-up-marching-cubes, fetched 2026-10-26 (unofficial)
[S5] Two Methods for Iso-Surface Extraction from Volumetric Data and Their Comparison, https://arxiv.org/abs/2201.03446v1, fetched 2026-10-26 (unofficial)
[S6] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S7] Scrawk/Marching-Cubes, https://github.com/Scrawk/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S8] JuliaGeometry/Meshing.jl, https://github.com/JuliaGeometry/Meshing.jl, fetched 2026-10-27 (unofficial)
[S9] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
[S10] andresbejarano/MarchingTetrahedra, https://github.com/andresbejarano/MarchingTetrahedra, fetched 2026-10-27 (unofficial)
[S11] d3x0r/MarchingTetrahedra, https://github.com/d3x0r/MarchingTetrahedra, fetched 2026-10-27 (unofficial)
[S12] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
[S13] dborah123/marching-tetrahedra, https://github.com/dborah123/marching-tetrahedra, fetched 2026-10-27 (unofficial)
[S14] mwrazam/marchingtets-reconstruction, https://github.com/mwrazam/marchingtets-reconstruction, fetched 2026-10-27 (unofficial)
[S15] Torbenhjl/Marching-Tetrahedra-on-CT-headscan, https://github.com/Torbenhjl/Marching-Tetrahedra-on-CT-headscan, fetched 2026-10-27 (unofficial)
[S16] RobertBoettcherSF/Ada-Marching-Tetrahedrons, https://github.com/RobertBoettcherSF/Ada-Marching-Tetrahedrons, fetched 2026-10-27 (unofficial)
[S17] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S18] 2453852330/VoxelHelper, https://github.com/2453852330/VoxelHelper, fetched 2026-10-27 (unofficial)
[S19] Marching tetrahedra - HandWiki, https://handwiki.org/wiki/Marching_tetrahedra, fetched 2026-10-29
[S20] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S21] A Comparison of Fundamental Methods for Iso-surface Extraction, https://doi.org/10.48550/arxiv.2301.01715, fetched 2026-10-29 (unofficial)
[S22] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
[S23] Marching Cubes algorithm, https://github.com/thejasonfisher/marchingCubes/blob/master/MarchingCubes.cs, fetched 2026-10-30 (unofficial)
[S24] 3.4 Pitfalls, https://kev.pulo.com.au/sv3/sv3_1999_assignment1/node15.html, fetched 2026-10-30
[S25] July 2012 – 0 FPS, https://0fps.net/2012/07/, fetched 2026-10-30 (unofficial)
[S26] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
