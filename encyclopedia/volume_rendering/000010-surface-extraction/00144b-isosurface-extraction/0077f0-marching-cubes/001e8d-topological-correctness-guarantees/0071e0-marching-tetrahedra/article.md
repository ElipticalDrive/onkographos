# Marching Tetrahedra

Also called: Marching Tets, Marching tetras, Tetrahedral Marching, Tetrahedral Marching Cubes, Marching Tetrahdra

## Overview
Marching Tetrahedra (MT) is an isosurface extraction algorithm that resolves the topological ambiguities inherent in Marching Cubes by decomposing each cubic voxel into tetrahedra [S1, unofficial][S3][S19]. Unlike Marching Cubes, which suffers from ambiguous triangulations in specific vertex sign configurations, MT processes each tetrahedron independently, ensuring a manifold mesh without cracks or topological errors [S2][S8, unofficial][S19]. It is chosen when topological correctness and crack-free continuity are prioritized over the lower triangle count of Marching Cubes [S5, unofficial][S19].

## How it works
**Inputs:** A 3D scalar field $V$ defined on a regular grid of voxels, an isovalue $I$, and a voxel decomposition scheme (typically 6 tetrahedra per voxel) [S15, unofficial][S8, unofficial].
**Outputs:** A triangle mesh representing the isosurface $V(x,y,z) = I$ [S13, unofficial].

### Data Structures
1.  **Voxel Grid:** Scalar values $v_{ijk}$ at integer coordinates $(i,j,k)$ [G].
2.  **Tetrahedron Decomposition Table:** A static mapping defining how a cube with 8 vertices (indices 0–7) is split into $N$ tetrahedra [S18, unofficial].
    *   For the standard 6-tetrahedra scheme [S8, unofficial][S10, unofficial][S18, unofficial], the vertices of the 6 tetrahedra are:
        *   $T_1: (0, 7, 3, 2)$
        *   $T_2: (0, 7, 2, 6)$
        *   $T_3: (0, 4, 6, 7)$
        *   $T_4: (0, 6, 1, 2)$
        *   $T_5: (0, 6, 1, 4)$
        *   $T_6: (5, 6, 1, 4)$
        *   *Note: Vertex indices 0–7 correspond to cube corners. Common ordering: 0=(0,0,0), 1=(1,0,0), 2=(1,1,0), 3=(0,1,0), 4=(0,0,1), 5=(1,0,1), 6=(1,1,1), 7=(0,1,1) [S18, unofficial].*
3.  **Edge-Vertex Mapping:** For a tetrahedron with vertices $A,B,C,D$, the 6 edges are:
    *   $E_0: (A,B), E_1: (A,C), E_2: (A,D), E_3: (B,C), E_4: (B,D), E_5: (C,D)$ [S18, unofficial].
4.  **Lookup Table (LUT):** `tetra_tri_table[16][7]` maps the 16 possible vertex sign configurations (4-bit mask) to triangle definitions. Each entry contains up to two triangles, defined by 3 edge indices each, terminated by -1 [S12, unofficial][S23, unofficial].
    *   Example for mask 1 (only vertex 0 inside): `[(0,3,2), (-1,-1,-1), ...]` meaning triangle on edges 0, 3, 2 [S23, unofficial].
5.  **Edge Cache:** A dictionary or hash map `edge_cache` mapping unique edge keys (sorted pair of vertex indices) to computed 3D intersection points [S18, unofficial].

### Algorithm Steps

1.  **Initialize:** Create empty vertex list `vertices`, index list `indices`, and `edge_cache` [S15, unofficial].
2.  **Iterate Voxels:** For each voxel $(i,j,k)$ in the grid [S11, unofficial]:
    a.  **Sample Vertices:** Retrieve scalar values $v_0 \dots v_7$ and positions $p_0 \dots p_7$ for the 8 cube corners [S15, unofficial].
    b.  **Decompose:** Split the cube into 6 tetrahedra using the decomposition table [S15, unofficial].
    c.  **Process Each Tetrahedron:** For each tetrahedron $T$ with vertices $V_0, V_1, V_2, V_3$ and values $val_0 \dots val_3$:
        i.  **Compute Case Index:** Create a 4-bit integer `case_index`. If $val_m < I$, set bit $m$ [S16, unofficial][S18, unofficial].
            $$ \text{case\_index} = \sum_{m=0}^{3} \mathbb{I}(val_m < I) \cdot 2^m $$
        ii. **Lookup Triangulation:** Retrieve triangle definitions from `tetra_tri_table[case_index]` [S18, unofficial].
        iii. **Generate Triangles:** For each triangle definition (up to 2):
            1.  Get the 3 edge indices $(e_a, e_b, e_c)$ from the LUT.
            2.  For each edge index $e \in \{e_a, e_b, e_c\}$:
                *   Identify the two vertex indices $(u, v)$ of the edge from the Edge-Vertex Mapping.
                *   Create a unique key for the edge, e.g., `key = (min(u,v), max(u,v))`.
                *   If `key` is in `edge_cache`, retrieve the intersection point $P$.
                *   Else, compute $P$ using linear interpolation (see Formula below), store $P$ in `edge_cache[key]`, and add $P$ to `vertices`.
            3.  Add the indices of the three points to `indices`.

### Formula: Edge Intersection
For an edge connecting vertex $A$ (value $f_A$) and vertex $B$ (value $f_B$), the intersection point $P$ at isovalue $I$ is:
$$ t = \frac{I - f_A}{f_B - f_A} $$
$$ P = A + t(B - A) $$
*Guard:* If $|f_B - f_A| < \epsilon$ (e.g., $10^{-6}$), $t$ is undefined. In this degenerate case, sources suggest using the midpoint or a small epsilon offset to avoid division by zero [S18, unofficial][S23, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_tetrahedra(grid, dims, isovalue):
    vertices = []
    indices = []
    edge_cache = {} # Key: (v_idx1, v_idx2) sorted tuple -> Point3D
    
    # Standard 6-tetrahedra decomposition for a cube with vertices 0..7
    tetra_defs = [
        [0, 7, 3, 2], [0, 7, 2, 6], [0, 4, 6, 7],
        [0, 6, 1, 2], [0, 6, 1, 4], [5, 6, 1, 4]
    ]
    
    # Edge mapping for a tetrahedron with local vertices 0,1,2,3
    edge_map = [
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3), (2, 3)
    ]
    
    # Lookup table: case_index -> list of triangles, each triangle is list of 3 edge indices
    # Full table has 16 entries [S23, unofficial]
    TETRA_TRI_TABLE = [
        [], # 0
        [(0, 3, 2)], # 1
        [(1, 3, 2)], # 2
        [(0, 3, 1)], # 3
        [(0, 2, 3)], # 4
        [(1, 2, 3)], # 5
        [(0, 1, 3)], # 6
        [(0, 1, 2)], # 7
        [(0, 1, 2)], # 8
        [(0, 1, 3)], # 9
        [(1, 2, 3)], # 10
        [(0, 2, 3)], # 11
        [(0, 3, 1)], # 12
        [(1, 3, 2)], # 13
        [(0, 3, 2)], # 14
        [] # 15
    ]

    for k in range(dims[2] - 1):
        for j in range(dims[1] - 1):
            for i in range(dims[0] - 1):
                cube_vals = [
                    grid[i, j, k], grid[i+1, j, k], grid[i+1, j+1, k], grid[i, j+1, k],
                    grid[i, j, k+1], grid[i+1, j, k+1], grid[i+1, j+1, k+1], grid[i, j+1, k+1]
                ]
                cube_pos = [
                    (i, j, k), (i+1, j, k), (i+1, j+1, k), (i, j+1, k),
                    (i, j, k+1), (i+1, j, k+1), (i+1, j+1, k+1), (i, j+1, k+1)
                ]
                
                for tet in tetra_defs:
                    v_indices = tet
                    v_vals = [cube_vals[idx] for idx in v_indices]
                    v_pos = [cube_pos[idx] for idx in v_indices]
                    
                    case_idx = 0
                    for m in range(4):
                        if v_vals[m] < isovalue:
                            case_idx |= (1 << m)
                            
                    tri_defs = TETRA_TRI_TABLE[case_idx]
                    
                    for tri in tri_defs:
                        tri_points = []
                        for edge_idx in tri:
                            u_local, v_local = edge_map[edge_idx]
                            u_global = v_indices[u_local]
                            v_global = v_indices[v_local]
                            
                            key = tuple(sorted((u_global, v_global)))
                            
                            if key in edge_cache:
                                pt = edge_cache[key]
                            else:
                                val_u = v_vals[u_local]
                                val_v = v_vals[v_local]
                                pos_u = v_pos[u_local]
                                pos_v = v_pos[v_local]
                                
                                denom = val_v - val_u
                                if abs(denom) < 1e-6:
                                    t = 0.5
                                else:
                                    t = (isovalue - val_u) / denom
                                    
                                pt = (pos_u[0] + t*(pos_v[0]-pos_u[0]), 
                                      pos_u[1] + t*(pos_v[1]-pos_u[1]), 
                                      pos_u[2] + t*(pos_v[2]-pos_u[2]))
                                edge_cache[key] = pt
                                
                            vertices.append(pt)
                            tri_points.append(len(vertices) - 1)
                            
                        indices.append(tri_points)

    return vertices, indices
```

### Edge Cases and Pitfalls
*   **Degenerate Edges:** If $f_A = f_B$, the interpolation parameter $t$ is undefined. A small epsilon or midpoint fallback is required [S18, unofficial][S23, unofficial].
*   **Cracks:** If the edge cache is not used, or if adjacent voxels use different diagonal orientations for the shared face, cracks may appear. The 6-tetrahedra scheme shares the main diagonal across adjacent voxels if aligned, preventing this [S19].
*   **Ambiguity:** The 5-tetrahedra decomposition may still exhibit internal ambiguities because the isosurface is created by considering only neighbour data points [S1, unofficial]. The 6-tetrahedra scheme is generally considered unambiguous for linear interpolation [S8, unofficial][S19].

## Subtopics

### Tetrahedralization-based Mesh Extraction
A variant that decouples mesh resolution from Gaussian distribution, enabling fine meshing of restricted scene segments [S26]. It performs tetrahedralization of remaining vertices, classifies tets as inside/outside based on sampled interior points, and extracts separating faces [S26]. It prioritizes smoothness and artifact reduction over raw metric gains, producing topologically clean surfaces that reflect the underlying Gaussian isosurface, unlike methods that erode geometry [S26]. Applied to MipNeRF 360 dataset scenes (e.g., bicycle, bonsai) [S26].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels. Each voxel is processed independently with fewer dependent operations than Marching Cubes, allowing for parallelization [S4, unofficial].
*   **Memory Complexity:** $O(N)$ for the grid and output mesh. An edge cache stores pre-calculated intersection points to ensure shared edges between adjacent tetrahedra yield identical points, preventing cracks [S18, unofficial].
*   **Performance:** Generates more triangles than Marching Cubes (approx. 4x more vertices/triangles for similar detail) [S5, unofficial][S25, unofficial]. This leads to higher computational and memory requirements [S5, unofficial]. Benchmarks show MT can be significantly slower than MC (e.g., 11s vs 3s for equivalent resolution in C# port) [S4, unofficial].
*   **Strengths:** Guarantees manifold, crack-free meshes. Resolves topological ambiguities of Marching Cubes. Applicable to irregular tetrahedral meshes [S2][S9].
*   **Limitations:** Higher triangle count increases rendering and processing cost. Less efficient than MC for simple topologies where MC does not encounter ambiguities.
*   **When to use:** When topological correctness is critical (e.g., medical imaging, simulation boundaries) and cracks are unacceptable. When working with irregular tetrahedral grids [S2][S9].
*   **When not to use:** When performance is paramount and the scalar field is well-behaved (no ambiguous cases). When memory bandwidth is a bottleneck due to higher triangle count.

## Background
Marching Tetrahedra was introduced in 1991 as an extension to Marching Cubes [S19]. It was developed to circumvent the Marching Cubes patent (US 4,710,876, expired 2005) and to solve the topological ambiguity problem present in some Marching Cubes configurations [S3][S19]. The method decomposes each voxel into tetrahedra (typically 6) to simplify the case logic and ensure consistent triangulation [S4, unofficial][S8, unofficial]. It is widely used in scientific visualization, particularly for streamlines on isosurfaces and irregular tetrahedral meshes [S2][S9].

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
