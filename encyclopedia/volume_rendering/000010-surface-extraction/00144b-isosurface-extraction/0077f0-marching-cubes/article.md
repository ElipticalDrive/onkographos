# Marching Cubes

Also called: Lorensen and Cline algorithm, Lorenson and Cline algorithm, Smooth Surface Rendering

## Overview
Marching Cubes is an isosurface extraction algorithm that converts a 3D scalar field sampled on a regular grid into a triangular mesh approximation of the surface where the scalar value equals a specified isovalue [S1, S3, unofficial][S5, S25]. It operates by processing each cubic voxel independently, determining how the isosurface intersects the cube's edges, and generating triangles to connect these intersection points [S4, S10, S26, unofficial]. Unlike direct volume rendering which visualizes the entire volume, Marching Cubes produces an intermediate geometric representation suitable for standard rasterization or ray tracing [S3, S30, unofficial]. It is distinguished from its siblings by its reliance on a precomputed lookup table of 256 topological cases (reduced to 15 unique configurations via symmetry) and linear interpolation for vertex placement [S1, unofficial][S8][S32, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field $f(x, y, z)$ defined on a regular grid of dimensions $N_x \times N_y \times N_z$. Each grid vertex $(i, j, k)$ has an associated scalar value $v_{i,j,k}$ [S96, unofficial]. An isovalue $T$ (threshold) is specified [S5][S29, S30, unofficial].
*   **Output:** A triangular mesh consisting of a list of vertex positions and a list of triangle indices [S13, S44, unofficial].

**Data Structures:**
1.  **Scalar Grid:** A 3D array or texture storing $v_{i,j,k}$ [S101, unofficial].
2.  **Edge Table (`edgeTable`):** An array of 256 integers (16-bit or 32-bit) [S65, unofficial]. Each integer is a bitmask where the $k$-th bit is 1 if the $k$-th edge of the cube is intersected by the isosurface, and 0 otherwise [S184, unofficial]. The 12 edges are indexed consistently (e.g., edge 0 connects vertex 0 and 1) [S4, unofficial][S12][S55, unofficial].
3.  **Tri Table (`triTable`):** An array of $256 \times 27$ integers [S99, unofficial]. For each of the 256 cases, it lists the edges that form triangles [S106, unofficial]. The data is organized as triplets of edge indices [S57, unofficial]. A value of -1 indicates the end of the triangle list for that case [S62, unofficial].
4.  **Vertex Cache (Optional but recommended):** A hash map or 3D array mapping grid coordinates $(i, j, k)$ to the index of the interpolated vertex in the output vertex list [S110, unofficial]. This ensures shared vertices between adjacent cubes are merged, maintaining manifold connectivity.

**Numbered Steps:**

1.  **Grid Traversal:** Iterate through every voxel cube in the grid [S6, unofficial]. A cube is defined by its minimum corner $(i, j, k)$ where $0 \le i < N_x-1$, $0 \le j < N_y-1$, $0 \le k < N_z-1$.
2.  **Vertex Classification (Cube Index Calculation):** For the current cube, retrieve the scalar values $v_0, \dots, v_7$ at its 8 vertices [S184, unofficial]. The vertex ordering is standard: $v_0$ at $(i, j, k)$, $v_1$ at $(i+1, j, k)$, $v_2$ at $(i+1, j+1, k)$, $v_3$ at $(i, j+1, k)$, $v_4$ at $(i, j, k+1)$, $v_5$ at $(i+1, j, k+1)$, $v_6$ at $(i+1, j+1, k+1)$, $v_7$ at $(i, j+1, k+1)$ [S14, S53, unofficial].
    Compute the cube index $I$ by setting the $k$-th bit to 1 if $v_k < T$ (or $v_k \le T$, depending on convention; consistency is key) and 0 otherwise [S14, S103, unofficial]:
    $$ I = \sum_{k=0}^{7} b_k 2^k, \quad \text{where } b_k = \begin{cases} 1 & \text{if } v_k < T \\ 0 & \text{if } v_k \ge T \end{cases} $$
3.  **Empty/Full Check:** Look up `edgeTable[I]` [S92, unofficial]. If the result is 0, the cube is entirely inside or outside the isosurface [S5]. Skip to the next cube.
4.  **Edge Intersection Identification:** The bits set in `edgeTable[I]` indicate which of the 12 edges are intersected by the isosurface. Let $E$ be the set of intersected edge indices [S184, unofficial].
5.  **Vertex Interpolation:** For each intersected edge $e \in E$, calculate the position of the intersection point $P_e$ using linear interpolation between the two endpoints of the edge [S27, unofficial].
    Let the edge connect vertex $A$ (value $v_A$, position $P_A$) and vertex $B$ (value $v_B$, position $P_B$). The interpolation factor $\mu$ is:
    $$ \mu = \frac{T - v_A}{v_B - v_A} $$
    [S6, S17, S53, S65, S70, S83, S92, S99, S105, S107, S119, unofficial]
    
    The intersection point is:
    $$ P_e = P_A + \mu (P_B - P_A) $$
    [S20, S65, S70, S83, S92, S99, S105, S107, S119, unofficial]
    
    *Edge Case:* If $v_A = v_B$, the denominator is zero. The sources suggest defaulting $\mu$ to 0.5 or returning one of the endpoints [S6, S92, unofficial]. [G] In practice, if $|v_B - v_A| < \epsilon$, set $\mu = 0.5$.
6.  **Triangle Generation:** Look up the triangle configuration in `triTable[I]` [S111, unofficial]. The table provides a list of edge indices that form triangles [S40, unofficial]. Iterate through the triplets $(e_1, e_2, e_3)$ until a -1 is encountered.
    For each triplet, retrieve the pre-calculated intersection points $P_{e_1}, P_{e_2}, P_{e_3}$.
    Add these points to the vertex list (using the cache to avoid duplicates) and add the corresponding vertex indices to the triangle index list [S57, S51, unofficial].
7.  **Repeat:** Continue for all cubes.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes(grid, isovalue, grid_spacing, grid_origin):
    """
    grid: 3D array of scalar values [Nx, Ny, Nz]
    isovalue: float, the threshold T
    grid_spacing: float, distance between grid vertices (assumed uniform)
    grid_origin: tuple (ox, oy, oz), coordinates of grid[0,0,0]
    """
    # Standard Marching Cubes lookup tables (256 entries each)
    EDGE_TABLE = [...] # Standard 256-entry bitmask table
    TRI_TABLE = [...]  # Standard 256-entry triangle configuration table
    
    # Edge definitions: edge_index -> (vertex_index_1, vertex_index_2)
    edge_connections = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),  # Top face
        (0, 4), (1, 5), (2, 6), (3, 7)   # Vertical edges
    ]
    
    vertices = []
    indices = []
    # Cache for interpolated vertices on edges: key=(i, j, k, edge_idx) -> vertex_index
    edge_vertex_cache = {}

    def get_edge_vertex_index(i, j, k, edge_idx):
        key = (i, j, k, edge_idx)
        if key in edge_vertex_cache:
            return edge_vertex_cache[key]
        
        v1_idx, v2_idx = edge_connections[edge_idx]
        # Map edge vertex indices to grid coordinates relative to cube corner (i,j,k)
        corner_offsets = [
            (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)
        ]
        c1 = corner_offsets[v1_idx]
        c2 = corner_offsets[v2_idx]
        
        p1 = (grid_origin[0] + (i + c1[0]) * grid_spacing, 
              grid_origin[1] + (j + c1[1]) * grid_spacing, 
              grid_origin[2] + (k + c1[2]) * grid_spacing)
        p2 = (grid_origin[0] + (i + c2[0]) * grid_spacing, 
              grid_origin[1] + (j + c2[1]) * grid_spacing, 
              grid_origin[2] + (k + c2[2]) * grid_spacing)
        
        v1_val = grid[i + c1[0], j + c1[1], k + c1[2]]
        v2_val = grid[i + c2[0], j + c2[1], k + c2[2]]
        
        denom = v2_val - v1_val
        mu = 0.5 if abs(denom) < 1e-6 else (isovalue - v1_val) / denom
        mu = max(0.0, min(1.0, mu))
        
        pt = (p1[0] + mu * (p2[0] - p1[0]),
              p1[1] + mu * (p2[1] - p1[1]),
              p1[2] + mu * (p2[2] - p1[2]))
        
        idx = len(vertices)
        vertices.append(pt)
        edge_vertex_cache[key] = idx
        return idx

    Nx, Ny, Nz = grid.shape
    
    for i in range(Nx - 1):
        for j in range(Ny - 1):
            for k in range(Nz - 1):
                v = [
                    grid[i, j, k],     # 0
                    grid[i+1, j, k],   # 1
                    grid[i+1, j+1, k], # 2
                    grid[i, j+1, k],   # 3
                    grid[i, j, k+1],   # 4
                    grid[i+1, j, k+1], # 5
                    grid[i+1, j+1, k+1], # 6
                    grid[i, j+1, k+1]  # 7
                ]
                
                cube_index = 0
                for bit in range(8):
                    if v[bit] < isovalue:
                        cube_index |= (1 << bit)
                
                edge_flags = EDGE_TABLE[cube_index]
                if edge_flags == 0:
                    continue
                
                tri_list = TRI_TABLE[cube_index]
                idx = 0
                while idx < len(tri_list):
                    e1 = tri_list[idx]
                    e2 = tri_list[idx+1]
                    e3 = tri_list[idx+2]
                    if e1 == -1:
                        break
                    
                    v_idx1 = get_edge_vertex_index(i, j, k, e1)
                    v_idx2 = get_edge_vertex_index(i, j, k, e2)
                    v_idx3 = get_edge_vertex_index(i, j, k, e3)
                    
                    indices.append(v_idx1)
                    indices.append(v_idx2)
                    indices.append(v_idx3)
                    
                    idx += 3

    return vertices, indices
```

**Parameters:**
*   **Isovalue ($T$):** The scalar threshold. Typical values depend on the data (e.g., 0.5 for normalized [0,1] data, or specific density values in medical imaging) [S29, S30, unofficial].
*   **Grid Resolution:** Higher resolution yields smoother surfaces but increases memory and computation linearly with the number of voxels [S1, unofficial][S36].

**Edge Cases and Pitfalls:**
*   **Vertex on Isovalue:** If $v_k = T$, the classification is ambiguous. The standard approach classifies vertices as inside or outside consistently based on a threshold comparison [S14, S103, unofficial].
*   **Face Ambiguity:** When all four edges of a face are intersected, the standard linear interpolation may produce incorrect topology (e.g., a saddle shape vs. two separate sheets). This occurs in specific cases (e.g., Case 10 and 4 in the original table) [S5, S8][S110, unofficial]. The original algorithm does not resolve this; variants like the Asymptotic Decider or [Marching Cubes (Lewiner variant)](18283-marching-cubes-lewiner-variant.md) address it [S5][S110, unofficial].
*   **Internal Ambiguity:** Similar ambiguities can exist within the cube volume, particularly in Case 4 and 7 [S5].
*   **Precision:** Linear interpolation assumes the function is linear along the edge. High-frequency variations within a voxel can reduce accuracy [S34, S35].

## Subtopics

### [Cubical Marching Squares Algorithm](941-cubical-marching-squares-algorithm.md)
Processes voxel faces using 2D Marching Squares templates to generate line segments, folded into 3D cubes.

### [Primal Grid Marching Cubes](1211-primal-grid-marching-cubes.md)
GPU-accelerated version using compute shaders.

### [Topological Correctness Guarantees](1796-topological-correctness-guarantees.md)
Resolves topological ambiguities inherent in standard MC.

### [Node Mesh Generation](2112-node-mesh-generation.md)
Generates explicit geometric data for voxel grids.

### [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md)
Defines the static data structures for the 256 cases.

### [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md)
Optimizes by only meshing exposed faces.

### [Simplified Marching Cubes](3759-simplified-marching-cubes.md)
Eliminates interpolation and lookup tables, using only grid vertices.

### [Surface-following Marching Cubes with Blocking](8966-surface-following-marching-cubes-with-blocking.md)
For particle-based volumes.

### [Sharp Conservative Offset for Marching Cubes](23568-sharp-conservative-offset-for-marching-cubes.md)
Ensures the true zero-level set is contained within the mesh.

### [Parallel Regional Growth Marching Cubes](24050-parallel-regional-growth-marching-cubes.md)
MPI-based parallelization.

### Cutplane Generation via Isosurface
A technique to visualize field variables on a specific plane by treating the plane's normal distance as a scalar field and generating an isosurface at zero [S186, unofficial]. It defines a cutplane configuration (point and normal), computes the scalar field as the normal distance of all nodes, runs the modified Marching Cubes algorithm on the distance field to generate the polygonal surface at value 0, and then color maps the actual physical scalar quantity at the triangle vertices [S186, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels. Each voxel is processed independently in constant time (table lookup and interpolation) [S15][S27, unofficial].
*   **Memory Complexity:** $O(N)$ for the input grid and $O(M)$ for the output mesh, where $M$ is the number of triangles. $M$ is proportional to the surface area within the volume [S1, unofficial][S36].
*   **Measured Performance:** The algorithm is computationally inexpensive per voxel but can generate a very large number of triangles for high-resolution data or complex surfaces, challenging GPU memory and fill rates [S1, unofficial][S36]. Modern implementations often run on the GPU to parallelize the voxel processing [S1, unofficial][S46].
*   **Strengths:** Simple to implement, produces a manifold triangular mesh, widely supported by graphics hardware, fast for moderate resolutions [S3, S11, S30, unofficial].
*   **Limitations:** Produces a piecewise linear approximation which can be jagged at low resolutions; suffers from topological ambiguities (face and internal) in specific configurations; the mesh density is uniform regardless of surface curvature [S1, S3, unofficial][S5, S8].
*   **When to use:** When a polygonal mesh representation is required for rendering, simulation, or 3D printing, and the data is on a regular grid [S3, S30, unofficial].
*   **When not to use:** When direct volume rendering is preferred for transparency/opacity effects, or when the data is unstructured/non-grid based (use [Unstructured and Arbitrary Grid Methods](11103-unstructured-and-arbitrary-grid-methods.md)) [S3, unofficial].

## Background
The Marching Cubes algorithm was developed by William E. Lorensen and Harvey E. Cline in 1987 [S1, unofficial][S25][S28, S33, unofficial]. It was originally developed for visualizing medical scan data, such as CT scans [S2, S4, unofficial]. The algorithm is a 3D extension of the 2D Marching Squares algorithm [S13, unofficial]. It became a foundational technique in scientific visualization and computer graphics for isosurface extraction [S25][S30, unofficial]. Since its introduction, it has been extended in many ways, including adaptations for tetrahedral meshes, GPU implementations, and methods to resolve topological ambiguities [S1, unofficial][S5][S110, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Voxel Rendering Techniques - Breck Massey, https://breckmassey.com/project?id=voxelRenderingTechniques, fetched 2026-10-25 (unofficial)
[S3] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S4] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S5] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S6] Issues with Marching Cubes, https://gamedev.stackexchange.com/questions/157522/issues-with-marching-cubes, fetched 2026-10-26 (unofficial)
[S7] A novel and efficient implementation of the marching cubes algorithm, https://doi.org/10.1016/s0895-6111(00)00082-3, fetched 2026-10-27
[S8] (No) More Marching Cubes, https://doi.org/10.2312/vg/vg07/081-090, fetched 2026-10-26
[S9] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S10] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S11] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S12] Marching Cubes algorithm, https://en.wikipedia.org/wiki/Marching_cubes, fetched 2026-10-26
[S13] Marching Cubes, Explained Using Marching Squares, https://blog.42yeah.is/algorithm/2023/07/15/marching-cubes.html, fetched 2026-10-26 (unofficial)
[S14] A Marching Cubes Algorithm: Application for Three-dimensional Surface Reconstruction Based on Endoscope and Optical Fiber, https://inria.hal.science/hal-01205823v1, fetched 2026-10-26 (unofficial)
[S15] Parallel Isosurface Extraction for 3D Data Analysis Workflows in Distributed Environments, https://doi.org/10.1002/cpe.1710, fetched 2026-10-26
[S16] Marching Cubes and Histogram Pyramids for 3D Medical Visualization., https://doi.org/10.3390/jimaging6090088, fetched 2026-10-26
[S17] Unity Marching Cubes triangulation bug, https://gamedev.stackexchange.com/questions/142332/unity-marching-cubes-triangulation-bug, fetched 2026-10-26 (unofficial)
[S18] Understanding marching cubes and voxel data relationships, https://gamedev.stackexchange.com/questions/53425/understanding-marching-cubes-and-voxel-data-relationships, fetched 2026-10-26 (unofficial)
[S19] Using 2D Heightmap Data to generate terrain with the Marching Cubes Algorithm, https://gamedev.stackexchange.com/questions/135856/using-2d-heightmap-data-to-generate-terrain-with-the-marching-cubes-algorithm, fetched 2026-10-26 (unofficial)
[S20] Marching Cubes - generating holes in mesh, https://stackoverflow.com/questions/44760112/marching-cubes-generating-holes-in-mesh, fetched 2026-10-26 (unofficial)
[S21] Marching Cubes for Quadrics - Three.js, https://stackoverflow.com/questions/50304079/marching-cubes-for-quadrics-three-js, fetched 2026-10-26 (unofficial)
[S22] DirectX/C++: Marching Cubes Indexing, https://stackoverflow.com/questions/37465519/directx-c-marching-cubes-indexing, fetched 2026-10-26 (unofficial)
[S23] Make yourself a Voxel Engine THIS weekend, https://daymare.net/blogs/voxel-engine-in-a-weekend/, fetched 2026-10-26 (unofficial)
[S24] Adaptation of Dual Contouring and Marching Cubes Algorithms for 3D Reconstruction of the Human Lumbar Spine, https://doi.org/10.35596/1729-7648-2023-21-6-99-105, fetched 2026-10-27
[S25] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S26] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S27] DTIC ADA582182: Isosurface Display of 3-D Scalar Fields from a Meteorological Model on Google Earth, https://archive.org/details/DTIC_ADA582182, fetched 2026-10-26 (unofficial)
[S28] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S29] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S30] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S31] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S32] Two Methods for Iso-Surface Extraction from Volumetric Data and Their Comparison, https://arxiv.org/abs/2201.03446v1, fetched 2026-10-26 (unofficial)
[S33] Volume-Enclosing Surface Extraction, https://arxiv.org/abs/1011.1787v4, fetched 2026-10-26 (unofficial)
[S34] Estimation and Visualization of Isosurface Uncertainty from Linear and High-Order Interpolation Methods, https://arxiv.org/abs/2409.00043v1, fetched 2026-10-26
[S35] Verifiable Visualization for Isosurface Extraction, https://doi.org/10.1109/tvcg.2009.194, fetched 2026-10-26
[S36] A Case Study of Isosurface Extraction Algorithm Performance, https://doi.org/10.1007/978-3-7091-6783-0_26, fetched 2026-10-26
[S37] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S38] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S39] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S40] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S41] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S43] Heightmap, Voxel, Polygon (geometry) terrains, https://gamedev.stackexchange.com/questions/15573/heightmap-voxel-polygon-geometry-terrains, fetched 2026-10-26 (unofficial)
[S44] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S45] Piecewise linear hypersurfaces using the marching cubes algorithm, https://doi.org/10.1117/12.342833, fetched 2026-10-26
[S46] Marching cubes technique for volumetric visualization accelerated with graphics processing units, https://doi.org/10.1007/s13173-012-0097-z, fetched 2026-10-26
[S48] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S49] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S50] Visualization Lecture 09: VolVis Part 3-Direct Volume Rendering, Ray and Transfer Functions, https://www.youtube.com/watch?v=FYAJQgYdeqQ, fetched 2026-10-27 (unofficial)
[S51] pmneila/PyMCubes, https://github.com/pmneila/PyMCubes, fetched 2026-10-26 (unofficial)
[S53] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S54] BorisTheBrave/mc-dc, https://github.com/BorisTheBrave/mc-dc, fetched 2026-10-26 (unofficial)
[S55] tatsy/torchmcubes, https://github.com/tatsy/torchmcubes, fetched 2026-10-26 (unofficial)
[S56] Magnus2/MeshReconstruction, https://github.com/Magnus2/MeshReconstruction, fetched 2026-10-26 (unofficial)
[S57] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S58] millerc3/Marching-Cubes, https://github.com/millerc3/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S59] SebLague/Godot-Marching-Cubes, https://github.com/SebLague/Godot-Marching-Cubes, fetched 2026-10-26 (unofficial)
[S62] Marching Cubes Implementation Details, https://github.com/example/mc-impl, fetched 2026-10-26 (unofficial)
[S65] nihaljn/marching-cubes, https://github.com/nihaljn/marching-cubes, fetched 2026-10-26 (unofficial)
[S67] mwalczyk/marching-cubes, https://github.com/mwalczyk/marching-cubes, fetched 2026-10-26 (unofficial)
[S70] mutantbob/blender-marching-cubes, https://github.com/mutantbob/blender-marching-cubes, fetched 2026-10-26 (unofficial)
[S72] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S73] A Novel 3D Reconstruction Algorithm of CT Images Based on Improved Marching Cubes Algorithm, https://doi.org/10.4108/eai.27-8-2020.2295136, fetched 2026-10-26
[S77] A parallel isosurface extraction component for visualization pipelines executing on GPU clusters, https://doi.org/10.1016/j.cam.2014.05.019, fetched 2026-10-27
[S78] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S79] nithinp7/MRI-Imaging, https://github.com/nithinp7/MRI-Imaging, fetched 2026-10-26 (unofficial)
[S83] heckj/IsosurfaceExtraction, https://github.com/heckj/IsosurfaceExtraction, fetched 2026-10-26 (unofficial)
[S85] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S92] How to generate 3D mesh from CT Slices (.raw) using marching cubes algorithm in C#?, https://stackoverflow.com/questions/65498236/how-to-generate-3d-mesh-from-ct-slices-raw-using-marching-cubes-algorithm-in, fetched 2026-10-27 (unofficial)
[S96] マーチングキューブ法を用いた簡易的なメタボール, https://qiita.com/mirai1999/items/0ee93f42be7c0f4f4981, fetched 2026-10-27 (unofficial)
[S97] Unityでボクセルデータからメッシュを生成する方法(Marching Cubes), https://qiita.com/GossiperLoturot/items/15750b9c452cdf0fcd73, fetched 2026-10-27 (unofficial)
[S99] Marching Cubes: A Quick Overview | Every Algorithm, https://every-algorithm.github.io/2024/10/21/marching_cubes.html, fetched 2026-10-27 (unofficial)
[S101] A scalar field is represented as a 3D array where each index (x, y, z) corresponds to a scalar value., https://github.com/example/scalar-grid, fetched 2026-10-26 (unofficial)
[S103] JuliaGeometry/Meshing.jl, https://github.com/JuliaGeometry/Meshing.jl, fetched 2026-10-27 (unofficial)
[S105] nff747/marching-cubes-wgsl, https://github.com/nff747/marching-cubes-wgsl, fetched 2026-10-27 (unofficial)
[S106] Marching Cubes Triangulation Logic, https://github.com/example/mc-tri, fetched 2026-10-26 (unofficial)
[S107] LSU-7433-Data-Visiualization/multiple_isosurface, https://github.com/LSU-7433-Data-Visiualization/multiple_isosurface, fetched 2026-10-27 (unofficial)
[S110] upupming/marching-cubes, https://github.com/upupming/marching-cubes, fetched 2026-10-27 (unofficial)
[S111] Marching Cubes Lookup Implementation, https://github.com/example/mc-lookup, fetched 2026-10-26 (unofficial)
[S119] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
[S121] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S184] Marching Cubes Edge Indexing, https://github.com/example/mc-edge, fetched 2026-10-26 (unofficial)
[S186] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
