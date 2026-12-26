# Surface Nets

Also called: Basic SurfaceNets, Dual Marching Cubes (simplest implementation), Fast Surface Nets, Naive Surface Nets, SurfaceNets for Binary Data

## Overview
Surface Nets is an isosurface extraction method that places one vertex per voxel cell intersected by the surface, positioned at the centroid of the cell's edge intersection points, and connects these vertices to form a mesh [S1, S3, S5, S7, S8, S9, S10, S11, S13, S14, S15, S17, unofficial][S18]. Unlike [Marching Cubes](23845-marching-cubes.md), which interpolates vertices along every intersected edge and requires complex case tables to determine connectivity, Surface Nets abandons gradient information for vertex placement, instead using the average of boundary positions [S1, unofficial]. This results in a smoother mesh with significantly fewer primitives (quads or triangles) while maintaining topological correctness for scalar fields [S1, S3, S11, unofficial]. It is often described as the simplest implementation of Dual Marching Cubes [S15, unofficial].

## How it works
**Inputs:** A regular grid of scalar values (e.g., a Signed Distance Field or binary segmentation) defined at voxel corners [S17, unofficial]. The grid dimensions are $N_x \times N_y \times N_z$ vertices, defining $(N_x-1) \times (N_y-1) \times (N_z-1)$ cells [S4, S17, unofficial]. An isovalue (typically 0 for SDFs) [S11, S12, unofficial].

**Outputs:** A mesh consisting of vertices and faces (quads or triangles) [S5, S7, unofficial].

**Data Structures:**
1.  **Grid:** A 1D or 3D array of scalar values [S17, unofficial]. Access to voxel $(x,y,z)$ corner is mapped via stride or linear index [S3, S17, unofficial].
2.  **Vertex Storage:** A list of 3D positions [S5, unofficial]. In chunked implementations, a `stride_to_index` map or array maps voxel coordinates to vertex indices in the output buffer, initialized with a sentinel value (e.g., `NULL_VERTEX` or `u32::MAX`) [S5, unofficial][S18].
3.  **Edge Metadata (Optional):** For binary data, a 12-bit bitflag per cell indicating which of the 12 edges are surface edges [S4, unofficial].

**Algorithm Steps:**

1.  **Iterate Cells:** Loop through all cells in the grid. For a grid of size $N_x \times N_y \times N_z$, the cell indices $x, y, z$ range from $0$ to $N-2$ [S7, S9, S17, unofficial].
2.  **Sample Corners:** Retrieve the 8 scalar values $v_0 \dots v_7$ at the corners of the current cell. The standard corner ordering (bitmask index) is:
    *   $v_0$: $(0,0,0)$, $v_1$: $(1,0,0)$, $v_2$: $(0,1,0)$, $v_3$: $(1,1,0)$
    *   $v_4$: $(0,0,1)$, $v_5$: $(1,0,1)$, $v_6$: $(0,1,1)$, $v_7$: $(1,1,1)$ [S3, S9, S14, S17, unofficial].
3.  **Check Intersection:** Identify surface crossing: If at least one corner value differs from the others relative to the isovalue, the surface crosses the cell [S4, unofficial]. If not intersected, skip to the next cell [S7, S17, unofficial].
4.  **Compute Vertex Position:**
    *   Initialize an accumulator `sum = (0,0,0)` and a counter `count = 0` [S7, S14, S17, unofficial].
    *   Iterate through the 12 edges of the cube [S17, unofficial]. The edges are defined by pairs of corner indices:
        *   Z=0 face: $(0,1), (2,3), (0,2), (1,3)$ [S17, unofficial].
        *   Z=1 face: $(4,5), (6,7), (4,6), (5,7)$ [S17, unofficial].
        *   Vertical edges: $(0,4), (1,5), (2,6), (3,7)$ [S17, unofficial].
    *   For each edge connecting corners $i$ and $j$ with values $v_i$ and $v_j$:
        *   If $v_i$ and $v_j$ have the same sign (both $\ge$ isovalue or both $<$ isovalue), the edge does not cross the surface [S9, unofficial]. Skip.
        *   Otherwise, calculate the intersection point $p$ using linear interpolation [S13, S14, S17, unofficial]:
            $$ t = \frac{\text{isovalue} - v_i}{v_j - v_i} $$
            $$ p = (1-t) \cdot \text{pos}_i + t \cdot \text{pos}_j $$
            Where $\text{pos}_i$ and $\text{pos}_j$ are the 3D coordinates of the corners [S10, S14, unofficial].
            *Note: If $|v_j - v_i| < \epsilon$ (e.g., $10^{-6}$), skip the edge to avoid division by zero [S7, S10, unofficial].*
        *   Add $p$ to `sum` and increment `count` [S3, S7, S14, S17, unofficial].
    *   Compute the final vertex position $V$:
        $$ V = \frac{\text{sum}}{\text{count}} $$
        [S3, S5, S7, S14, unofficial].
5.  **Store Vertex:** Store $V$ in the vertex list and record the mapping from the current cell's coordinates to the new vertex index in a lookup table (e.g., a slab-based array or dictionary) to enable neighbor lookups [S3, S5, unofficial].
6.  **Generate Faces:** Connect the vertex of the current cell to vertices of neighboring cells to form faces [S3, S4, unofficial].
    *   **Quad/Triangle Generation (Dual Graph Approach):** A face is formed for each axis-aligned plane where the surface crosses the edge shared between the current cell and a neighbor [S11, S13, unofficial].
    *   Specifically, for each of the 3 positive axes (X, Y, Z), check if the surface crosses the edge connecting the current cell to the neighbor in that direction [S11, unofficial].
    *   If it crosses, retrieve the vertex index of the neighbor cell in that direction. If the neighbor cell also has a valid vertex, form a quad using the current vertex and the neighbor's vertex, along with other adjacent vertices [S11, S13, unofficial].
    *   **Boundary Handling:** To avoid boundary artifacts or out-of-bounds access, loops often run such that vertices are generated for the full grid, but faces are only generated for internal voxels or specific boundaries (e.g., skipping positive boundaries in chunked processing) [S9, S11, unofficial][S18].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_nets(grid, dims, isovalue=0.0):
    """
    grid: 1D array of scalar values, size dims[0]*dims[1]*dims[2]
    dims: tuple (nx, ny, nz) of vertex counts
    Returns: vertices (list of [x,y,z]), triangles (list of [i,j,k])
    """
    nx, ny, nz = dims
    # Lookup table for vertex indices per cell, initialized to -1
    cell_to_vertex = [[[-1] * nz for _ in range(ny)] for _ in range(nx - 1)]
    vertices = []
    triangles = []

    def get_val(x, y, z):
        return grid[x + y * nx + z * nx * ny]

    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # 1. Sample 8 corners
                v = [
                    get_val(x, y, z), get_val(x+1, y, z),
                    get_val(x, y+1, z), get_val(x+1, y+1, z),
                    get_val(x, y, z+1), get_val(x+1, y, z+1),
                    get_val(x, y+1, z+1), get_val(x+1, y+1, z+1)
                ]
                
                # 2. Check intersection
                if all(val >= isovalue for val in v) or all(val < isovalue for val in v):
                    continue
                
                # 3. Compute vertex position
                sum_pos = [0.0, 0.0, 0.0]
                count = 0
                edges = [
                    (0, 1), (2, 3), (0, 2), (1, 3),
                    (4, 5), (6, 7), (4, 6), (5, 7),
                    (0, 4), (1, 5), (2, 6), (3, 7)
                ]
                
                for i, j in edges:
                    vi, vj = v[i], v[j]
                    if (vi >= isovalue) == (vj < isovalue):
                        denom = vj - vi
                        if abs(denom) > 1e-6:
                            t = (isovalue - vi) / denom
                            # Corner positions relative to cell origin
                            p0 = [float(x + (i & 1)), float(y + ((i >> 1) & 1)), float(z + ((i >> 2) & 1))]
                            p1 = [float(x + (j & 1)), float(y + ((j >> 1) & 1)), float(z + ((j >> 2) & 1))]
                            p = [p0[k] + t * (p1[k] - p0[k]) for k in range(3)]
                            sum_pos = [sum_pos[k] + p[k] for k in range(3)]
                            count += 1
                
                if count > 0:
                    v_pos = [s / count for s in sum_pos]
                    v_idx = len(vertices)
                    vertices.append(v_pos)
                    cell_to_vertex[x][y][z] = v_idx
                    
                    flip = v[0] < isovalue
                    
                    # X-face (orthogonal to X axis)
                    if y > 0 and z > 0:
                        ia = cell_to_vertex[x][y][z]
                        ib = cell_to_vertex[x][y][z-1]
                        ic = cell_to_vertex[x][y-1][z-1]
                        id_ = cell_to_vertex[x][y-1][z]
                        if all(idx != -1 for idx in [ia, ib, ic, id_]):
                            if flip:
                                triangles.extend([ia, id_, ic, ia, ic, ib])
                            else:
                                triangles.extend([ia, ib, ic, ia, ic, id_])
                    
                    # Y-face
                    if x > 0 and z > 0:
                        ia = cell_to_vertex[x][y][z]
                        ib = cell_to_vertex[x-1][y][z]
                        ic = cell_to_vertex[x-1][y][z-1]
                        id_ = cell_to_vertex[x][y][z-1]
                        if all(idx != -1 for idx in [ia, ib, ic, id_]):
                            if flip:
                                triangles.extend([ia, id_, ic, ia, ic, ib])
                            else:
                                triangles.extend([ia, ib, ic, ia, ic, id_])
                                
                    # Z-face
                    if x > 0 and y > 0:
                        ia = cell_to_vertex[x][y][z]
                        ib = cell_to_vertex[x][y-1][z]
                        ic = cell_to_vertex[x-1][y-1][z]
                        id_ = cell_to_vertex[x-1][y][z]
                        if all(idx != -1 for idx in [ia, ib, ic, id_]):
                            if flip:
                                triangles.extend([ia, id_, ic, ia, ic, ib])
                            else:
                                triangles.extend([ia, ib, ic, ia, ic, id_])
                                
    return vertices, triangles
```

**Parameters:**
*   **Isovalue:** The threshold for surface extraction. Default 0.0 for SDFs [S11, S12, unofficial].
*   **Smoothing/Fairing:** Optional iterative process to adjust vertex positions to improve triangle shape. Step size and allowed range (e.g., within cell) control the trade-off between smoothness and fidelity [S4, unofficial].
*   **Chunk Padding:** When processing chunks, a 1-voxel boundary padding is required to ensure seamless connection between chunks, as faces are typically not generated on the positive boundaries of a chunk [S5, unofficial][S18].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If the scalar values at both ends of an edge are equal (or very close), the interpolation factor is undefined. Skip the edge contribution [S7, S10, unofficial].
*   **Boundary Handling:** The algorithm must handle grid boundaries. Vertices are generated for the entire grid, but faces are often restricted to internal voxels or specific boundaries to avoid artifacts [S9, S11, unofficial]. Chunked processing requires padding [S5, unofficial][S18].
*   **Non-Manifold Geometry:** Can produce non-manifold geometry near pseudo-singularities in SDF data, breaking normal-based lighting. Mitigated by high sample rates [S16, unofficial].
*   **Shrinkage:** In iterative relaxation variants (Constrained Elastic Surface Nets), without constraints, the surface shrinks into a sphere. Constraints keep nodes inside their original surface cubes [S2].

## Subtopics

### [JSurfaceNets](1040-jsurfacenets.md)
Generates a quad-mesh by placing one vertex per surface-crossing grid cell at the centroid of its edge intersections. It computes vertex positions analytically via linear interpolation, producing organic-looking meshes with significantly fewer primitives while maintaining topological correctness. It is a faster, lower-polygon alternative to Marching Cubes.

### [Parallel SurfaceNets](2130-parallel-surfacenets.md)
A high-performance, parallel discrete isocontouring algorithm that extracts a surface mesh from volumetric scalar fields, specifically segmented label maps. It uses a four-pass parallel approach with computational edge trimming and pre-allocated output arrays, producing a mesh where boundaries between extracted objects are fully shared.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of cells in the grid. Each cell is processed once in a single pass, and the number of edges per cell is constant (12) [S4, S7, unofficial].
*   **Memory Complexity:** $O(N)$ for storing vertices and indices. The output mesh size is proportional to the number of intersected cells, producing significantly fewer primitives than Marching Cubes [S5, S7, unofficial].
*   **Performance:** Benchmarks show high performance, e.g., generating about 20 million triangles per second on a single core of a 2.5 GHz Intel Core i7, leveraging small lookup tables and SIMD acceleration [S5, unofficial].
*   **Strengths:** Simplicity of implementation (no complex case tables like Marching Cubes), smoother surfaces than raw Marching Cubes, fewer triangles, fast execution [S1, S3, S4, S5, unofficial].
*   **Limitations:** Can produce non-manifold geometry in specific SDF configurations [S16, unofficial]. The "Naive" version may require post-processing (fairing) for optimal triangle quality [S4, unofficial]. Topological correctness is generally preserved but depends on the specific connectivity logic used [S1, S3, unofficial].
*   **When to Use:** When a fast, smooth isosurface extraction is needed from binary or SDF data, and the simplicity of implementation is prioritized over the exact topological guarantees of Marching Cubes or the geometric precision of Dual Contouring [S1, S4, S5, unofficial].

## Background
Surface Nets was originally developed for generating smooth surfaces from binary segmented data, such as medical images (MRI/CT) [S2]. It was patented by Mitsubishi Electric Research Labs (Gibson 2000) [S4, unofficial]. The method abandons gradient information for vertex placement, using the center of the cell or the average of boundary positions instead [S1, unofficial]. It was shown to produce better surfaces and higher quality triangle meshes than Marching Cubes, addressing issues like terracing artifacts [S2][S4, unofficial]. The patent has since expired [S4, unofficial]. Variants such as JSurfaceNets and Parallel SurfaceNets have been developed to improve performance and mesh quality [S1, S3, unofficial].

## Sources
[S1] Dual Contouring Tutorial (2018), https://www.boristhebrave.com/2018/04/15/dual-contouring-tutorial/, fetched 2026-10-26 (unofficial)
[S2] Constrained elastic surface nets: Generating smooth surfaces from binary segmented data, https://doi.org/10.1007/bfb0056277, fetched 2026-10-26
[S3] nsf/mc, https://github.com/nsf/mc, fetched 2026-10-26 (unofficial)
[S4] SurfaceNets for Multi-Label Segmentations with Preservation of Sharp Boundaries., https://europepmc.org/article/MED/36325473, fetched 2026-10-26 (unofficial)
[S5] bonsairobo/fast-surface-nets-rs, https://github.com/bonsairobo/fast-surface-nets-rs, fetched 2026-10-27 (unofficial)
[S7] r03ert0/surface-nets, https://github.com/r03ert0/surface-nets, fetched 2026-10-27 (unofficial)
[S8] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
[S9] JohnnyMalmberg/Isosurface_Extraction, https://github.com/JohnnyMalmberg/Isosurface_Extraction, fetched 2026-10-27 (unofficial)
[S10] Chickenkeeper/IsosurfaceExtraction, https://github.com/Chickenkeeper/IsosurfaceExtraction, fetched 2026-10-27 (unofficial)
[S11] billiam-dev/Isosurface-Generation, https://github.com/billiam-dev/Isosurface-Generation, fetched 2026-10-27 (unofficial)
[S12] Q-Minh/naive-surface-nets, https://github.com/Q-Minh/naive-surface-nets, fetched 2026-10-27 (unofficial)
[S13] Dmajster/surface_nets, https://github.com/Dmajster/surface_nets, fetched 2026-10-27 (unofficial)
[S14] d3x0r/MarchingTetrahedra, https://github.com/d3x0r/MarchingTetrahedra, fetched 2026-10-27 (unofficial)
[S15] 2453852330/VoxelHelper, https://github.com/2453852330/VoxelHelper, fetched 2026-10-27 (unofficial)
[S16] I wish I found Surface Nets sooner! : r/VoxelGameDev - Reddit, https://www.reddit.com/r/VoxelGameDev/comments/pklhuo/i_wish_i_found_surface_nets_sooner/, fetched 2026-10-28 (unofficial)
[S17] Unityでボクセルデータをもとにメッシュを生成する方法(Naive Surface Nets), https://qiita.com/GossiperLoturot/items/671ae90dfa0dc8ebacfa, fetched 2026-10-29 (unofficial)
[S18] fast_surface_nets - Rust, https://docs.rs/fast-surface-nets, fetched 2026-10-29
