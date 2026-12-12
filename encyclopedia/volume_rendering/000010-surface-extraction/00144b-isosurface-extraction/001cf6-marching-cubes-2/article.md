# Marching Cubes 2

## Overview
Marching Cubes 2 is a specific implementation variant of the Marching Cubes algorithm that extracts isosurfaces from 3D scalar fields using a distinct lookup table or code structure [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) by providing a concrete interface for processing voxel grids in modern volumetric rendering pipelines.

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `lower`, `upper`: Scalar field bounds [S1, unofficial].
    *   `numx`, `numy`, `numz`: Integer dimensions of the 3D grid [S1, unofficial].
    *   `arr` (converted via `PyArrayToCFunc`): A 3D array or callable returning scalar values $V(x,y,z)$ [S1, unofficial].
    *   `isovalue`: Threshold scalar value $I$ for surface extraction [S1, unofficial].
*   **Outputs:**
    *   `vertices`: Populated list of $(x,y,z)$ coordinates [G].
    *   `polygons`: Populated list of triangle vertex indices [G].

**Data Structures:**
The method relies on the precomputed structures defined in [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G]:
1.  **Edge Intersection Table (`edgeTable`)**: 256-entry bitmask array where bit $k$ indicates intersection on the $k$-th cube edge [G].
2.  **Triangle Connection Table (`triangleTable`)**: $256 \times 16$ integer array where rows are case indices and columns store edge indices grouped in triplets terminated by `-1` [G].

**Steps:**
1.  **Validation and Initialization**: Validate that the input data is 3D. Extract the shape and compute bounds. Initialize the output vectors for vertices and polygons [S1, unofficial].
2.  **Core Extraction**: Invoke the `mc::marching_cubes2` routine with the scalar field, dimensions, and isovalue [S1, unofficial].
3.  **Case Index Calculation**: For each voxel, compute the 8-bit case index $C$ by setting bit $i$ to 1 if $V(v_i) < I$, otherwise 0 [G].
4.  **Lookup and Triangulation**: Use $C$ to index `edgeTable` and `triangleTable`. Interpolate vertex positions on the intersected edges using linear interpolation. Append the resulting triangles to the output [G].

**Formulas:**
*   Case index: $C = \sum_{i=0}^{7} \mathbb{I}(V(v_i) < I) \cdot 2^i$ [G]
*   Linear interpolation on edge between vertices $v_s, v_e$ with positions $p_s, p_e$: $p = p_s + \frac{I - V(v_s)}{V(v_e) - V(v_s)} (p_e - p_s)$ [G]

**Parameters:**
*   `isovalue`: Typical values depend on the scalar field range; often normalized to $[0, 1]$ or $[-1, 1]$ [G].

**Edge Cases and Pitfalls:**
*   **Division by zero**: If $V(v_e) = V(v_s)$, the denominator is zero. The algorithm falls back to $p_s$ or requires explicit ambiguity handling [G].
*   **Ambiguity**: Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous. The standard LUT uses a fixed triangulation, which can cause cracks if adjacent voxels resolve ambiguities differently [G].
*   **Boundary conditions**: The algorithm processes voxels, not grid points, so loops run up to `num - 1` to avoid out-of-bounds access [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes2(lower, upper, numx, numy, numz, get_scalar, isovalue, vertices, polygons):
    """
    Core implementation of Marching Cubes 2.
    get_scalar(x, y, z) returns the scalar value V at grid coordinates.
    """
    # Precomputed tables from [Marching Cubes Lookup and Configuration]
    edge_table = [0] * 256  # Standard 256-entry bitmask array [G]
    triangle_table = [[-1] * 16 for _ in range(256)]  # Standard 256x16 integer array [G]
    # In practice, these are populated with standard Marching Cubes LUT data [G]

    for z in range(numz - 1):
        for y in range(numy - 1):
            for x in range(numx - 1):
                # 1. Sample 8 voxel corners
                v = [
                    get_scalar(x, y, z), get_scalar(x+1, y, z),
                    get_scalar(x+1, y+1, z), get_scalar(x, y+1, z),
                    get_scalar(x, y, z+1), get_scalar(x+1, y, z+1),
                    get_scalar(x+1, y+1, z+1), get_scalar(x, y+1, z+1)
                ]

                # 2. Compute case index C
                case_index = 0
                for i in range(8):
                    if v[i] < isovalue:
                        case_index |= (1 << i)

                # 3. Lookup active edges
                edge_mask = edge_table[case_index]
                edge_intersections = [None] * 12

                # 4. Intersect edges and compute points
                # Edge pairs: (0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)
                edge_pairs = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
                for e_idx in range(12):
                    if (edge_mask >> e_idx) & 1:
                        i_start, i_end = edge_pairs[e_idx]
                        v_start, v_end = v[i_start], v[i_end]
                        p_start = (x + (i_start & 1), y + ((i_start >> 1) & 1), z + ((i_start >> 2) & 1))
                        p_end = (x + (i_end & 1), y + ((i_end >> 1) & 1), z + ((i_end >> 2) & 1))
                        denom = v_end - v_start
                        if abs(denom) < 1e-9:
                            t = 0.0
                        else:
                            t = (isovalue - v_start) / denom
                        edge_intersections[e_idx] = (
                            p_start[0] + t * (p_end[0] - p_start[0]),
                            p_start[1] + t * (p_end[1] - p_start[1]),
                            p_start[2] + t * (p_end[2] - p_start[2])
                        )

                # 5. Generate triangles
                tri_row = triangle_table[case_index]
                tri_idx = 0
                while tri_idx < 16:
                    a = tri_row[tri_idx]
                    if a == -1:
                        break
                    b = tri_row[tri_idx+1]
                    c = tri_row[tri_idx+2]
                    polygons.append((edge_intersections[a], edge_intersections[b], edge_intersections[c]))
                    tri_idx += 3
```

## Subtopics

### [Extended Marching Cubes with No Degenerate Triangles](2186-extended-marching-cubes-with-no-degenerate-triangles.md)
Extended Marching Cubes is a surface extraction variant that uses an extended isosurface lookup table to generate isosurfaces without degenerate (zero-area) triangles while ensuring the isosurface separates positive and negative scalar regions. It differs from standard Marching Cubes by preprocessing the lookup table to exclude configurations that produce degenerate geometry, and by adding explicit boundary handling steps to maintain topological consistency at grid edges.

### [Extended Marching Cubes Lookup Table](2187-extended-marching-cubes-lookup-table.md)
The Extended Marching Cubes Lookup Table is a surface extraction method that eliminates degenerate, zero-area triangles by distinguishing scalar values equal to the isovalue from those strictly greater than it. Unlike standard Marching Cubes, which treats equal and greater values identically, this method uses a 3-label system ('+', '-', '=') to ensure robust triangle generation without post-processing.

### [Contouring Discrete Indicator Functions](4087-contouring-discrete-indicator-functions.md)
Contouring Discrete Indicator Functions (DIF) is a surface extraction method designed to reconstruct boundaries from Discrete Indicator Functions, which store material volume fractions on a uniform grid. It solves the aliasing and oscillation artifacts produced by standard Marching Cubes when contouring non-smooth, discontinuous functions like DIFs. Unlike Marching Cubes, which assumes smoothness and uses linear interpolation, this method replaces the vertex position calculation with an area-matching interpolant that ensures the projected area inside the contour matches the occupancy values of the cells. It produces aliasing-free contours without iterative relaxation, unlike methods such as Surface Nets or Pressing.

### [2D Reduction for 3D DIF Contouring](4301-2d-reduction-for-3d-dif-contouring.md)
A contouring technique for Discrete Indicator Functions (DIFs) that uses a 2D intersection formula to determine vertex positions on 3D grid edges, providing a more accurate approximation of 3D linear functions than linear interpolation while remaining efficient. It sets itself apart from [Marching Cubes 2](1393-marching-cubes-2.md) by replacing standard linear interpolation with a reduction of the 3D problem to a 2D case, which exactly preserves 2D line areas and significantly reduces normal error and volume deviation for planar surfaces.

### [Finite State Machine for Interpolant Modelling](4762-finite-state-machine-for-interpolant-modelling.md)
The Finite State Machine (FSM) for Interpolant Modelling represents the evolution of isosurface topology within a voxel as the isovalue sweeps from high to low. It maps the discrete states of Marching Cubes cases to transitions triggered by vertex sign changes, thereby imposing topological constraints on the trilinear interpolant. Unlike standard Marching Cubes which relies on a static lookup table, this method models the dynamic path of cases to detect invalid configurations.

### [Connectivity Table Generation](5783-connectivity-table-generation.md)
Connectivity Table Generation is the post-processing step in Marching Cubes 2 that maps the edge indices defined in the standard `tri_table` to actual vertex indices within the voxel grid. It solves the problem of translating topological triangle definitions into geometric mesh data by resolving which grid vertices lie on the isosurface for each active edge. It differs from sibling methods like [Extended Marching Cubes Lookup Table](2187-extended-marching-cubes-lookup-table.md) by focusing specifically on the vertex-index resolution phase rather than the triangle topology definition itself [G].

### [Du et al. Modification](22954-du-et-al-modification.md)
The Du et al. modification addresses the computational inefficiency and topological inaccuracies of the standard Marching Cubes algorithm. It differs from [Marching Cubes 2](1393-marching-cubes-2.md) and its siblings by optimizing voxel traversal through intersection pattern pruning and enforcing high data density to preserve topological accuracy. It reduces processing time by skipping non-intersecting voxels and leveraging the statistical dominance of six intersection cases, while mitigating topological errors by requiring small voxel sizes for valid linear interpolation.

### [Marching Cubes without Skinny Triangles](23353-marching-cubes-without-skinny-triangles.md)
This method reduces the generation of degenerate (skinny) triangles in the Marching Cubes algorithm, which are problematic for numerical simulations due to ill-conditioning. It sets itself apart from standard Marching Cubes by modifying the triangulation lookup table to avoid specific "edge groups" that cause poor quality, and by applying a unified edge transformation to perturb intersection vertices. Unlike post-processing approaches, it integrates these improvements directly into the extraction pipeline.

### CUDA Isosurface Extraction with Overlapped Execution
An optimization for CUDA-based isosurface extraction that overlaps data transfers and kernel executions to hide latency, specifically for devices with compute capability 1.1 or higher where host-device memory copies of blocks <= 64 KB are asynchronous [S2]. The Classify function executes three overlapping pairs of operations: 1) calculation of vertices and transfer of triangles found for the previous pair of slices; 2) calculation of triangles and transfer of vertices; 3) compaction of triangles and transfer of the next slice [S2]. Constant memory is used for the look-up table and other constant values, such as the isovalue, to improve performance [S2]. Loop unrolling and tiling are implemented as optimizations, though they provided no noticeable performance improvement for the specific GPU architecture tested [S2]. Device initialization takes approximately 4 seconds on the considered devices, which is negligible for large datasets but significant for small datasets (<100 MB) [S2].

### Smoothing and Distortion Coefficient Control
A technique to control the smoothness and distortion of the 3D reconstruction model by introducing smoothing and distortion coefficients during the calculation of equivalent points (interpolation) [S3]. Smoothing/Distortion Coefficient = 0 uses median interpolation, producing uniform triangles in size, shape, and orientation with a rigid visual appearance and reduced smoothness [S3]. Coefficient = 1 uses linear interpolation, causing triangular patches to change in size, shape, and direction according to the gradient of the gray value, improving smoothness at the cost of distortion [S3]. Coefficients 0.25 and 0.75 provide intermediate states between median and linear interpolation, balancing smoothness and distortion [S3].

## Operating characteristics
*   **Performance**: On a 2048x2048x6936 synthetic dataset (23 GB), a parallel CUDA implementation (ParCUDAIso) using 16 GTX480 devices achieved a speedup of 752.3x for isovalue 1000 and 1489.7x for isovalue 4000 relative to sequential single-core execution [S2].
*   **Limitations**: Standard Marching Cubes suffers from topological ambiguities in cases 46, 47, 98, 99, 210, 213, 214, 215, which can cause cracks if adjacent voxels resolve ambiguities differently [G]. The method assumes smooth scalar fields; it produces aliasing artifacts on discontinuous functions like Discrete Indicator Functions unless modified [S1, unofficial].
*   **When to use**: Suitable for smooth, continuous scalar fields where real-time or parallel extraction is required, and when standard linear interpolation suffices [G].
*   **When not to use**: Unsuitable for discontinuous indicator functions, highly ambiguous topologies, or applications requiring strict topological guarantees without post-processing [G].

## Background
Marching Cubes 2 is identified as a variant of the Marching Cubes algorithm, often referenced in the context of modern volumetric rendering pipelines and differentiable rendering frameworks [S1, unofficial]. The underlying algorithm was originally introduced by Lorensen and Cline in 1987 [G]. "Marching Cubes 2" specifically refers to the code variant or lookup table configuration used in these modern implementations [S1, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] A parallel isosurface extraction component for visualization pipelines executing on GPU clusters, https://doi.org/10.1016/j.cam.2014.05.019, fetched 2026-10-27
[S3] A Novel 3D Reconstruction Algorithm of CT Images Based on Improved Marching Cubes Algorithm, https://doi.org/10.4108/eai.27-8-2020.2295136, fetched 2026-10-26
