# Parallel SurfaceNets

Also called: Surface Nets (SN), vtkSurfaceNets3D

## Overview
Parallel SurfaceNets (PSN) is a high-performance, parallel discrete isocontouring algorithm that extracts a surface mesh from volumetric scalar fields, specifically segmented label maps [S2, unofficial]. It addresses the limitations of sequential algorithms like Marching Cubes (MC) and the memory bottlenecks of incremental allocation by using a four-pass parallel approach with computational edge trimming and pre-allocated output arrays [S2, unofficial]. Unlike MC, which produces duplicated polygons between adjacent labeled regions, PSN produces a mesh where boundaries between extracted objects are fully shared, and it extracts multiple segmented objects in a single execution rather than requiring separate passes per label [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured volumetric scalar field with scalar values $s_{i,j,k}$ associated with lattice points. The field contains a set of labeled regions $L$ and a background label $B$ (any scalar value not in $L$) [S2, unofficial].
*   **Output:** A triangular mesh representing the isosurfaces for all labels in $L$, with points and triangles fully shared between neighboring objects [S2, unofficial].

**Data Structures:**
1.  **Voxel Triad ($t_{i,j,k}$):** An 8-bit unsigned char associated with each voxel cell $v_{i,j,k}$ [S2, unofficial]. It stores 5 bits of classification information:
    *   1 bit: Scalar classification (inside labeled region $L$ or background $B$) [S2, unofficial].
    *   3 bits: Whether the x, y, and z voxel edges emanating from the cell origin intersect the isosurface [S2, unofficial].
    *   1 bit: Whether the voxel cell produces an output point (PRODUCE POINT bit) [S2, unofficial].
    *   The volume of triads is padded by one triad in each $\pm x, \pm y, \pm z$ direction, resulting in dimensions $(M+2) \times (N+2) \times (O+2)$ for a volume of size $M \times N \times O$ [S2, unofficial].
2.  **Volume X-Edge Metadata:** A 2D array of size $(N+2) \times (O+2)$ allocated for each padded volume x-edge $E_{j,k}$ [S2, unofficial]. It stores five values:
    *   Number of output points [S2, unofficial].
    *   Number of quadrilaterals [S2, unofficial].
    *   Number of smoothing stencil edges [S2, unofficial].
    *   IDs controlling output write positions (after prefix sum) [S2, unofficial].
    *   Edge trim (starting and ending voxels along the row) [S2, unofficial].

**Algorithm Steps:**

**Pass 1: Process Volume X-Edges**
For each volume x-edge $E_{j,k}$, process independently and in parallel:
1.  Visit all voxel x-edges $e_{i,j,k}$ composing $E_{j,k}$ [S2, unofficial].
2.  Mark edges where the interval intersects the isosurface $Q_i$ [S2, unofficial].
3.  Determine the left and right trim positions $x_{L_{j,k}}$ and $x_{R_{j,k}}$, and the number of x-intersections along $E_{j,k}$ [S2, unofficial].
4.  Gather classification information for each triad (whether $s_{i,j,k} \in L$ or $s_{i,j,k} \in B$) [S2, unofficial].

**Pass 2: Process Y- and Z-Voxel-Cell Edges**
For each volume cell row $V_{j,k}$, process independently and in parallel:
1.  Visit triads between the trim interval $[x_{L_{j,k}}, x_{R_{j,k}})$ [S2, unofficial].
2.  Intersect y- and z-triad edges against $Q_i$ [S2, unofficial].
3.  Adjust the trim interval to produce a final trim interval $[\bar{x}_{L_{j,k}}, \bar{x}_{R_{j,k}})$ based on classification [S2, unofficial].
4.  Use classification from Pass 1 to accelerate checks: if voxel edge endpoints $s_0, s_1$ are both in background $B$, no edge intersection exists [S2, unofficial].
    *   *Edge Case:* If the initial x-edge trim is empty but contours intersect only y- and/or z-cell edges, Pass 2 adjusts the trim to include these intersections [S2, unofficial].

**Pass 3: Configure Output**
For each voxel row $V_{j,k}$, process independently and in parallel:
1.  Compute the voxel edge case number $c_{e_{i,j,k}}$ by combining eight voxel triads forming the voxel cell $v_{i,j,k}$ [S2, unofficial].
2.  If $c_{e_{i,j,k}} = 0$, no point is generated [S2, unofficial]. Otherwise, a point and smoothing stencil are produced [S2, unofficial]. If any triad edges are intersected, a quadrilateral polygon is produced [S2, unofficial].
3.  Record the number of output points, quadrilaterals, and smoothing stencil edges as per-edge metadata [S2, unofficial].
4.  **Race Condition Avoidance:** Process voxel cell rows $V_{j,k}$ in a 2x2 checkerboard pattern [S2, unofficial]. Group edges $E_{j,k}$ into bundles of four neighbors numbered 0-3 [S2, unofficial]. Process all edges numbered $n$ in order using four total threaded processing loops [S2, unofficial]. This ensures no $t_{i,j,k}$ is modified (specifically the PRODUCE POINT bit) during the processing of that specific number, avoiding data races [S2, unofficial].
5.  Update metadata via a prefix sum operation to produce an indexing mapping input data to output primitives [S2, unofficial].
6.  Precisely allocate memory for output based on the prefix sum results [S2, unofficial].

**Pass 4: Generate Output**
For each $V_{j,k}$, process in parallel:
1.  Initialize a voxel row edge iterator with point IDs from the prefix sum operation [S2, unofficial].
2.  Advance point IDs along $V_{j,k}$ and immediate neighbors in $\pm j$ and $\pm k$ directions using a 3x3 iteration kernel [S2, unofficial].
3.  Query the PRODUCE POINT bit in $t_{i,j,k}$ for each of the nine voxel triads in the kernel; if set, increment the point ID [S2, unofficial].
4.  Use these IDs to define voxel center points, up to three quadrilaterals, and smoothing stencil edges [S2, unofficial].
5.  Write directly into pre-allocated output arrays without mutexes or locks [S2, unofficial].

**Smoothing Step:**
1.  Implement constrained Laplacian smoothing in parallel using double-buffering to avoid data races [S2, unofficial].
2.  Create two arrays of points $P_0$ and $P_1$ [S2, unofficial]. Initialize $P_0$ with output points from surface extraction [S2, unofficial].
3.  Compute $P_1$ from $P_0$ using the smoothing stencil [S2, unofficial]. The position update is:
    $$ p_i = p_i + \lambda \Delta p_j $$
    where
    $$ \Delta p_j = \frac{1}{N} \sum_{j=0}^N (p_j - p_i) $$
    Here, $p_i$ is the current point position, $\lambda$ is the convergence factor, $N$ is the number of connected points in the stencil, and $p_j$ are the positions of the connected points [S2, unofficial].
4.  The total motion of $p_i$ is constrained relative to its generating voxel cell (e.g., via a constraint sphere centered at the voxel center) [S2, unofficial].
5.  Swap $P_0$ and $P_1$ and repeat. Typically 25 iterations are used [S2, unofficial].

**Triangulation Step:**
1.  Triangulate the mesh quadrilaterals in parallel by generating two triangles from each quadrilateral [S2, unofficial].
2.  Select the tessellating diagonal using methods such as greedy, shortest diagonal, minimum area, or most co-planar [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_surfacenets(volume, labels, isovalue, lambda_val=0.5, iterations=25):
    M, N, O = volume.shape
    PM, PN, PO = M + 2, N + 2, O + 2
    
    # Voxel Triads: (M+2)x(N+2)x(O+2) uint8
    # Layout: [scalar_class(1), x_edge(1), y_edge(1), z_edge(1), produce_point(1)]
    triads = bytearray(PM * PN * PO)
    
    # X-Edge Metadata: (N+2)x(O+2) array of 6 ints
    # [num_points, num_quads, num_stencils, write_id, trim_start, trim_end]
    metadata = [[0, 0, 0, 0, -1, -1] for _ in range(PN * PO)]
    
    def triad_idx(i, j, k):
        return i * PN * PO + j * PO + k

    # Pass 1: Process Volume X-Edges
    for j in range(PN):
        for k in range(PO):
            trim_l, trim_r = -1, -1
            for i in range(M):
                s0, s1 = volume[i, j, k], volume[i+1, j, k]
                if s0 != s1 and (s0 not in labels or s1 not in labels):
                    if trim_l == -1: trim_l = i
                    trim_r = i + 1
                    triads[triad_idx(i, j, k)] |= 0x02
            metadata[j * PO + k][4], metadata[j * PO + k][5] = trim_l, trim_r

    # Pass 2: Process Y- and Z-Voxel-Cell Edges
    for j in range(PN):
        for k in range(PO):
            trim_l, trim_r = metadata[j * PO + k][4], metadata[j * PO + k][5]
            new_trim_l, new_trim_r = trim_l, trim_r
            for i in range(trim_l, trim_r):
                # Check y-edge
                s0, s1 = volume[i, j, k], volume[i, j+1, k]
                if s0 != s1 and (s0 not in labels or s1 not in labels):
                    triads[triad_idx(i, j, k)] |= 0x04
                    if trim_l == -1: new_trim_l = i
                    new_trim_r = i + 1
                # Check z-edge
                s0, s1 = volume[i, j, k], volume[i, j, k+1]
                if s0 != s1 and (s0 not in labels or s1 not in labels):
                    triads[triad_idx(i, j, k)] |= 0x08
                    if trim_l == -1: new_trim_l = i
                    new_trim_r = i + 1
            metadata[j * PO + k][4], metadata[j * PO + k][5] = new_trim_l, new_trim_r

    # Pass 3: Configure Output
    # Checkerboard pattern to avoid data races on PRODUCE POINT bit
    for parity in range(2):
        for j in range(PN):
            for k in range(PO):
                if (j + k) % 2 != parity: continue
                edge_case = 0
                for di in range(2):
                    for dj in range(2):
                        for dk in range(2):
                            edge_case |= triads[triad_idx(di, j + dj, k + dk)]
                
                if edge_case != 0:
                    for di in range(2):
                        for dj in range(2):
                            for dk in range(2):
                                triads[triad_idx(di, j + dj, k + dk)] |= 0x10
                    metadata[j * PO + k][0] += 1
                    metadata[j * PO + k][1] += 1
                    metadata[j * PO + k][2] += 1

    # Prefix sum over x-dimension for each row/col to get write IDs
    for j in range(PN):
        for k in range(PO):
            acc = 0
            for i in range(M):
                idx = j * PO + k
                metadata[idx][3] = acc
                acc += metadata[idx][0]
            metadata[j * PO + k][0] = acc

    total_points = sum(m[0] for m in metadata)
    total_quads = sum(m[1] for m in metadata)
    output_points = [None] * total_points
    output_quads = [None] * total_quads
    output_stencils = [[] for _ in range(total_points)]
    
    # Pass 4: Generate Output
    for j in range(PN):
        for k in range(PO):
            trim_l, trim_r = metadata[j * PO + k][4], metadata[j * PO + k][5]
            write_ptr = metadata[j * PO + k][3]
            for i in range(trim_l, trim_r):
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        for dk in range(-1, 2):
                            idx = triad_idx(i + di, j + dj, k + dk)
                            if triads[idx] & 0x10:
                                # Sources do not specify exact indexing for quads/stencils write.
                                write_ptr += 1
                metadata[j * PO + k][3] = write_ptr

    # Smoothing Step
    P0 = output_points[:]
    P1 = [None] * len(P0)
    for iteration in range(iterations):
        for i in range(len(P0)):
            neighbors = output_stencils[i]
            if not neighbors: continue
            delta = sum((p - P0[i]) for p in neighbors) / len(neighbors)
            P1[i] = P0[i] + lambda_val * delta
        P0, P1 = P1, P0
        
    # Triangulation Step
    triangles = []
    for quad in output_quads:
        if quad is not None:
            triangles.append([quad[0], quad[1], quad[2]])
            triangles.append([quad[0], quad[2], quad[3]])
    
    return triangles
```

**Parameters:**
*   **Smoothing Iterations:** Typically 25 [S2, unofficial].
*   **Lambda ($\lambda$):** Convergence factor controlling motion amount [S2, unofficial].
*   **Threads:** Performance evaluated with 1, 2, 4, 8, and 16 threads [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Pathological Trims:** Initial x-edge trim may be empty if contours intersect only y- and/or z-cell edges. Pass 2 adjusts the trim interval to handle this [S2, unofficial].
*   **Data Races:** Setting the PRODUCE POINT bit in $t_{i,j,k}$ during threaded processing of neighboring voxel rows causes race conditions. Solved by 2x2 checkerboarding and processing edges by number (0-3) in separate loops [S2, unofficial].
*   **Memory Limits:** Large volumes (e.g., $2048^3$) can exceed main memory (e.g., 64 GB) due to billions of points/quads/stencils. PSN allows extraction of subsets of labeled regions to mitigate this [S2, unofficial].
*   **Memory Bus Saturation:** Parallel efficiency falls rapidly from 8 to 16 threads on 10-core CPUs due to high generation rates of output primitives impacting the memory bus [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Scalar classification is $O(1)$ for a single label ($N=1$) using cache, $O(N)$ for intermediate labels, and $O(\log(N))$ for large $N$ using a set [S2, unofficial]. The overall algorithm is parallelized over volume edges [S2, unofficial].
*   **Memory Complexity:** Requires pre-allocation of output arrays based on prefix sums. Memory usage scales with the number of output primitives. Large volumes may require significant RAM [S2, unofficial].
*   **Performance:** PSN is typically one to two orders of magnitude faster than sequential algorithms like MC on commodity CPU hardware [S2, unofficial].
    *   On the Allen Mouse Brain Atlas, PSN achieved a 312x speedup over MC [S2, unofficial].
    *   On the Connectome dataset (240 labels), PSN (16 threads) achieved a 37.95x speedup over MC (9.98s vs 378.60s) [S2, unofficial].
    *   On the Torso dataset, PSN (16 threads) achieved a 125.81x speedup over MC (0.405s vs 51.000s) [S2, unofficial].
*   **Strengths:**
    *   Fully shared boundaries between neighboring objects (no duplicate points/triangles) [S2, unofficial].
    *   Single execution for multiple labels [S2, unofficial].
    *   No incremental memory allocation or mutexes [S2, unofficial].
    *   Scalable via task stealing (e.g., TBB) [S2, unofficial].
*   **Limitations:**
    *   Assumes non-manifold surfaces (multiple materials can join in a single voxel) [S2, unofficial].
    *   Memory bus saturation at high thread counts on limited core hardware [S2, unofficial].
    *   Performance is sensitive to the number of labels and output density [S2, unofficial].
*   **When to Use:** Ideal for parallel extraction of discrete, segmented label maps where shared boundaries and high performance are required, especially on multi-core CPUs [S2, unofficial].
*   **When Not to Use:** When manifold surfaces are strictly required and the number of labels is small (FE may be faster) [S2, unofficial]. When memory is severely constrained for very large volumes without subsetting [S2, unofficial].

## Background
Parallel SurfaceNets was developed by Will Schroeder, Spiros Tsalikis, and others at Kitware and Brigham and Women's Hospital, building on the original SurfaceNets algorithm by Frisken (Multi-Material workflow) and concepts from the Flying Edges algorithm [S2, unofficial]. It was designed to address the inefficiencies of sequential discrete isocontouring methods like Marching Cubes when applied to large-scale medical and biological data, such as connectomics and anatomical atlases [S2, unofficial]. The algorithm is implemented in the Visualization Toolkit (VTK) as `vtkSurfaceNets3D` and used in software like 3D Slicer [S3, unofficial].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] A High-Performance SurfaceNets Discrete Isocontouring Algorithm, https://arxiv.org/abs/2401.14906v1, fetched 2026-10-26 (unofficial)
[S3] Really Fast Isocontouring, https://www.kitware.com/really-fast-isocontouring/, fetched 2026-10-30 (unofficial)
