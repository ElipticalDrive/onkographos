# Mesh Simplification
Also called: edge collapse simplification, quadric error metric simplification

## Overview
Mesh simplification reduces the triangle count of a mesh extracted from volume data while preserving topology and minimizing geometric error [S1, S3, unofficial]. It solves the problem of excessive polygon counts in high-resolution meshes, which hinder rendering and texturing efficiency [S2, S3, unofficial]. Unlike [Face Subsampling](6025-face-subsampling.md) which discards faces without modifying connectivity, this method operates directly on the triangular mesh geometry using iterative edge collapses [S3, unofficial]. It is distinct from [Vertex Clustering Simplification](9046-vertex-clustering-simplification.md) as it uses error-driven metrics rather than fixed spatial grids [S3, S9, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A mesh object containing vertices, normals, colors, and triangles [S1, S3, unofficial].
*   **Output:** A simplified mesh with fewer triangles, preserving the original topology (degenerate triangles are removed during the process) [S1, S3, unofficial].

**Data Structures:**
*   `MeshBuffer`: Contains `numVertices`, `numTriangles`, `vertices` (array of `MeshVertex`), and `triangles` (array of `MeshTriangle`) [S3, unofficial].
*   `MeshVertex`: Contains `xyz` (vec3/vec4), `normal` (vec3/vec4), and `colour` (vec3/vec4) [S3, unofficial].
*   `MeshTriangle`: Contains `indices_` (array of 3 ints) [S3, unofficial].
*   `Edge`: A union storing `idx_` (uint64_t) or a struct with `min_` and `max_` (uint32_t) to facilitate sorting and unique edge identification [S3, unofficial].
*   `LinearBuffer<T>`: A dynamic array template with `base_`, `end_`, and `size_` fields, supporting `push_back`, `resize`, `clear`, `begin`, `end`, and `operator[]` [S3, unofficial].

**Parameters:**
*   `reduction_factor`: An integer specifying the target reduction factor for triangles. Value 0 disables simplification. Example: 100 [S1, unofficial].
*   `target_count`: The desired number of triangles after simplification [S4, unofficial].
*   `max_error`: The maximum tolerable error in physical distance. If not set, it defaults to one voxel along the smallest dimension [S1, unofficial].
*   `agressiveness`: A parameter controlling the simplification behavior, default 7.0 [S4, unofficial].
*   `options.maxIterations`: Integer limiting the maximum number of simplification iterations [S3, unofficial].
*   `options.edgeFraction`: Fraction of total edges to sample for potential collapses to improve performance [S3, unofficial].
*   `options.minAngleCosine`: Minimum cosine of the angle between vertex normals to allow a collapse, preventing collapse across sharp creases [S3, unofficial].
*   `options.maxEdgeSize`: Maximum squared length of an edge allowed for collapse [S3, unofficial].
*   `options.maxError`: Maximum acceptable Quadric Error Metric (QEM) error for a collapse [S3, unofficial].
*   `COLLAPSE_MAX_DEGREE`: Maximum allowed sum of triangle counts for the two vertices involved in a collapse, set to 16 [S3, unofficial].

**Algorithm Steps:**

1.  **Precondition Check:** If `mesh->numTriangles < 100` or `mesh->numVertices < 100`, return immediately without modification [S3, unofficial].
2.  **Coordinate Translation:** Translate vertices to local space by subtracting `worldSpaceOffset` from each vertex's `xyz` [S3, unofficial].
3.  **Initialization:** Initialize mesh counters to zero [S3, unofficial].
4.  **Build Candidate Edges:**
    *   Iterate over all triangles [S3, unofficial].
    *   Extract three edges per triangle [S3, unofficial].
    *   Normalize edge indices such that `min_ < max_` [S3, unofficial].
    *   Sort edges by index and filter to keep only unique edges [S3, unofficial].
    *   Mark vertices as boundary if an edge appears only once (`count == 1`) [S3, unofficial].
    *   Discard boundary edges from the final candidate list [S3, unofficial].
5.  **Allocate Buffers:** Allocate buffers for `collapsePosition`, `collapseNormal`, `collapseValid`, `collapseEdgeID`, `collapseTarget`, `edgeBuffer`, and `triBuffer` [S3, unofficial].
6.  **Compute Vertex Triangle Counts:** Iterate all triangles and increment the count for each vertex index [S3, unofficial].
7.  **Simplification Loop:** While `triangle count > target` and `iterations < maxIterations`:
    *   Reset `collapseEdgeID` and `collapseTarget` to -1 [S3, unofficial].
    *   Clear `collapseValid` [S3, unofficial].
    *   **Find Valid Collapses:**
        *   Seed PRNG with 42 [S3, unofficial].
        *   Calculate `numRandomEdges = edges.size() * options.edgeFraction` [S3, unofficial].
        *   Generate random indices into the edges array and sort them for locality [S3, unofficial].
        *   For each sampled edge:
            1.  Check normal dot product (`cosAngle`) against `options.minAngleCosine`; skip if lower [S3, unofficial].
            2.  Calculate squared edge length; skip if `> options.maxEdgeSize^2` [S3, unofficial].
            3.  Calculate degree (sum of triangle counts for both vertices); skip if `> COLLAPSE_MAX_DEGREE` (16) [S3, unofficial].
            4.  Solve Quadric Error Function (QEF) for the two vertices using `qef_solve_from_points_4d_interleaved` [S3, unofficial].
            5.  If error `> 0`, invert it: `error = 1.f / error` [S3, unofficial].
            6.  Apply penalty: `penalty = max(0, degree - 10)`; `error += penalty * (options.maxError * 0.1f)` [S3, unofficial].
            7.  Skip if `error > options.maxError` [S3, unofficial].
            8.  Store valid edge index in `collapseValid` [S3, unofficial].
            9.  Compute collapse normal as average of vertex normals [S3, unofficial].
            10. Compute collapse position from QEF solution [S3, unofficial].
            11. Update `minEdgeCost` for both vertices if current error is lower, storing the edge index in `collapseEdgeID` [S3, unofficial].
        *   If `countValidCollapse == 0`, break the loop to prevent infinite iteration [S3, unofficial].
    *   **Collapse Edges:** Perform the collapses, updating vertices and setting `collapseTarget` mappings [S3, unofficial].
    *   **Remove Triangles:**
        *   Iterate over all triangles [S3, unofficial].
        *   For each vertex index, if `collapseTarget[index] != -1`, replace index with target [S3, unofficial].
        *   If the resulting triangle has duplicate indices (degenerate), increment `removedCount` and skip [S3, unofficial].
        *   Otherwise, add to `triBuffer` and increment `vertexTriangleCounts` for the new indices [S3, unofficial].
        *   Swap triangles with `triBuffer` [S3, unofficial].
    *   **Remove Edges:** Update edge endpoints based on `collapseTarget`, removing self-loops (`min_ == max_`) [S3, unofficial].
8.  **Finalize:**
    *   Copy remaining triangles back to `mesh->triangles` [S3, unofficial].
    *   Call `CompactVertices` to remove unused vertices and remap triangle indices [S3, unofficial].
    *   Translate vertices back to world space by adding `worldSpaceOffset` [S3, unofficial].
    *   Copy to `mesh->vertices` with position, normal, and color [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def squared_distance(a, b):
    return sum((a[i] - b[i]) ** 2 for i in range(3))

def average_normals(n1, n2):
    return [(n1[i] + n2[i]) / 2.0 for i in range(3)]

class MeshTriangle:
    def __init__(self, indices):
        self.indices = indices

def mesh_simplify(mesh, target_count, max_error, max_iterations=100, edge_fraction=0.1, min_angle_cosine=0.9, max_edge_size_sq=1e9, collapse_max_degree=16):
    # Precondition check
    if mesh.num_triangles < 100 or mesh.num_vertices < 100:
        return mesh

    # Translate to local space
    for v in mesh.vertices:
        v.xyz = [v.xyz[i] - mesh.world_space_offset[i] for i in range(3)]

    # Build candidate edges
    edges = []
    vertex_triangle_counts = [0] * mesh.num_vertices
    edge_counts = {}

    for tri in mesh.triangles:
        for i in range(3):
            v1 = tri.indices[i]
            v2 = tri.indices[(i + 1) % 3]
            edge_min = min(v1, v2)
            edge_max = max(v1, v2)
            edge_key = (edge_min, edge_max)
            edge_counts[edge_key] = edge_counts.get(edge_key, 0) + 1
            vertex_triangle_counts[v1] += 1
            vertex_triangle_counts[v2] += 1

    # Sort and unique edges, discard boundary edges (count == 1)
    edges = sorted([e for e, c in edge_counts.items() if c > 1])
    
    # Allocate buffers
    collapse_target = [-1] * mesh.num_vertices
    collapse_valid = [False] * len(edges)
    collapse_position = [None] * len(edges)
    collapse_normal = [None] * len(edges)
    collapse_edge_id = [-1] * mesh.num_vertices
    min_edge_cost = [float('inf')] * mesh.num_vertices

    for iteration in range(max_iterations):
        if mesh.num_triangles <= target_count:
            break
            
        # Reset state per iteration
        for i in range(mesh.num_vertices):
            collapse_edge_id[i] = -1
            collapse_target[i] = -1
            min_edge_cost[i] = float('inf')
        for i in range(len(edges)):
            collapse_valid[i] = False
        
        # Find valid collapses
        num_random_edges = int(len(edges) * edge_fraction)
        random.seed(42)
        random_indices = sorted(random.sample(range(len(edges)), num_random_edges))
        
        for idx in random_indices:
            e_min, e_max = edges[idx]
            
            # Check angle
            n1 = mesh.vertices[e_min].normal
            n2 = mesh.vertices[e_max].normal
            cos_angle = sum(n1[i] * n2[i] for i in range(3))
            if cos_angle < min_angle_cosine:
                continue
                
            # Check edge size
            dist_sq = squared_distance(mesh.vertices[e_min].xyz, mesh.vertices[e_max].xyz)
            if dist_sq > max_edge_size_sq:
                continue
                
            # Check degree
            degree = vertex_triangle_counts[e_min] + vertex_triangle_counts[e_max]
            if degree > collapse_max_degree:
                continue
                
            # Solve QEF
            # Sources do not provide the full QEF solver implementation [G]
            error, pos = solve_qef(mesh, e_min, e_max)
            
            if error > 0:
                error = 1.0 / error
            
            # Apply penalty for high degree
            penalty = max(0, degree - 10)
            error += penalty * (max_error * 0.1)
            
            if error > max_error:
                continue
                
            collapse_valid[idx] = True
            collapse_position[idx] = pos
            collapse_normal[idx] = average_normals(n1, n2)
            
            if error < min_edge_cost[e_min]:
                min_edge_cost[e_min] = error
                collapse_edge_id[e_min] = idx
            if error < min_edge_cost[e_max]:
                min_edge_cost[e_max] = error
                collapse_edge_id[e_max] = idx

        # Check if any valid collapses were found
        if not any(collapse_valid):
            break
            
        # Perform collapses
        current_collapse_target = [-1] * mesh.num_vertices
        
        for i, edge in enumerate(edges):
            if collapse_valid[i]:
                e_min, e_max = edge
                # Collapse vertex with higher error to the one with lower error
                if min_edge_cost[e_min] > min_edge_cost[e_max]:
                    current_collapse_target[e_min] = e_max
                else:
                    current_collapse_target[e_max] = e_min
                    
        # Update triangles
        new_triangles = []
        for tri in mesh.triangles:
            new_indices = []
            for idx in tri.indices:
                target = current_collapse_target[idx]
                new_indices.append(target if target != -1 else idx)
            
            # Check for degenerate triangle
            if len(set(new_indices)) < 3:
                continue # Skip degenerate
            
            new_triangles.append(MeshTriangle(new_indices))
            
        mesh.triangles = new_triangles
        
        # Update vertex counts for next iteration
        vertex_triangle_counts = [0] * mesh.num_vertices
        for tri in mesh.triangles:
            for idx in tri.indices:
                vertex_triangle_counts[idx] += 1

    # Compact vertices
    # Sources do not provide the full vertex compaction implementation [G]
    mesh = compact_vertices(mesh)
    
    # Translate back to world space
    for v in mesh.vertices:
        v.xyz = [v.xyz[i] + mesh.world_space_offset[i] for i in range(3)]
        
    return mesh

def solve_qef(mesh, v1, v2):
    # Sources do not provide the full QEF solver implementation [G]
    # Collects all triangles incident to v1 and v2, solves least squares problem
    return 0.0, [0.0, 0.0, 0.0]

def compact_vertices(mesh):
    # Sources do not provide the full vertex compaction implementation [G]
    # Creates a mapping from old indices to new indices, removes unreferenced vertices, remaps triangle indices
    return mesh
```

## Subtopics

### [Mesh simplification via valence pattern removal](1931-mesh-simplification-via-valence-pattern-removal.md)
This method reduces the element count of quad-dominant meshes, specifically those generated by the Dual Marching Cubes (DMC) algorithm, by identifying and removing specific quadrilateral valence patterns: 3-X-3-Y and 3-3-3-3. It solves the problem of excessive mesh complexity and poor element quality caused by transitions between volume data layers. Unlike general decimation methods, this approach is optional, parallelized using face coloring to avoid race conditions, and specifically targets topological artifacts inherent to the DMC representation. It improves mesh quality and repositions vertices while reducing element count by approximately 10% for datasets like human skulls and skeletons.

### [Linear Spline Simplification](3483-linear-spline-simplification.md)
Linear Spline Simplification is an iterative knot removal algorithm that reduces the number of control points (knots) in a 1D linear spline by merging consecutive segments when internal knots lie within a pre-chosen vertical distance (scalar domain) from the candidate merged segment. It solves the problem of redundant data storage in Piecewise Linear Representations (PRI) by identifying spans of nearly collinear scalar values and removing intermediate samples while preserving endpoints. The resulting list of knots is a subset of the original list.

### [GPU-based Mesh Decimation via Edge Collapse](3505-gpu-based-mesh-decimation-via-edge-collapse.md)
GPU-based Mesh Decimation via Edge Collapse reduces the polygon count of a triangular mesh while preserving sharp geometric features using Quadric Error Metrics (QEM). It solves the problem of excessive face counts in high-resolution meshes, which hinder rendering and texturing efficiency. Unlike CPU-based greedy decimation that iterates until convergence, this method uses a limited number of parallel iterations (typically 2) combined with Thrust utilities for sorting and scanning, trading absolute optimality for significant speedups on GPU hardware. It builds on [Mesh Simplification](1032-mesh-simplification.md) by implementing the QEM edge collapse specifically for GPU architectures.

### [Grid-based LOD Simplification](4423-grid-based-lod-simplification.md)
Grid-based LOD Simplification renders large-scale voxel or blocky meshes at multiple levels of detail by quantizing vertex coordinates to a coarse grid and implicitly managing primitive visibility. It solves the problem of rendering distant geometry efficiently without storing multiple explicit mesh copies on the GPU by sorting primitives into a Progressively Ordered Primitive (POP) buffer. Unlike [Mesh simplification via valence pattern removal](1931-mesh-simplification-via-valence-pattern-removal.md) which modifies topology, or [GPU-based Mesh Decimation via Edge Collapse](3505-gpu-based-mesh-decimation-via-edge-collapse.md) which requires complex graph operations, this method relies on simple coordinate rounding and sorting. It is distinct from [Linear Spline Simplification](3483-linear-spline-simplification.md) as it operates on discrete integer grids rather than continuous spline approximations.

### [Octree Simplification](4641-octree-simplification.md)
Octree Simplification reduces the geometric complexity of an octree-based isosurface representation by collapsing leaf nodes into pseudo-leaf nodes. It controls the trade-off between geometric fidelity and rendering performance during volume rendering.

### [Sample-based Simplification](7814-sample-based-simplification.md)
Sample-based simplification reduces geometric complexity during volume rendering by selectively discarding internal triangles while preserving boundary triangles. Unlike domain-based simplification, which resamples the spatial domain via edge collapses, this approach removes geometric primitives directly based on a precomputed importance metric. It is designed for the HAVS volume rendering system, allowing interactive performance by dynamically adjusting the number of rendered internal triangles during interaction.

### [Isosurface Simplification via Persistence](8470-isosurface-simplification-via-persistence.md)
Isosurface Simplification via Persistence is a mesh simplification technique for topological objects modeled as meshes, used for noise removal and feature selection in volume visualization. It addresses the problem of identifying and removing insignificant topological features based on their persistence. It builds on contour spectrum concepts by using enclosed volume and surface area as quantitative aids for noise removal, distinguishing it from raw histogram analysis.

### [Vertex Clustering Simplification](9046-vertex-clustering-simplification.md)
Vertex Clustering is a technique for precomputing static levels of detail (LOD) for large datasets, primarily used in out-of-core visualization systems where memory constraints necessitate simplified representations. It differs from error-driven edge-collapse methods by using a fixed spatial grid to merge vertices, and is used for creating multiresolution representations of isosurfaces.

### [Triangular Mesh Simplification](9103-triangular-mesh-simplification.md)
Triangular Mesh Simplification reduces mesh density to improve rendering performance while preserving the overall geometric shape. In the context of volume rendering, it is applied to isosurfaces extracted from volume data to enable real-time interactivity.

### [Streaming Simplification Algorithm](14448-streaming-simplification-algorithm.md)
The Streaming Simplification Algorithm is an out-of-core method for simplifying large tetrahedral meshes by processing them sequentially in small, fixed-size in-core buffers, thereby minimizing memory usage while preserving mesh topology and scalar field data. It differs from in-core methods by using a coherent, I/O-efficient disk layout and a single-pass streaming approach that outputs a simplified mesh in the same streaming format, ensuring the output remains coherent for downstream processing such as isosurface extraction or compression. Unlike priority-queue-based simplification which can lock homogeneous regions, this method uses a randomized edge collapse strategy to spread simplification and avoid local minima, while employing a specialized quadric error metric and conjugate gradient solver for numerical stability.

### Vertex Welding
Vertex Welding is a post-processing step that reduces the number of vertices by merging those that are closer than a tolerance threshold, without changing the number of faces [S4, unofficial]. It computes the distance from each vertex to the first vertex, sorts vertices by this distance using radix sort, and iterates through sorted vertices; if a vertex is not yet assigned, it assigns it to a new unique index [S4, unofficial]. Subsequent vertices within the tolerance range of the current vertex's distance are checked; if their Euclidean distance to the current vertex is less than `tol` (0.00001), they are assigned to the same new index [S4, unofficial]. All triangle indices are remapped using the `old2new` mapping array [S4, unofficial]. If no vertices are merged, the function frees temporary memory and returns the original vertex count [S4, unofficial].

### Degenerate Tetrahedron Removal
Degenerate Tetrahedron Removal eliminates degenerate tetrahedra from a mesh to avoid numerical instability in circum-center calculations and to prevent rendering holes, motivated by their small volume relative to neighbors [S5, unofficial]. Degeneracy is quantified by aspect ratio (minimum height divided by maximum edge length) [S5, unofficial]. Tetrahedra are classified by the number of large dihedral angles: needles (none), spindles (one), slivers (two), and caps (three) [S5, unofficial]. Needles are removed by collapsing the shortest edges [S5, unofficial]. Spindles are handled by splitting the edge opposite the large angle, then collapsing the shortest edges [S5, unofficial]. Slivers are handled by introducing a new vertex that subdivides both edges containing the large angles, then collapsing the resulting shortest edge [S5, unofficial]. Caps are handled by introducing a new vertex in the face opposite to the three angles, then collapsing the resulting shortest edge [S5, unofficial]. Circum-center calculation is unstable if the denominator is close to zero, which occurs if the tetrahedron is nearly degenerate [S5, unofficial]. Unlike QSplat which uses vertices directly, this method derives leaf nodes from tetrahedra (Solid) or triangles (Shell) to define bounding spheres and normals [S5, unofficial].

### Triangle Mesh with Post-processing
This is a low-quality triangle mesh format storing geometric vertices, texture coordinates, and faces, post-processed for cache efficiency, without per-vertex appearance parameters [S6]. The high-quality mesh from BakedSDF is simplified using the vertex cluster algorithm in the space contracted by Mip-NeRF-360's contraction function with a voxel size hyperparameter of 0.01 [S6]. The mesh is then post-processed by vertex order optimization to allow higher cache hit rates for accessing neighboring triangles [S6].

### Interpretational Complexity
This visualization technique uses a layered approach to introduce interpretational complexity, contrasting a low-detail underpainting with a high-detail top layer to reinforce attention [S7]. Data element locations are triangulated, surface properties are set to data attributes, and qslim is used to reduce face count to 3% of the original using quadric error metric [S7]. A Voronoi diagram of the simplified mesh is computed using qhull to identify regions of rapid change (small regions) vs homogeneous areas (large regions) [S7]. Voronoi regions are partitioned into two sets: S0 (large regions, low spatial frequency) and S1 (small regions, high spatial frequency) based on area threshold relative to the largest region [S7]. S0 is rendered as smooth shaded polygons with vertex colors based on data attributes, then painted with sparse dry brush strokes at the center and vertices of each region [S7]. S1 is rendered using the common painting algorithm with full coverage, using wet brush strokes to contrast with the dry brush strokes of S0 [S7].

### Glyph Aligner LOD Pipeline
This pipeline reduces high-resolution 3D scanned glyph meshes (100,000+ vertices) for Level-of-Detail (LOD) rendering in VR while preserving surface appearance via normal maps [S8]. The user aligns the 3D scanned glyph using mouse-based camera and object trackball controls to associate 'forward' and 'up' directions with the scan [S8]. The aligned mesh is passed to an automated Blender3D Python script which decimates the mesh to varying degrees [S8]. A UV map is created using Blender’s 'Smart UV Project' algorithm [S8]. Normals are stored based on the original geometry [S8]. For each LOD mesh, differences between original normals and decimated mesh normals are baked into a LOD-specific normal map [S8]. This reduces vertex count by three orders of magnitude while preserving detail [S8].

### Geometric Moment Surface Simplification
Geometric Moment Surface Simplification is a surface simplification technique that uses geometric moments of the surface or volume as a global metric to measure similarity between the original and simplified mesh, preserving global shape better than local metrics [S9, unofficial]. The geometric moments of order $k_1+k_2+k_3$ for the surface $S$ of object $P$ are defined as:
$$ m_{k_1k_2k_3} = \frac{1}{\text{Area}(S)} \iint_S (x^{k_1} y^{k_2} z^{k_3}) dS $$
The similarity metric $SMD$ between original surface $S$ and simplified surface $S'$ is defined using the sum of squared differences of moments up to order $M$:
$$ SMD = \sum_{p=0}^{M} \sum_{q=0}^{M} \sum_{r=0}^{M} \left( m_{k_1k_2k_3}(S,P) - m_{k_1k_2k_3}(S',P) \right)^2 $$
where $M$ is the maximum order of moments used [S9, unofficial]. Unlike local metrics or area/volume difference metrics which are low-level, geometric moments carry more spatial information about the global shape of the surface [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm is iterative, with each iteration scanning a fraction of edges (`edgeFraction`), solving QEFs, and updating the mesh [S3, unofficial]. The complexity per iteration is roughly $O(E \cdot f)$ where $E$ is the number of edges and $f$ is the fraction sampled [G].
*   **Memory Complexity:** Requires buffers for edges, collapse data, and triangle buffers [S3, unofficial]. The source notes that the mesher consumes about double memory in 64-bit mode if the object size exceeds <1023, 1023, 511> on the x, y, or z axes due to a 32-bit format limitation [S1, unofficial].
*   **Measured Performance:** The method is designed for real-time interactivity [S1, unofficial]. The GPU-based variant trades absolute optimality for speedups on GPU hardware [S3, unofficial].
*   **Strengths:** Preserves topology, minimizes geometric error using QEM, handles sharp features via angle constraints, and can be parallelized [S1, S3, unofficial].
*   **Limitations:** Vertex range limit of $2^{20}$ (approx 1M) due to packed 64-bit vertex format [S1, unofficial]. Hub formation can occur if collapses create vertices with very high degree, mitigated by penalty terms [S3, unofficial].
*   **When to use:** When real-time rendering of isosurfaces is required and the mesh is too large [S1, unofficial].

## Background
Mesh simplification via edge collapse and Quadric Error Metrics was popularized by Garland and Heckbert [S4, unofficial] (referenced via Work by MyMiniFactory in [S4, unofficial]). The specific implementation details described here are derived from the `fast_dual_contouring` repository [S3, unofficial] and the `zmesh` library [S1, unofficial]. The method is widely used in volume rendering pipelines to extract and simplify isosurfaces from high-resolution volume data, such as in the HAVS system [S1, unofficial] and for rendering large-scale voxel meshes [S1, unofficial].

## Sources
[S1] seung-lab/zmesh, https://github.com/seung-lab/zmesh, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] nickgildea/fast_dual_contouring, https://github.com/nickgildea/fast_dual_contouring, fetched 2026-10-26 (unofficial)
[S4] TRTUZ8/TRTUZ8.github.io, https://github.com/TRTUZ8/TRTUZ8.github.io, fetched 2026-10-28 (unofficial)
[S5] PDF TetSplat: Real-time Rendering and Volume Clipping of Large ... - Museth, https://ken.museth.org/Publications_files/Museth-Lombeyda_VIS04.pdf, fetched 2026-10-28 (unofficial)
[S6] MixRT: Mixed Neural Representations For Real-Time NeRF Rendering, https://doi.org/10.1109/3dv62453.2024.00087, fetched 2026-10-27
[S7] Engaging viewers through nonphotorealistic visualizations, https://doi.org/10.1145/1274871.1274886, fetched 2026-10-28
[S8] Artifact-Based Rendering: Harnessing Natural and Traditional Visual Media for More Expressive and Engaging 3D Visualizations, https://doi.org/10.1109/tvcg.2019.2934260, fetched 2026-10-26
[S9] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
