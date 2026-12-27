# Marching Tetrahedra and Decomposition

Also called: Marching Tetrahedra algorithm

## Overview
Marching Tetrahedra is an isosurface extraction algorithm that operates on a tetrahedral domain rather than a cubic grid, enabling the processing of scattered data that standard Marching Cubes cannot handle [S1, abstract only]. It resolves topological ambiguities inherent in cubic voxel decomposition by using the asymptotic decider, which incorporates functional scalar information rather than relying solely on positional data [S1, abstract only]. Unlike its sibling [Marching Cubes](23845-marching-cubes.md), which requires complex case handling to resolve ambiguous edges, Marching Tetrahedra simplifies topology through domain construction and connectivity determination [S1, abstract only].

## How it works
The method extracts an isosurface from volumetric data by constructing a tetrahedral mesh over the data domain and determining surface intersections within each tetrahedron [S1, abstract only][G].

### Inputs and Outputs
*   **Input:** A set of scattered 3D points with associated scalar values, or a structured grid converted to tetrahedra [S1, abstract only][G].
*   **Output:** A triangular mesh representing the isosurface at a specified threshold value [G].

### Data Structures
1.  **Tetrahedral Domain:** A collection of tetrahedra $\mathcal{T}$ [G]. Each tetrahedron $T_i$ is defined by four vertices $V_0, V_1, V_2, V_3$ [G].
2.  **Scalar Field:** A mapping from each vertex index to a scalar value $f(V_k)$ [G].
3.  **Connectivity Graph:** Stores adjacency between tetrahedra to ensure consistent surface generation across shared faces [G].

### Steps
1.  **Construct Tetrahedral Domain:** Generate the initial tetrahedral mesh using the Delaunay tetrahedrization algorithm [S1, abstract only]. This ensures that the tetrahedra fill the convex hull of the input points without overlapping interiors [G].
2.  **Resolve Topological Ambiguities:** During domain construction, resolve ambiguities using the **asymptotic decider** [S1, abstract only]. The **asymptotic decider** incorporates functional information (scalar values) to determine connectivity, whereas the **sphere criterion** considers only positional information [S1, abstract only]. Specifically, the construction is based on whether or not connecting vertices are joined by a component of the hyperbolic arc [S1, abstract only]. This step ensures that the topological interpretation of the scalar field is consistent with the underlying data function [S1, abstract only].
3.  **Interpolate Scalar Values:** Perform linear trivariate interpolation through the tetrahedral domain [S1, abstract only]. For any point $P$ inside a tetrahedron with vertices $V_i$ and values $f_i$, the value $f(P)$ is computed as:
    $$ f(P) = \sum_{i=0}^{3} w_i f_i $$
    where $w_i$ are the barycentric coordinates of $P$ within the tetrahedron [G].
4.  **Extract Isosurface:** For each tetrahedron $T$:
    a. Evaluate the scalar value $f(V_k)$ at each of the four vertices [G].
    b. Determine the sign of each vertex relative to the isosurface threshold $\tau$ (i.e., $s_k = \text{sign}(f(V_k) - \tau)$) [G].
    c. Identify the edges where the sign changes (intersections) [G].
    d. Determine connectivity based on the hyperbolic arc components to connect intersection points into triangles [S1, abstract only].
    e. Compute the exact intersection point $I$ on an edge between vertices $V_a$ and $V_b$ using linear interpolation:
    $$ I = V_a + \frac{\tau - f(V_a)}{f(V_b) - f(V_a)} (V_b - V_a) $$
    f. Generate triangles from the intersection points [G].

### Parameters
*   **Threshold ($\tau$):** The scalar value defining the isosurface [G].
*   **Error Tolerance:** Not given in the sources.

### Edge Cases and Pitfalls
*   **Scattered Data:** The method is specifically designed for scattered data [S1, abstract only]. If the input is a regular grid, it must first be tetrahedralized, which may introduce non-uniform cell sizes [G].
*   **Ambiguity Resolution:** Using the sphere criterion instead of the asymptotic decider may lead to topological inconsistencies because it ignores the scalar field's functional behavior [S1, abstract only].
*   **Precision:** Linear interpolation assumes the scalar field is piecewise linear within each tetrahedron. Sharp features may be smoothed [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_tetrahedra(points, values, threshold):
    # 1. Construct Tetrahedral Domain
    tet_mesh = delaunay_tetrahedrization(points) # [G]

    # 2. Resolve Topological Ambiguities
    # Uses asymptotic decider based on hyperbolic arc connectivity
    resolve_ambiguities_asymptotic(tet_mesh, values) # [S1, abstract only]

    triangles = []
    for tet in tet_mesh:
        # 3. Interpolate & 4. Extract Isosurface
        signs = [sign(values[v] - threshold) for v in tet.vertices]
        intersections = []
        for edge in tet.edges:
            if signs[edge.v1] != signs[edge.v2]:
                # Linear interpolation on edge
                t = (threshold - values[edge.v1]) / (values[edge.v2] - values[edge.v1])
                p = lerp(points[edge.v1], points[edge.v2], t)
                intersections.append(p)
        # Connect intersections based on hyperbolic arc topology
        tri = connect_intersections(intersections, tet.topology)
        triangles.extend(tri)
    return triangles
```

## Subtopics

### [Error Analysis via Marching Tetrahedra](1308-error-analysis-via-marching-tetrahedra.md)
Error Analysis via Marching Tetrahedra evaluates the geometric and topological approximation error when fusing child tetrahedra into a parent in a multiresolution hierarchy. It ensures that coarser representations preserve isosurface geometry within a user-defined tolerance by tying the error metric to topological consistency.

### [Subgrid Marching Tetrahedra](1737-subgrid-marching-tetrahedra.md)
Subgrid Marching Tetrahedra recovers a manifold, intersection-free triangle mesh from a tetrahedral grid by allowing arbitrary integer intersection counts per edge. Unlike standard methods that assume at most one intersection per edge, this variant captures fine features and thin sheets by defining connectivity based on multiple surface patches within a single cell.

### [Marching Cubes Tetrahedron Decomposition](9029-marching-cubes-tetrahedron-decomposition.md)
Marching Cubes Tetrahedron Decomposition resolves Marching Cubes ambiguities by decomposing each voxel cube into six tetrahedra and applying a 16-case lookup table. It generates fewer triangles and executes faster than the 5-tetrahedra alternative, with lower radius, area, and volume error.

### [TetraSDF Marching Tetrahedra Extraction](13238-tetrasdf-marching-tetrahedra-extraction.md)
TetraSDF Marching Tetrahedra Extraction extracts a triangular mesh from a trained Signed Distance Function (SDF) neural network using analytic isosurface extraction on a multi-resolution tetrahedral grid. It operates directly on the continuous neural network output rather than pre-computed discrete values, enabling high-fidelity reconstruction from implicit representations.

### [4D Cell Complex Slicing](19605-4d-cell-complex-slicing.md)
4D Cell Complex Slicing extracts the 3D cross-section of a 4D object represented as a Cell Complex against a slicing hyperplane. It reduces primitive count by processing polytopes directly without intermediate tetrahedralization, maintaining a hierarchical structure of vertices, edges, faces, and cells.

### [TetWeave](23285-tetweave.md)
TetWeave is a differentiable isosurface extraction method that jointly optimizes the placement of an unstructured tetrahedral grid and directional signed distance functions to reconstruct watertight meshes from point clouds. It generates the support grid on-the-fly via Delaunay triangulation, avoiding the memory consumption and self-intersection issues of fixed grids.

### Saturated Hierarchical Tetrahedral Extraction
Saturated Hierarchical Tetrahedral Extraction is a technique for extracting conforming meshes from a hierarchy of tetrahedra based on error saturation [S2].
*   **Steps:** Assign all tetrahedra in the same cluster the same error value (the maximum of their original errors). Saturate the approximation error of each tetrahedron to be $\ge$ the error of its children. During extraction, if a tetrahedron is refined, all tetrahedra in its cluster are refined [S2].
*   **Pitfall:** Consistency is not guaranteed when extracted at variable LOD [S2].
*   **Comparison:** Saturated HT meshes have slightly more tetrahedra than standard HT for uniform LOD, but computing times are identical [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles scattered data naturally; resolves topological ambiguities using the asymptotic decider; produces manifold surfaces [S1, abstract only].
*   **Limitations:** Delaunay tetrahedrization is required for domain construction; mesh quality depends on input point distribution [S1, abstract only][G].
*   **When to Use:** When data is scattered or unstructured; when topological correctness is critical and cubic ambiguities are problematic [S1, abstract only].
*   **When Not to Use:** Not given in the sources.

## Background
The Marching Tetrahedra algorithm was proposed as an alternative to Marching Cubes for 3D image modeling, particularly for biomedical research, medical therapy, and surgery planning [S1, abstract only]. It was introduced to handle scattered data that cannot be accepted by the cubic Marching Cubes algorithm [S1, abstract only]. The method uses Delaunay tetrahedrization to construct the domain and the asymptotic decider to resolve topological ambiguities [S1, abstract only].

## Sources
[S1] 3D image modeling based on data-dependent tetrahedrization, https://doi.org/10.1117/12.364092, fetched 2026-10-26 (abstract only)
[S2] Multiresolution tetrahedral meshes: an analysis and a comparison, https://doi.org/10.1109/smi.2002.1003532, fetched 2026-10-26
