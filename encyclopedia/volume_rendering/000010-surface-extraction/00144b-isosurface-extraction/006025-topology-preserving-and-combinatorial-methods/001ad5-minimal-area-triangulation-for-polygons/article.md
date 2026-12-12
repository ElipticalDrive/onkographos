# Minimal Area Triangulation for Polygons

Also called: Minimal Area Triangulation, Minimal Area Triangulation of Isopolygons, Polygon Triangulation

## Overview
Minimal Area Triangulation is a method for generating a two-manifold triangular mesh from a simple closed 3D polygon (an "isopolygon") by finding the triangulation with the minimal total surface area [S1, unofficial]. It solves the problem of connecting vertices on the boundary of convex octree nodes into a coherent surface [S3, unofficial]. It sets itself apart from siblings like [Convex Contouring with Decision Trees](1201-convex-contouring-with-decision-trees.md) and [Isosurface Extraction with Topological Optimization](2132-isosurface-extraction-with-topological-optimization.md) by explicitly optimizing for global area minimality via dynamic programming rather than local geometric heuristics or topological constraints alone [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A simple closed 3D polygon $P$ defined by an ordered sequence of $n$ vertices $p_1, p_2, \dots, p_n$. The polygon lies on the boundary of a convex body (typically an octree node) [S1, unofficial].
*   **Output:** A list of triangles forming the minimal area triangulation of $P$ [S3, unofficial].

**Data Structures:**
*   **Vertices:** An array of 3D points $p_i \in \mathbb{R}^3$.
*   **DP Table $M$:** A 2D array of size $n \times n$ storing the minimal area $M(i, j)$ for sub-polygons [S1, unofficial].
*   **Split Table $K$:** A 2D array of size $n \times n$ storing the index $k$ that minimized the area for each sub-polygon, used for reconstruction [S1, unofficial].

**Formulas:**
Let $A(i, j, k)$ be the area of the triangle formed by vertices $p_i, p_j, p_k$ [S1, unofficial]. The area of a triangle with vertices $\mathbf{a}, \mathbf{b}, \mathbf{c}$ is calculated as:
$$ A(i, j, k) = \frac{1}{2} \| (\mathbf{p}_j - \mathbf{p}_i) \times (\mathbf{p}_k - \mathbf{p}_i) \| $$
where $\times$ denotes the cross product and $\| \cdot \|$ denotes the Euclidean norm [S1, unofficial].

The minimal area $M(i, j)$ for the sub-polygon defined by vertices from index $i$ to $j$ (inclusive, in cyclic order) is defined recursively [S1, unofficial]:
$$
M(i, j) = 
\begin{cases} 
0 & \text{if } i = j \\
0 & \text{if } i = j + 1 \bmod n \\
\min_{k \in (j, i)} \{ M(i, k) + M(k, j) + A(i, j, k) \} & \text{otherwise}
\end{cases}
$$
Here, $k \in (j, i)$ denotes the set of indices strictly between $j$ and $i$ in the cyclic order of the polygon vertices [S3, unofficial].

**Algorithm Steps:**
1.  **Check for Cofacial Vertices:** Determine if all vertices of the polygon lie on the same cube face (are cofacial) [S2, unofficial].
    *   If yes, perform a fan triangulation from the centroid to avoid introducing edges on the cube face [S2, unofficial].
    *   If no, proceed to dynamic programming [S1, unofficial].
2.  **Initialize DP Tables:** Initialize $M(i, j) = 0$ for all $i, j$ where $i=j$ or $i=j+1 \bmod n$. Initialize $K(i, j)$ to undefined [S1, unofficial].
3.  **Compute Minimal Areas:** Iterate through sub-polygon lengths $len$ from 2 to $n-1$. For each starting index $i$, calculate $j = (i + len) \bmod n$ [S1, unofficial].
    *   Iterate through all possible split vertices $k$ between $j$ and $i$ (cyclically) [S1, unofficial].
    *   Calculate cost $C = M(i, k) + M(k, j) + A(i, j, k)$ [S1, unofficial].
    *   If $C < M(i, j)$, update $M(i, j) = C$ and store $K(i, j) = k$ [S1, unofficial].
4.  **Reconstruct Triangles:** Start at entry $M(1, 2)$ (mapped to $M(0, n-1)$ in 0-based indexing) and iteratively follow the stored $k$-values to obtain the triangles [S1, unofficial].
    *   Use a stack or recursion to process ranges $(i, j)$ [S1, unofficial].
    *   If $j = i+1 \bmod n$, the edge is a boundary edge; do not create a triangle [S1, unofficial].
    *   Otherwise, retrieve $k = K(i, j)$ [S1, unofficial].
    *   Add triangle $(i, j, k)$ to the output list [S1, unofficial].
    *   Push sub-ranges $(i, k)$ and $(k, j)$ onto the stack [S1, unofficial].
5.  **Map Indices:** Map the triangle indices returned by the reconstruction back to the original polygon vertex indices and add to the final triangle list [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def minimal_area_triangulation(vertices):
    """
    vertices: List of 3D points [p1, p2, ..., pn]
    Returns: List of triangles, each triangle is a tuple of 3 vertex indices
    """
    n = len(vertices)
    if n < 3:
        return []

    # Check for cofacial vertices: all vertices lie on the same cube face [S2, unofficial]
    if is_cofacial(vertices):
        centroid = [sum(v[i] for v in vertices) / n for i in range(3)]
        triangles = []
        for i in range(n):
            # Fan triangulation connecting each polygon edge to the centroid
            triangles.append((i, (i + 1) % n, n))
        return triangles

    # Initialize DP tables [S1, unofficial]
    M = [[0.0] * n for _ in range(n)]
    K = [[-1] * n for _ in range(n)]

    # Compute minimal areas [S1, unofficial]
    for length in range(2, n):
        for i in range(n):
            j = (i + length) % n
            min_val = float('inf')
            best_k = -1
            # Iterate k strictly between i and j in cyclic order [S3, unofficial]
            k = (i + 1) % n
            while k != j:
                area = triangle_area(vertices[i], vertices[j], vertices[k])
                val = M[i][k] + M[k][j] + area
                if val < min_val:
                    min_val = val
                    best_k = k
                k = (k + 1) % n
            M[i][j] = min_val
            K[i][j] = best_k

    # Reconstruct triangles [S1, unofficial]
    triangles = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j == (i + 1) % n:
            continue
        k = K[i][j]
        triangles.append((i, j, k))
        stack.append((i, k))
        stack.append((k, j))
    return triangles

def triangle_area(p1, p2, p3):
    v1 = [p2[i] - p1[i] for i in range(3)]
    v2 = [p3[i] - p1[i] for i in range(3)]
    cross = [v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0]]
    return 0.5 * (cross[0]**2 + cross[1]**2 + cross[2]**2)**0.5

def is_cofacial(vertices):
    # Standard check: all vertices satisfy the plane equation of a cube face [G]
    # Simplified for this implementation: returns False to proceed with DP
    return False
```

**Parameters:**
*   $n$: Number of vertices in the polygon. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Cofacial Vertices:** If vertices lie on the same cube face, standard triangulation might create edges on the face, causing artifacts. Detected via `IsoVertex::CoFacial`, handled by fan triangulation from the centroid [S2, unofficial].
*   **Self-Intersections:** The method finds the minimal area *triangulation*, not necessarily the minimal area *surface*. Self-intersections are not theoretically guaranteed to be absent, though they are not observed in practice [S3, unofficial].
*   **Precision:** Floating-point errors in area calculations can affect the choice of $k$ in dynamic programming. Use stable comparison or epsilon thresholds if necessary [G].

## Subtopics

### [Fuchs-Kedem-Uselton Contour Method](1780-fuchs-kedem-uselton-contour-method.md)
The Fuchs-Kedem-Uselton Contour Method is a topology-preserving isosurface extraction technique that generates a minimum-area triangular mesh from volume data by connecting contours across adjacent slices. It differs from its siblings, such as [Merging Triangulations](3936-merging-triangulations.md) or [Monotone Meshing](18696-monotone-meshing.md), by explicitly formulating the inter-slice connection problem as a minimum-cost cycle search in a directed-toroidal graph, guaranteeing a globally optimal surface area for the triangulated band between two contours.

### [Merging Triangulations](3936-merging-triangulations.md)
Merging Triangulations is the final assembly step in hierarchical surface reconstruction methods that use adaptive clustering and piecewise polynomial approximation. It combines individual optimal triangulations generated for separate cluster regions into a single triangulation by filling the gaps along cluster boundaries defined by a BSP tree hierarchy. Unlike methods that operate directly on raw data points, this approach exploits the connectivity of the clustering hierarchy to stitch pre-computed triangulations. It is distinguished from sibling methods by its reliance on a reverse-order subdivision process and its specific handling of boundary polygons to maintain geometric consistency across cluster interfaces.

### [Complex Pressure Field Visualization](10459-complex-pressure-field-visualization.md)
Complex Pressure Field Visualization is a technique for visualizing simulated acoustics by rendering "valley surfaces" to represent node regions (areas of sound cancellation) in complex-valued sound pressure fields obtained from Finite Element Method (FEM) simulations. It solves the problem of analyzing wave behavior and sound properties in rooms by highlighting minima that persist over time or allowing selective slicing-plane based visualizations. It sets itself apart from general isosurface methods by specifically targeting the complex-valued nature of acoustic eigenmodes, using mesh voxelization and boolean operations to accumulate and intersect node structures across time steps.

### [Monotone Meshing](18696-monotone-meshing.md)
Monotone meshing is a surface extraction method that treats voxel boundary generation as a standard computational geometry problem: polygon triangulation. It decomposes the complex, potentially non-simple polygons formed by voxel contours into monotone sub-polygons and then triangulates them. It differs from its sibling [Merging Triangulations](3936-merging-triangulations.md) and [Fuchs-Kedem-Uselton Contour Method](1780-fuchs-kedem-uselton-contour-method.md) by explicitly leveraging sweep-line monotone decomposition to handle non-simple polygons (polygons with holes or self-intersections) that arise in voxel marching, whereas simpler methods often assume simple convexity or use different decomposition strategies. It builds on [Minimal Area Triangulation for Polygons](859-minimal-area-triangulation-for-polygons.md) by providing the triangulation step for the decomposed polygons.

#### Afront
Afront is a variant that uses Catmull-Rom spline for surface approximation on the voxelized grid [S4]. It is controlled by two main parameters: Rho ($\rho$), which controls triangulation size (reducing $\rho$ by half is roughly equivalent to reducing the maximum triangle size by half), and Eta ($\eta$), whose influence was not fully analyzed in the source [S4].

## Operating characteristics
*   **Time Complexity:** $O(n^3)$, where $n$ is the number of vertices in the polygon [S1, unofficial].
*   **Space Complexity:** $O(n^2)$ for the caching arrays $M$ and $K$ [S1, unofficial].
*   **Strengths:** Guarantees a globally optimal triangulation for the given polygon boundary in terms of area. Topologically robust for simple closed curves on convex bodies [S1, unofficial].
*   **Limitations:** Cubic time complexity makes it slow for polygons with many vertices. Does not guarantee a minimal area surface (only triangulation) [S3, unofficial]. Self-intersections are possible in theory, though rare in practice [S1, unofficial].
*   **When to Use:** When the polygon boundary is well-defined and simple (e.g., from octree extraction) and minimal area is a critical quality metric [S1, unofficial].
*   **When Not to Use:** For very large polygons where performance is critical, or for non-simple polygons (holes, self-intersections) without prior decomposition [S1, unofficial].

## Background
The method originates from unconstrained isosurface extraction on arbitrary octrees, where isopolygons are extracted from the boundaries of convex octree nodes [S1, unofficial]. It leverages results from differential geometry [MY80, MY82] regarding minimal area surfaces bounded by simple closed curves on convex bodies [S3, unofficial]. The algorithm itself is based on a dynamic programming approach described in [BS95] [S1, unofficial]. It is used for isosurface extraction from octree data structures [S1, unofficial].

## Sources
[S1] Unconstrained isosurface extraction on arbitrary octrees, https://doi.org/10.5555/1281991.1282009, fetched 2026-10-27 (unofficial)
[S2] mkazhdan/IsoSurfaceExtraction, https://github.com/mkazhdan/IsoSurfaceExtraction, fetched 2026-10-27 (unofficial)
[S3] Unconstrained Isosurface Extraction on Arbitrary Octrees, https://hhoppe.com/unconstrainediso.pdf, fetched 2026-10-30 (unofficial)
[S4] Verifiable Visualization for Isosurface Extraction, https://doi.org/10.1109/tvcg.2009.194, fetched 2026-10-26
