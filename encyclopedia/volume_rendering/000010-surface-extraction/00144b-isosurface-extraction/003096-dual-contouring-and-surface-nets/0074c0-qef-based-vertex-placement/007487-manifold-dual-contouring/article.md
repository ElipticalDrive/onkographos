# Manifold Dual Contouring

Also called: DC with topology-preserving vertex clustering, MDC, Manifold DC, PDF Manifold Dual Contouring, adaptive contouring with topology constraint

## Overview
Manifold Dual Contouring (MDC) is an isosurface extraction method that extends Dual Contouring to guarantee the generated mesh is a closed 2-manifold even under adaptive simplification [S1, S2]. It solves the topological defects (non-manifold vertices and edges) inherent in standard Dual Contouring on adaptive octree grids by introducing an octree-based topology-preserving vertex-clustering algorithm [S1, S4]. Unlike its siblings, it allows multiple contour components within a single octree cell and places no limit on the number of intersections per cell edge, enabling more aggressive simplification of complex or thin geometry [S1][S7, unofficial]. It differs from [Dual Contouring](778-dual-contouring.md) by enforcing manifoldness via Euler characteristic constraints during clustering, and from [Simplified Dual Contouring](1580-simplified-dual-contouring.md) by allowing independent simplification of multiple components within one cell [S1][S7, unofficial].

## How it works
MDC operates on a discretized domain (typically an octree) where each cell contains scalar values [S1]. It generates a mesh by placing one or more vertices inside each grid cell intersecting the isosurface, with positions determined by minimizing a Quadratic Error Function (QEF) built from Hermite data (intersection points and normals) [S1, S5]. The core innovation is the vertex clustering phase, which groups potential vertices and collapses them only if the resulting topology remains a manifold [S1].

### Inputs and Outputs
*   **Input:** An implicit function $\psi: \mathbb{R}^3 \to \mathbb{R}$ (typically a Signed Distance Function, SDF) defined on an octree grid. The function must be continuous and differentiable to provide gradients [S5].
*   **Output:** A triangle mesh representing the zero-level set $\psi(v) = 0$. The mesh is guaranteed to be a 2-manifold [S1].

### Data Structures
The method relies on an octree structure where each node may contain a list of vertices [S6, unofficial].
*   **MdcVertex:** Represents a candidate vertex. Fields include:
    *   `pos`: 3D position.
    *   `normal`: Unit normal vector.
    *   `qef`: The accumulated Quadratic Error Function data (matrix $M$ and vector $b$ as defined in [QEF-based vertex placement](23090-qef-based-vertex-placement.md)) [S1].
    *   `euler`: The local Euler characteristic contribution.
    *   `eis`: Edge intersection counts (internal and external).
    *   `face_prop2`: Boolean flag indicating if the vertex satisfies "Face Property 2" (manifold constraint check) [S6, unofficial].
    *   `parent`: Pointer to the parent vertex in the clustering hierarchy.
    *   `collapsible`: Boolean flag indicating if the vertex can be removed during simplification.
    *   `surface_index`: Identifier for the surface component this vertex belongs to.
*   **OctreeNode:** Contains `children` (array of 8 nodes), `vertices` (list of MdcVertex), `corners` (bitmask of sign changes at cell corners), and `size` (resolution level) [S6, unofficial].

### Algorithm Steps

1.  **Sampling (1D Points):** For every grid edge where the implicit function changes sign, compute the intersection point $p_e$ assuming linearity [S5].
    $$ p_e = \frac{\psi(p_{out}) p_{in} - \psi(p_{in}) p_{out}}{\psi(p_{out}) - \psi(p_{in})} $$
    where $p_{in}$ and $p_{out}$ are the grid vertices at the edge endpoints [S5].

2.  **Normal Calculation:** Compute the surface normal $n$ at each intersection point using the gradient of the implicit function [S6, unofficial]. For a grid spacing $H=1$:
    $$ n = \frac{1}{2H} [f(x+H,y,z)-f(x-H,y,z), f(x,y+H,z)-f(x,y-H,z), f(x,y,z+H)-f(x,y,z-H)]^T $$
    normalized to unit length [S6, unofficial].

3.  **Vertex Initialization (ConstructLeaf):** For each leaf cell:
    *   Sample $\psi$ at the 8 corners [S6, unofficial].
    *   If all corners have the same sign, return null (no surface) [S6, unofficial].
    *   Identify zero-crossing edges using a lookup table (e.g., `VerticesNumberTable`) [S6, unofficial].
    *   For each zero-crossing edge, create a temporary vertex candidate [S6, unofficial].
    *   Initialize the QEF for this candidate using the Hermite data ($p_e, n$) from the associated edges [S1].
    *   Calculate the local Euler characteristic and edge intersection counts for the initial configuration [S6, unofficial].

4.  **Recursive Clustering (ClusterCell):** Traverse the octree recursively from root to leaves [S6, unofficial]. For each internal node:
    *   Recursively process all 8 children [S6, unofficial].
    *   **Face Processing:** For each of the 6 faces of the node, call `ClusterFace` with the two child nodes sharing that face [S6, unofficial]. This propagates vertex information across boundaries [S6, unofficial].
    *   **Edge Processing:** For each of the 12 edges of the node, call `ClusterEdge` with the four child nodes sharing that edge [S6, unofficial].
    *   **Stray Vertex Handling:** Collect any vertices from children that were not assigned to a surface index (stray vertices) and assign them to a new surface index [S6, unofficial].

5.  **Vertex Clustering and Manifold Check:** For each surface index $i$ collected in the current node:
    *   Aggregate the QEFs, normals, edge intersection counts (`eis`), and Euler characteristics (`euler`) of all vertices $v$ belonging to index $i$ [S6, unofficial].
    *   Compute the combined Euler characteristic $\chi(S_v)$ using the formula:
        $$ \chi(S_v) = \sum_k \chi(S_{v_k}) - \frac{\sum_k e(S_{v_k})}{4} $$
        where $S_{v_k}$ are the components from child cells and $e(S_{v_k})$ is the number of internal edge intersections [S1].
    *   **Face Property 2 Check:** Verify that for every face of the cell, the number of intersections is either 0 or 2. If any face has a different count, the manifold constraint is violated for this cluster [S6, unofficial].
    *   **Collapsibility Decision:** A vertex cluster is marked `collapsible` if:
        1.  The QEF error is below a user-specified threshold [S1].
        2.  The combined Euler characteristic $\chi(S_v) = 1$ (disk-like topology) [S7, unofficial].
        3.  Face Property 2 is satisfied.
        4.  Edge intersection counts satisfy specific manifold conditions (Proposition 1 in [S1], implemented via `eis` checks in [S6, unofficial]).
    *   If collapsible, the cluster is reduced to a single representative vertex [S1]. The representative's position is found by solving the aggregated QEF $M v = b$ (see [QEF-based vertex placement](23090-qef-based-vertex-placement.md)) [S1]. The vertex's parent pointers are updated to maintain the hierarchy [S6, unofficial].

6.  **Triangle Generation (ProcessIndexes):** After clustering, traverse the octree again to generate indices [S6, unofficial].
    *   For each edge with sign changes, identify the four vertices associated with the four adjacent cells [S1].
    *   Select the appropriate vertex from the clustering hierarchy (traversing parent pointers to the root of the cluster) [S6, unofficial].
    *   Connect these vertices to form triangles. The topology of the triangles is determined by the sign changes at the cell corners and the selected vertices [S1][S6, unofficial].

### Parameters
*   **QEF Error Threshold:** A user-specified value controlling simplification. Vertices with error below this threshold are candidates for collapse [S1][S7, unofficial].
*   **EnforceManifold:** Boolean flag (default `true`) to toggle the manifold constraint checks [S6, unofficial].

### Edge Cases and Pitfalls
*   **Intersecting Polygons:** While MDC guarantees topological manifoldness, it does not guarantee geometric intersection-free meshes. Polygons may still intersect if Hermite data positions vertices poorly or if multiple vertices are placed in a cell [S1][S7, unofficial].
*   **Sharp Features:** MDC may fail to reproduce sharp features if the cell requires a single vertex for manifoldness but geometrically requires multiple vertices (e.g., a sharp crease) [S8, unofficial].
*   **Occupancy Fields:** MDC is not applicable to binary occupancy fields because it assumes linearity and requires gradients (normals), which are undefined or discontinuous in discrete occupancy data [S5].
*   **Performance:** Enforcing the manifold criterion adds negligible overhead compared to QEF operations in fast recursive implementations, but naive implementations may suffer from increased complexity [S7, unofficial].

## Subtopics

### [Manifold Dual Contouring - Index Processing and Triangle Generation](3699-manifold-dual-contouring-index-processing-and-triangle-gener.md)
This method handles the final mesh assembly by processing the vertices associated with the eight corners of an octree cell to generate triangle indices. It resolves connectivity by selecting the most appropriate vertex from a hierarchy of clustered vertices (parent pointers) and determines triangle topology based on the sign changes of the implicit function at the cell corners. It differs from its siblings, Edge Contouring and Face Contouring, by handling the specific logic of vertex selection and local triangle assembly within a single cell context, relying on the recursive traversal of those siblings to coordinate across adaptive boundaries.

### [Connectivity Generation via Recursive Traversal](7454-connectivity-generation-via-recursive-traversal.md)
This algorithm extracts the topological connectivity of a surface represented by an octree by enumerating the minimal edges intersected by the surface. It establishes a one-to-one relationship between surface patches and these minimal edges, serving as the connectivity generation phase for Manifold Dual Contouring. Unlike methods that rely on global optimization, it uses local recursive traversal to identify where surface patches should be formed, enabling the subsequent placement of dual nodes.

### Manifold Dual Contouring - Face Clustering
A variant implementation detail where face processing is explicitly handled during the recursive traversal [S6, unofficial]. If nodes on either side of a face are null, processing stops [S6, unofficial]. If either node is not a leaf, the algorithm recursively processes the 4 sub-faces using `TFaceProcFaceMask` [S6, unofficial]. It then processes the 4 edges of the face using `TFaceProcEdgeMask` and specific order arrays to ensure consistent vertex collection across the boundary [S6, unofficial].

### Subdivision for Manifoldness
A post-processing step used when MDC fails or is not applied [S9]. If non-manifold edges or vertices are detected, the involved cells are subdivided [S9]. If subdivision is forbidden (max depth reached), non-manifold vertices are duplicated to resolve the topology [S9]. This is an alternative to using MDC directly [S9].

### Zhang and Qian Dual Contouring
A modification of octree-based DC that categorizes cells into 31 topology groups based on face and body saddle points computed via trilinear representation [S2]. It introduces additional minimizer points within cells to preserve correct topology and applies Laplacian smoothing [S2]. It differs from standard MDC by using explicit topology group classification rather than Euler characteristic constraints during clustering [S2].

## Operating characteristics
*   **Time Complexity:** Dominated by QEF operations and recursive octree traversal [S7, unofficial].
*   **Memory Complexity:** Requires storing the octree structure and vertex hierarchies [S1].
*   **Performance:** On a 3 GHz Pentium with 2 GB RAM, clustering a 476,184-polygon model takes 5.76 seconds with the manifold criterion (vs 5.58 without) [S7, unofficial]. It runs approximately an order of magnitude faster than Attali's method on similar complexity isosurfaces [S1].
*   **Strengths:** Guarantees 2-manifold topology; preserves sharp features; allows extreme simplification of thin geometry; efficient off-line simplification via vertex tree revision [S1][S7, unofficial].
*   **Limitations:** Requires differentiable implicit functions (SDFs); may produce geometric intersections; struggles with sharp features if manifold constraints force vertex collapse [S1, S5][S8, unofficial].
*   **When to use:** Adaptive iso-surfacing of complex volumes where topological correctness is critical, such as in medical imaging or CAD [S7, unofficial].
*   **When not to use:** Binary occupancy fields or non-differentiable implicit functions [S5].

## Background
Manifold Dual Contouring was proposed by Scott Schaefer, Tao Ju, and Joe Warren, published in IEEE TVCG in 2007 [S1]. It extends the original Dual Contouring method by Ju et al. [3] to address the non-manifold issues that arise in adaptive settings [S4]. It is the first manifold-preserving criterion developed for octree-based vertex-clustering methods [S1]. The method builds on the Hermite data approach of Dual Contouring and the cycle-based vertex association of Dual Marching Cubes [S1].

## Sources
[S1] Manifold Dual Contouring, https://doi.org/10.1109/tvcg.2007.1012, fetched 2026-10-26
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S3] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S4] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S5] Occupancy-Based Dual Contouring, https://arxiv.org/abs/2409.13418v1, fetched 2026-10-26
[S6] proton2/Manifold-dual-contouring-Java, https://github.com/proton2/Manifold-dual-contouring-Java, fetched 2026-10-26 (unofficial)
[S7] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
[S8] A simple adversarial model for dual contouring, https://www.mattkeeter.com/blog/2023-04-23-adversarial/, fetched 2026-10-28 (unofficial)
[S9] Feature-Preserving Offset Mesh Generation from Topology-Adapted Octrees, https://doi.org/10.1111/cgf.14906, fetched 2026-10-26
