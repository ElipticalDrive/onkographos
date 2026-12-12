# Delaunay Triangulation
## Overview
Delaunay triangulation is the straight-line dual of the Voronoi diagram for a set of points $S$ [S1, unofficial]. It partitions the point set into simplices such that the circumcircle (2D) or circumsphere (3D) of each simplex contains no other points from $S$ [S1, unofficial]. It defines optimal meshes for a given set of points by maximizing the minimum angle of the mesh [S1, unofficial].

## How it works
**Inputs:** A finite set of points $S = \{p_1, \dots, p_n\}$ in $\mathbb{R}^d$ [G].
**Outputs:** A set of simplices forming the triangulation $Del(S)$ [G].
**Data Structures:** The triangulation is stored as an adjacency structure where each simplex references its vertices and neighbors; the dual Voronoi diagram is stored as a graph of cells and shared boundaries [G].
**Definitions:**
The Voronoi cell $V_i$ for site $p_i$ is the locus of points closer to $p_i$ than to any other point in $S$:
$$V_i = \{ x \in \mathbb{R}^d \mid \forall q \in S, \|x - p_i\| \leq \|x - q\| \}$$
It is the intersection of half-planes $H_{ij}$ defined by the perpendicular bisector between $p_i$ and $p_j$:
$$H_{ij} := \{ x \in \mathbb{R}^d \mid \|x - p_i\| \leq \|x - p_j\| \}$$
$$V_i = \bigcap_{j \neq i} H_{ij} \quad [S1, \text{unofficial}, unofficial]$$
The Voronoi diagram is the union of the boundaries of all Voronoi cells:
$$\text{Vor}(S) = \bigcup_{i=1}^n \partial V_i \quad [S1, \text{unofficial}, unofficial]$$
**Algorithm Steps:**
1. **Construct Voronoi Diagram:** Compute the regions $V_i$ for each point in $S$ [G].
2. **Identify Dual Edges:** For every pair $p_i, p_j \in S$, check if their Voronoi cells $V_i$ and $V_j$ share a common boundary edge (2D) or face (3D) [S1, unofficial].
3. **Connect Points:** If $V_i$ and $V_j$ share a boundary, add a straight-line edge between $p_i$ and $p_j$ in the Delaunay triangulation [S1, unofficial].
4. **Form Simplices:** In 2D, connect points $p_i, p_j, p_k$ if their pairwise Voronoi cells share a common vertex; in 3D, connect points if their cells share a common edge [G].
5. **Verify Empty Circumcircle Property:** Ensure that for every simplex $\sigma$, the circumcircle (2D) or circumsphere (3D) contains no other points from $S$ in its interior [S1, unofficial]. If violated, apply local edge flipping to restore the Delaunay property [G].
**Properties:**
* Two points $p_i$ and $p_j$ are connected by a straight line in the Delaunay triangulation if and only if their Voronoi polygons $V_i$ and $V_j$ share a common edge [S1, unofficial].
* Each edge in the Delaunay triangulation is associated with a circle touching the endpoints of the edge that does not contain any other points in $S$ [S1, unofficial].
* The circumcircle of each triangle in the Delaunay triangulation does not contain any other points in $S$ [S1, unofficial].
**Edge Cases and Pitfalls:**
* **Cocircularity/Cocosphericity:** If four or more points are cocircular (2D) or cocospheric (3D), the Delaunay triangulation is not unique [S1, unofficial]. The definition assumes general position (no four points cocircular) [S1, unofficial]. Standard implementations handle this by perturbing points or selecting a specific triangulation [G].
* **Precision:** Geometric predicates (incircle/circumsphere tests) are sensitive to floating-point errors [G]. Exact arithmetic or robust geometric predicates are required for correctness [G].

## Subtopics

### [Volumetric Snapping](13403-volumetric-snapping.md)
Volumetric Snapping is an algorithm that constructs an interpolating triangular mesh from a closed point cloud of arbitrary genus by voxelizing an intermediate Delaunay cover, triangulating the voxel surface, and snapping vertices to the nearest point in the cloud. It solves the problem of generating a watertight, manifold mesh from unstructured point data by using a voxel grid as a topological scaffold. What sets it apart from direct surface reconstruction methods (like Poisson Reconstruction) is its reliance on a boolean voxelization of a Delaunay-based barrier, ensuring topological correctness (watertightness) before geometric approximation. It differs from pure marching cubes by using the point cloud itself to define the geometry via snapping, rather than an implicit scalar field.

### Restricted Delaunay Triangulation
A triangulation of a point set $P$ on a surface $S$, constructed from the dual of the Voronoi diagram restricted to the surface [S2]. It is used to mesh implicit surfaces while preserving topology and providing good geometric approximation [S2]. A Voronoi face $V_\sigma$ is a restricted Voronoi face if it intersects the surface $S$ (i.e., $V_\sigma \cap S \neq \emptyset$) [S2]. The restricted Delaunay triangulation is defined as:
$$Del_{P|S} = \{\sigma \in Del_P \mid V_\sigma \cap S \neq \emptyset\}$$
where $Del_P$ is the Delaunay triangulation of point set $P$, $V_\sigma$ is the Voronoi face dual to simplex $\sigma$, and $S$ is the surface [S2]. The topological ball property ensures the restricted Delaunay triangulation is homeomorphic to the surface. It requires that each $k$-dimensional Voronoi face either does not intersect the surface or intersects it in a $(k-1)$-ball [S2]. If the sampling of $S$ is sufficiently dense, this condition is satisfied, and the triangulation provides an excellent approximation of the surface with theoretical bounds on geometric error and normal deviation [S2].

## Operating characteristics
**Time Complexity:** The computational complexity of building a Delaunay triangulation of $N$ points in 3D is $O(N)$ [S2]. In 2D, it is typically $O(N \log N)$ [G].
**Memory Complexity:** Memory usage scales linearly with the number of points and simplices, $O(N)$ [G].
**Strengths:** The method maximizes the minimum angle of the mesh, leading to well-shaped elements which are optimal for interpolation [S1, unofficial]. It is the dual of the Voronoi diagram, allowing efficient spatial queries [G].
**Limitations:** The construction is sensitive to the distribution of points, and highly anisotropic distributions can lead to poor quality elements [G]. Degenerate cases (cocircularity) require special handling [S1, unofficial].
**When to use:** Use the method when a high-quality, angle-optimized mesh is required for a given set of points, particularly for interpolation or surface approximation [S1, unofficial].
**When not to use:** Avoid the method when the point set is not in general position and robustness without exact arithmetic is critical, or when restricted surface meshing is required [S2].

## Background
Delaunay triangulation is named after Boris Delaunay, who introduced it in 1934 [G]. It is the straight-line dual of the Voronoi diagram, a concept introduced by Georgy Voronoi in 1908 [G]. The method is widely used in computer graphics, GIS, and computational geometry for mesh generation, terrain modeling, and surface reconstruction [G]. It is particularly valued for its optimality properties in mesh quality [S1, unofficial].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] Variational implicit surface meshing, https://doi.org/10.1016/j.cag.2009.03.016, fetched 2026-10-27
