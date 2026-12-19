# Ray-Tetrahedron Intersection


## Overview
Ray-tetrahedron intersection determines the entry and exit points of a ray with a tetrahedral cell, which is the fundamental primitive for rendering unstructured volumetric data [G]. It sets itself apart from sibling methods by operating on the simplest 3D simplex, requiring the handling of four planar faces and barycentric coordinate systems, unlike the single-plane tests of [Ray-Plane/Rectangle Intersection](6498-ray-plane-rectangle-intersection.md) or the triangle-based tests of [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) [G].

## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].
**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].
**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].

## Subtopics

### [Fast Convex Polygon Wrapper (FCPW) Accelerator](1664-fast-convex-polygon-wrapper-fcpw-accelerator.md)
The Fast Convex Polygon Wrapper (FCPW) Accelerator is a geometric query structure used within the `MeshQueryHandler` to process polygonal meshes. It provides accelerated queries for finding ray-tetrahedron edge intersections and computing closest-point projections on mesh surfaces. It sets itself apart from sibling methods by wrapping convex polygonal geometry into a single structure that supports both intersection finding and closest-point queries, which is utilized by the [Convex Polygon Falloff Function](10023-convex-polygon-falloff-function.md).

### [Plücker-based Tetrahedral Cell Intersection](1767-pl-cker-based-tetrahedral-cell-intersection.md)
This method determines the intersection of a directed ray with a tetrahedron using Plücker coordinates to represent the ray and tetrahedron edges, computing entry/exit points, faces, and barycentric coordinates. It sets itself apart from plane-intersection approaches by directly providing scaled barycentric coordinates from Plücker tests, avoiding division until the final normalization step. It outperforms Haines' algorithm and Moller/Trumbore-based algorithms in tested cases, particularly when precomputed quantities are available.

### [Point-in-Tetrahedron Test via Barycentric Coordinates](2591-point-in-tetrahedron-test-via-barycentric-coordinates.md)
Determines if a set of query points lies inside a set of tetrahedra by solving for barycentric coordinates. It processes points in chunks for memory efficiency.

### [Tetrahedron Face Extraction](3742-tetrahedron-face-extraction.md)
Computes the four planar faces (unit normals and distances to the origin) from a tetrahedron specified by its four vertices. It converts vertex-based geometry into half-space representations, differing from general polyhedral methods by operating directly on the simplest 3D simplex. Builds on [Ray-Tetrahedron Intersection](2525-ray-tetrahedron-intersection.md).

### [Skeleton Parameter Minimization for Ray Intersection](3975-skeleton-parameter-minimization-for-ray-intersection.md)
This method computes the intersection of a ray with a Scale-Invariant Integral Surface (SCALIS) primitive by minimizing the squared distance from the ray to the skeleton curve, normalized by the local radius, rather than solving the implicit surface equation directly. It sets itself apart from direct sphere-cone intersection approaches by reducing the problem to finding the root of a linear equation, offering superior numerical stability and lower computational cost.

### [Deformed element ray intersection](5148-deformed-element-ray-intersection.md)
This method determines the ray segments intersecting deformed finite elements where the mapping from a standard element shape to physical space is non-linear. It addresses the problem that a ray can intersect a deformed element in more than one segment and that an inverse map is required to evaluate scalar functions at points on the ray. It sets itself apart from linear tetrahedron intersection methods by handling higher-order polynomial mappings.

### [Mesh Shader Tetrahedron Intersection Optimization](5174-mesh-shader-tetrahedron-intersection-optimization.md)
This method optimizes the ray-tetrahedron intersection test by leveraging mesh shader wave intrinsics to share geometric data among the four vertices of a single tetrahedron. It reduces redundant memory loads by a factor of four and lowers the computational cost of the intersection routine to approximately 12 floating-point operations (FLOPs). Unlike naive implementations that load tetrahedron data independently for each vertex, this approach precomputes plane parameters in the mesh shader and computes final distances in the fragment shader, building on the standard Cyrus-Beck algorithm.

### [Raytracing Cell-Organized Irregular Volumes](5257-raytracing-cell-organized-irregular-volumes.md)
This method renders volumetric data defined by unstructured or irregular cell grids (such as tetrahedra or hexahedra) by traversing the cell structure along a ray. It solves the problem of efficiently visiting cells intersected by a ray in non-uniform geometries where regular grid acceleration structures are not applicable. It differs from sibling methods by explicitly handling the topological connectivity of irregular cells and managing concave dataset boundaries, which can cause rays to exit and re-enter the volume multiple times.

### [Point Calculus Faceted Solid Raycasting](18547-point-calculus-faceted-solid-raycasting.md)
A GPU-accelerated raycasting method for visualizing faceted solids (e.g., tetrahedrons, prisms) defined as a three-parameter set of points in 3D space using point calculus. It determines ray-solid intersections by solving systems of equations via the Newton method, specifically by fixing edge parameters of the solid's parametric equation to 0 or 1. Unlike standard analytic distance functions or triangle rasterization, this approach aims for a complete absence of visual artifacts on faceted solids by treating the solid as a continuous parametric volume. It is distinct from [Plücker-based Tetrahedral Cell Intersection](1767-pl-cker-based-tetrahedral-cell-intersection.md) by using iterative numerical solving of parametric systems rather than algebraic line-plane intersections, and from [Point-in-Tetrahedron Test via Barycentric Coordinates](2591-point-in-tetrahedron-test-via-barycentric-coordinates.md) by computing entry/exit intervals directly through parametric edge constraints rather than discrete containment tests.

### [Barycentric Tetrahedral Isosurface Ray Intersection](23653-barycentric-tetrahedral-isosurface-ray-intersection.md)
This method intersects a ray with an isosurface implicitly defined within a tetrahedral cell of an unstructured mesh using barycentric interpolation. It reduces the density constraint to a linear equation in the ray parameter $t$, distinguishing it from methods requiring quadratic solutions or explicit surface reconstruction.

### Subgrid-style Intersection Query
#### definition
- [S1, unofficial] An interface method that computes edge intersection t-values and normals for a tetrahedron in a subgrid context.
#### parameter
- [S1, unofficial] useRobust: bool, default false. Enables robust intersection computation when true [S1, unofficial].
- [S1, unofficial] recordNormals: bool, default true. When false, skips normal calculation to save computation [S1, unofficial].
#### layout
- [S1, unofficial] Input: std::array<Vector3,4> tet_positions (or tet_indices + positions). Output: std::array<std::vector<double>,6> edge_isect_ts and std::array<std::vector<Vector3>,6> edge_isect_normals. Each array has size 6, corresponding to the tetrahedron edges [S1, unofficial].
#### code
- [S1, unofficial] virtual void query_intersections(const std::array<Vector3,4>& tet_positions, std::array<std::vector<double>,6>& edge_isect_ts, std::array<std::vector<Vector3>,6>& edge_isect_normals, bool useRobust = false, bool recordNormals = true) = 0;

### Barycentric Region Ray-Tetrahedron Intersection
#### definition
- [S2, unofficial] A method that uses the geometric property that if a ray misses the first face (F3), it intersects the supporting plane in one of six regions defined by edge lines, determining potential entry/exit faces based on barycentric coordinates.
#### step
- [S2, unofficial] If the ray does not intersect F3 (V0V1V2), determine which of the six regions (A-F) on the supporting plane the intersection point lies in, based on barycentric coordinates.
- [S2, unofficial] Determine if the ray 'enters' the plane using the test: $\sum_{j=0}^2 (\pi_r \odot \pi_{3j}) > 0$, which is equivalent to the test $L \cdot N < 0$ where $N$ is the face normal.
- [S2, unofficial] Based on the region and ray direction, restrict potential entry/exit faces; e.g., entering in region (E) allows entry only through F1 (V2V3V0), entering in region (A) allows exit only through F0 (V3V2V1).
#### number
- [S2, unofficial] The modifications of Section 3.3 have a negative impact on performance compared to the optimized Section 3.2 algorithm.
#### comparison
- [S2, unofficial] This method is slower than the Section 3.2 algorithm because it requires computing all three products $\pi_r \odot \pi_{3j}$ and involves an involved examination of barycentric coordinates.

### Polyhedron-Tetrahedron Clipping
#### definition
- [S3, unofficial] Clips a polyhedron against four clip planes, effectively finding its intersection with a tetrahedron defined by those planes.
#### parameter
- [S3, unofficial] poly: The polyhedron to be clipped. The distances to the clip plane and bit flags in `poly.verts[...].orient` must be set prior to calling [S3, unofficial].
- [S3, unofficial] andcmp: A set of bit flags. Face `f` will be skipped if `andcmp & (1 << f)` evaluates to true [S3, unofficial].

### Point-in-Tetrahedron Test
#### definition
- [S4, unofficial] A geometric test to determine if a point P lies in the interior of a tetrahedron ABCD by evaluating the signs of determinants of sub-vectors formed by the tetrahedron's vertices and P.
#### step
- [S4, unofficial] Calculate the signed volume of the tetrahedron using one sixth of the determinant of the three vectors spanning it.
- [S4, unofficial] Compute Da, Db, Dc, and Dd as determinants of matrices formed by the other three vertices for each respective vertex (e.g., Da uses b, c, d).
#### formula
- [S4, unofficial] Da = det(Va) where Va = {b, c, d}; Db = det(Vb) where Vb = {a, c, d}; Dc = det(Vc) where Vc = {a, b, d}; Dd = det(Vd) where Vd = {a, b, c}

### Ray-casting Interior/Exterior Classification for Tetrahedral Meshes
#### definition
- [S5, unofficial] A method to classify tetrahedra in a volume mesh as interior or exterior to a closed surface by casting a ray from each tetrahedron's centroid and counting intersections with the surface mesh.
#### step
- [S5, unofficial] For each tetrahedron in the mesh, compute its centroid.
- [S5, unofficial] Cast a ray from the centroid in the specified direction against all triangles of the closed surface mesh.
- [S5, unofficial] Count only forward intersections where the intersection parameter t > 0.
- [S5, unofficial] Apply the parity test: if the total intersection count is odd, the tetrahedron is interior; if even, the tetrahedron is exterior.
- [S5, unofficial] Remove all tetrahedra classified as exterior (even hit count) from the mesh.
- [S5, unofficial] Rebuild adjacency structures for the remaining tetrahedra to maintain mesh consistency.
#### parameter
- [S5, unofficial] Ray direction: A fixed vector [1.0, 1e-4, 1e-8] used for all rays to minimize edge/vertex grazing ambiguities.
- [S5, unofficial] Intersection tolerance (epsilon): 1e-12, used for numerical stability in the Möller–Trumbore algorithm.
#### number
- [S5, unofficial] Volume accuracy: The computed volume of the interior mesh matches analytical values within 5% for a unit box and a unit sphere.

## Background
The intersection of rays with tetrahedra is a core component of volume rendering for unstructured meshes, enabling the traversal and integration of scalar fields defined on cell vertices [S1, unofficial]. Analytic tests for ray-tetrahedron intersection have been developed to efficiently determine intersection points, with methods like Plücker coordinates providing geometric tests for face orientation [S2, unofficial]. Subsequent developments introduced optimizations for specific hardware architectures, such as mesh shaders, to reduce redundant memory loads in parallel rendering pipelines [S1, unofficial]. The method is also foundational for volume meshing pipelines, where ray-casting is used to classify tetrahedra as interior or exterior to closed surfaces [S5, unofficial].

## Sources
[S1] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
[S2] Fast Ray–Tetrahedron Intersection using Plücker ..., https://users.uop.gr/~nplatis%20/files/PlatisTheoharisRayTetra.pdf, fetched 2026-10-29 (unofficial)
[S3] devonmpowell/r3d, https://github.com/devonmpowell/r3d, fetched 2026-10-27 (unofficial)
[S4] Robust Voxelization and Visualization by Improved Tetrahedral Mesh Generation, https://doi.org/10.48550/arxiv.2106.01326, fetched 2026-10-26 (unofficial)
[S5] Implement interior/exterior classification for tetrahedral meshes, https://github.com/mkofler96/KoFEM/pull/51, fetched 2026-10-29 (unofficial)
