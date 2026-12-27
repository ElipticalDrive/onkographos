# Delaunay Triangulation for Tetrahedral Representation

Also called: 3D Delaunay Triangulation, gDel3D-based Tetrahedralization

## Overview
Delaunay Triangulation for Tetrahedral Representation constructs a surface or volumetric mesh by defining tetrahedra from arbitrarily distributed 3D points [S2]. The method enforces the empty circumsphere property, ensuring that no input point lies within the interior of any tetrahedron's circumsphere [S2]. It solves the problem of generating a valid tetrahedral representation from unstructured sites, which is required by methods like [DCCVT](11862-local-convex-hull-lch.md) to accelerate computation on the GPU [S1]. It is distinguished from local convex hull approaches by relying on Delaunay triangulation rather than convex hull algorithms for surface construction [S1, S2].

## How it works
**Inputs:** A set of 3D points (sites) $P = \{p_1, p_2, \dots, p_n\}$ [S2].
**Outputs:** A tetrahedral mesh $T$ consisting of tetrahedra $\tau = (v_1, v_2, v_3, v_4)$ where vertices are drawn from the input point set and any newly inserted points during subdivision [S2].

**Data Structures:**
The mesh is stored as a list of tetrahedra, where each tetrahedron references four vertex coordinates [G].

**Algorithm Steps:**
1. **Initialization:** Define a super tetrahedron that encloses all input points $P$ [S2].
2. **Triangulation:** Construct the Delaunay triangulation of the points $P$ within the super tetrahedron [S2]. The algorithm enforces the empty circumsphere property: for any tetrahedron $\tau \in T$, the circumsphere of $\tau$ contains no other points from $P$ in its interior [S2].
3. **Subdivision:** If a point $p \in P$ is found to lie within the circumsphere of an existing tetrahedron $\tau$, $\tau$ is removed and replaced with new tetrahedra formed by connecting $p$ to the boundary faces of the resulting cavity [S2]. The shape of the super tetrahedron remains unchanged throughout the process [S2].
4. **Iteration:** In applications where the point set evolves, the triangulation is recomputed from scratch at every iteration [S1].

**Parameters:**
*   **Super Tetrahedron Size:** Must be large enough to enclose all input points; exact size is not given in the sources [S2].
*   **Implementation Library:** gDel3D is cited for GPU acceleration [S1]. Open3D is cited for CPU-based implementations [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Constrained Delaunay Triangulation (CDT):** Standard 3D Delaunay triangulation cannot tetrahedralize some special polyhedra (e.g., twisted prisms) without adding additional points or modifying surfaces [S2]. Determining if a given polyhedron can be tetrahedralized is NP-complete [S2].
*   **Computational Cost:** Computing the tetrahedral mesh for millions of points is computationally expensive when performed on the CPU, creating a processing bottleneck [S3, unofficial].
*   **Recomputation:** Incremental updates are not always used; recomputing from scratch is a common strategy for evolving point sets, with incremental updates noted as future work [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def delaunay_tetrahedralization(points):
    # [G] Standard Bowyer-Watson incremental insertion algorithm; sources do not provide pseudocode.
    # 1. Initialization: Define a super tetrahedron enclosing all points
    min_x, max_x = min(p[0] for p in points), max(p[0] for p in points)
    min_y, max_y = min(p[1] for p in points), max(p[1] for p in points)
    min_z, max_z = min(p[2] for p in points), max(p[2] for p in points)
    margin = max(max_x - min_x, max_y - min_y, max_z - min_z) * 100
    super_v = [
        (0, 0, margin),
        (margin, -margin, -margin),
        (-margin, -margin, -margin),
        (0, margin, -margin)
    ]
    super_tetra = {'v': super_v}
    mesh = [super_tetra]
    super_set = set(super_v)

    # 2 & 3. Insert points and enforce empty circumsphere
    for p in points:
        bad_tets = []
        for tet in mesh:
            if is_inside_circumsphere(tet['v'], p):
                bad_tets.append(tet)

        # Form cavity boundary faces
        boundary_faces = get_boundary_faces(mesh, bad_tets)

        # Remove bad tetrahedra
        mesh = [t for t in mesh if t not in bad_tets]

        # Create new tetrahedra from cavity faces to new point
        for face in boundary_faces:
            mesh.append({'v': [p, face[0], face[1], face[2]]})

    # 4. Remove tetrahedra connected to super tetrahedron vertices
    final_mesh = []
    for tet in mesh:
        if not any(v in super_set for v in tet['v']):
            final_mesh.append(tet)
    return final_mesh

def is_inside_circumsphere(vertices, p):
    # [G] Determinant test for circumsphere inclusion. Assumes positively oriented tetrahedron.
    # | x  y  z  x^2+y^2+z^2  1 |
    # | x1 y1 z1 x1^2+y1^2+z1^2 1 |
    # | x2 y2 z2 x2^2+y2^2+z2^2 1 |
    # | x3 y3 z3 x3^2+y3^2+z3^2 1 |
    # | x4 y4 z4 x4^2+y4^2+z4^2 1 |
    # If det > 0, p is inside.
    mat = [
        [p[0], p[1], p[2], p[0]**2 + p[1]**2 + p[2]**2, 1],
        [vertices[0][0], vertices[0][1], vertices[0][2], vertices[0][0]**2 + vertices[0][1]**2 + vertices[0][2]**2, 1],
        [vertices[1][0], vertices[1][1], vertices[1][2], vertices[1][0]**2 + vertices[1][1]**2 + vertices[1][2]**2, 1],
        [vertices[2][0], vertices[2][1], vertices[2][2], vertices[2][0]**2 + vertices[2][1]**2 + vertices[2][2]**2, 1],
        [vertices[3][0], vertices[3][1], vertices[3][2], vertices[3][0]**2 + vertices[3][1]**2 + vertices[3][2]**2, 1]
    ]
    return determinant_5x5(mat) > 0

def determinant_5x5(m):
    # [G] Standard cofactor expansion for 5x5 determinant
    if len(m) == 1: return m[0][0]
    if len(m) == 2: return m[0][0]*m[1][1] - m[0][1]*m[1][0]
    det = 0
    for j in range(len(m)):
        minor = [row[:j] + row[j+1:] for row in m[1:]]
        det += ((-1) ** j) * m[0][j] * determinant_5x5(minor)
    return det

def get_boundary_faces(mesh, bad_tets):
    # [G] Standard Bowyer-Watson: collect faces of bad tets not shared with another bad tet
    all_faces = []
    for tet in bad_tets:
        v = tet['v']
        faces = [(v[0], v[1], v[2]), (v[0], v[1], v[3]), (v[0], v[2], v[3]), (v[1], v[2], v[3])]
        all_faces.extend(faces)
    face_counts = {}
    for f in all_faces:
        key = tuple(sorted(f))
        face_counts[key] = face_counts.get(key, 0) + 1
    boundary = []
    for f, count in face_counts.items():
        if count == 1:
            boundary.append(f)
    return boundary
```

## Subtopics

### [Local Convex Hull (LCH)](11862-local-convex-hull-lch.md)
Local Convex Hull (LCH) is a surface reconstruction method that constructs triangular patches from volumetric data by estimating surfaces from local convexities, assuming the object is piecewise convex and surfaces are tightly connected. It solves the problem of discontinuous surfaces and holes common in simpler methods like Marching Cubes (MC) and Visual Hull Methods (VMC) by enforcing connectivity and continuity properties. LCH is distinguished from its sibling [Delaunay Triangulation for Tetrahedral Representation](9905-delaunay-triangulation-for-tetrahedral-representation.md) (specifically Local DT) by using a convex hull algorithm rather than Delaunay triangulation for local surface construction, offering a trade-off between processing time and shape detail preservation.

### [Parallel Voxel Carving for Multi-view Stereo](14743-parallel-voxel-carving-for-multi-view-stereo.md)
Parallel Voxel Carving is a scalable volumetric reconstruction algorithm for multi-view stereo that utilizes a GPU to simultaneously execute a large number of threads, each performing voxel carving to integrate depth maps with images from multiple views. It solves the problem of reconstructing large-scale, high-resolution 3D scenes (particularly aerial and outdoor urban environments) by converting semi-dense correspondences into view-dependent depth maps and projecting them into a voxel grid. Unlike direct mesh integration, which struggles with triangle intersections in parallel implementations, this method is inherently parallelizable. It differs from its sibling [Local Convex Hull (LCH)](11862-local-convex-hull-lch.md) by operating on a volumetric grid with explicit photo-consistency checks rather than local surface approximations, and it builds upon the [Delaunay Triangulation for Tetrahedral Representation](9905-delaunay-triangulation-for-tetrahedral-representation.md) to generate the initial depth meshes.

### Delaunay Tetrahedralization (CPU)
Future optimization involves replacing the CPU Delaunay implementation with a GPU-accelerated algorithm to reduce computation time [S3, unofficial]. Computing the tetrahedral mesh at each up-sampling level using a CPU-based Delaunay triangulation library (Open3D) is computationally expensive for millions of points, creating a bottleneck [S3, unofficial].

### Delaunay Tetrahedralization for Data Conversion
A data conversion technique used to create a smooth field from Gauss point data by converting the mesh to tetrahedral cells, avoiding non-physical stress distributions caused by extrapolation [S4]. The number of Gauss points per element is typically 8 in the examples provided [S4]. Extrapolating Gauss-point data to nodal points and averaging creates non-physical stress distributions because the stress field is not continuous across element boundaries [S4]. Extrapolation is difficult to implement for non-regular meshes [S4]. In a test mesh with 600 elements and 4800 Gauss points, Delaunay conversion yields 26,820 tetrahedral cells [S4]. Delaunay conversion results in a large increase in the number of cells compared to the original mesh, but ensures tetrahedral cells only and is independent of the data set and number of Gauss points [S4].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources. The number of tetrahedra can be significantly larger than the number of input points. For example, a mesh with 600 elements and 4800 Gauss points yields 26,820 tetrahedral cells, indicating a large increase in cell count [S4].
**Measured Performance:** Using a CPU-based library (Open3D) for millions of points creates a significant computational bottleneck [S3, unofficial]. GPU-accelerated implementations (gDel3D) are recommended to accelerate computation [S1].
**Strengths:**
*   Constructs a surface from arbitrarily distributed 3D points [S2].
*   Ensures tetrahedral cells only [S4].
*   Independent of the data set and number of Gauss points [S4].
*   Avoids non-physical stress distributions associated with extrapolation [S4].
**Limitations:**
*   Computationally expensive for large point sets, especially on CPU [S3, unofficial].
*   Cannot tetrahedralize some special polyhedra without additional points or modification (NP-complete problem) [S2].
*   Recomputing from scratch at every iteration is used when point sets evolve, with incremental updates noted as future work [S1].
**When to use:** When a valid tetrahedral mesh is required from unstructured points, particularly for surface reconstruction or data conversion [S2, S4].
**When not to use:** When real-time performance is critical and the point set is very large, unless a GPU-accelerated implementation is available [S1][S3, unofficial]. When the input geometry includes complex constrained boundaries that cannot be easily handled by standard Delaunay methods [S2].

## Background
The 3D Delaunay Triangulation (DT) constructs a surface by defining tetrahedrons from arbitrarily distributed 3D points, characterized by the property that no point lies within the circumsphere of any tetrahedron [S2]. The Constrained Delaunay Triangulation (CDT) has been evolved in order to include a predescribed boundary [S2]. In 3D, however, CDT cannot tetrahedralise some special polyhedron without an additional point or surface modification, e.g., a twisted prism, and the problem in determining whether a given polyhedron can be tetrahedralised is NP-complete [S2]. Although other variations of the DT algorithms, e.g., conforming constrained DT and the conforming DT, have been proposed to solve the problem, they assume that initial boundary information is given [S2].

## Sources
[S1] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
[S2] Local hull-based surface construction of volumetric data from silhouettes, https://doi.org/10.1109/tip.2008.926149, fetched 2026-10-30
[S3] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
[S4] Tensor visualizations in computational geomechanics, https://doi.org/10.1002/nag.223, fetched 2026-10-27
