# Marching Tetrahedrons

Also called: Marching Tetrahedra Method

## Overview
Marching Tetrahedrons is an isosurface extraction algorithm that decomposes cubic voxels into tetrahedra to determine the intersection of a scalar field with a target isovalue, generating a polygonal mesh [S1, S2, S5, unofficial]. It solves the topological ambiguities inherent in Marching Cubes by ensuring that the resulting surface is always a manifold without self-intersections or ambiguous configurations [S2, unofficial][S4][S8, unofficial]. Unlike its sibling [Local Surface Construction](1787-local-surface-construction.md), which may produce non-manifold results, Marching Tetrahedrons guarantees a consistent 2-manifold mesh by relying on the simpler topology of tetrahedral cells [S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V$ defined on a regular grid of dimensions $X \times Y \times Z$, and a scalar threshold value (isovalue) $iso$ [S2, S5, unofficial].
*   **Output:** A list of triangles (vertices and connectivity) representing the isosurface.

**Data Structures:**
*   **Tetrahedron:** A struct containing the coordinates and scalar values of its four vertices.
    *   `X[4], Y[4], Z[4]`: Float arrays storing the 3D coordinates of the 4 vertices.
    *   `F[4]`: Float array storing the scalar field values at the 4 vertices [S2, unofficial].
*   **Lookup Table (`lup`):** A 2D array of size $16 \times 4$ mapping the 16 possible vertex sign configurations (case index) to the indices of the tetrahedron edges intersected by the isosurface [S2, unofficial]. The table stores edge indices; `-1` indicates no intersection [S2, unofficial].
*   **Vertex:** A struct containing position (`float[3]`) and normal (`float[3]`) [S5, unofficial].

**Decomposition:**
Each cubic voxel (8 vertices) is decomposed into 6 tetrahedra [S1, S5, unofficial]. The decomposition is fixed and consistent across the grid to ensure manifold connectivity [G]. The specific mapping of voxel corners to tetrahedron vertices is defined by a constant lookup table (`MARCHING_TETRAHEDRA_CORNERS`) [S7, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Load the volume data into memory [S5, unofficial]. Set volume dimensions $XDIM, YDIM, ZDIM$ [S5, unofficial]. Initialize the output triangle list.
2.  **Traversal:** Iterate through every voxel $(x, y, z)$ in the volume grid [S5, unofficial].
3.  **Voxel Sampling:** Sample the scalar values at the 8 corners of the voxel. Let $C_0 \dots C_7$ be the scalar values at the voxel corners [S5, unofficial].
4.  **Tetrahedron Processing:** For each of the 6 tetrahedra composing the voxel:
    a.  **Gather Vertices:** Retrieve the 4 corner indices for the current tetrahedron from the decomposition table [S7, unofficial]. Map these to the voxel corner positions and scalar values [S5, unofficial].
    b.  **Classification:** For each of the 4 vertices $i \in \{0, 1, 2, 3\}$, determine if it is inside or outside the isosurface:
        $$ \text{bit}_i = \begin{cases} 0 & \text{if } F[i] < iso \\ 1 & \text{if } F[i] \ge iso \end{cases} $$
    c.  **Case Index:** Compute the case index $icase$ by summing the bits:
        $$ icase = \sum_{i=0}^{3} \text{bit}_i \cdot 2^i $$
        $icase$ ranges from 0 to 15 [S2, unofficial].
    d.  **Lookup Intersections:** Retrieve the edge pairs from the lookup table `lup[icase]` [S2, unofficial]. Let $n_{seg}$ be the number of segments (0, 1, or 2) [S2, unofficial].
    e.  **Edge Intersection:** For each intersected edge defined by vertex indices $u, v$:
        i.  Calculate the interpolation factor $t$:
            $$ t = \frac{iso - F[u]}{F[v] - F[u]} $$
            If $|F[v] - F[u]| < \epsilon$ (where $\epsilon = 10^{-6}$), set $t = 0.5$ [S6, S7, unofficial].
        ii. Clamp $t$ to $[0, 1]$ to prevent extrapolation errors [S6, unofficial].
        iii. Compute the intersection point $P$:
            $$ P = P_u + t \cdot (P_v - P_u) $$
            where $P_u, P_v$ are the 3D coordinates of vertices $u$ and $v$ [G].
    f.  **Triangle Generation:**
        *   If $n_{seg} == 1$: The case has 1 vertex inside (or 3 inside, by symmetry). Three intersection points are generated. Add one triangle connecting these points [S2, unofficial].
        *   If $n_{seg} == 2$: The case has 2 vertices inside and 2 outside. Four intersection points are generated ($a_0, a_1, b_0, b_1$). Add two triangles to form a quad. The triangulation strategy depends on $icase$:
            *   For $icase \in \{5, 10\}$: Connect vertices $0-2-3$ and $0-1-2$ [S2, unofficial].
            *   For $icase \in \{3, 6, 9, 12\}$: Connect vertices $1-2-3$ and $0-1-3$ [S2, unofficial].
        *   If $n_{seg} == 0$: No triangle is added [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def lerp(v0, v1, t):
    """Linear interpolation between two vectors."""
    return [v0[i] + t * (v1[i] - v0[i]) for i in range(3)]

def compute_intersection(p0, p1, f0, f1, iso):
    """Compute intersection point on edge between p0 (val f0) and p1 (val f1)."""
    eps = 1e-6
    diff = f1 - f0
    if abs(diff) < eps:
        t = 0.5
    else:
        t = (iso - f0) / diff
        # Clamp t to [0, 1] to handle precision issues
        t = max(0.0, min(1.0, t))
    return lerp(p0, p1, t)

# Standard edge mapping for tetrahedron vertices 0-3:
# Edge 0: (0,1), Edge 1: (0,2), Edge 2: (0,3), Edge 3: (1,2), Edge 4: (1,3), Edge 5: (2,3)
EDGE_MAP = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]

# Lookup table: lup[case] -> list of edge indices (0-5). -1 indicates no intersection.
# Derived from [S2, unofficial].
LUP = [
    [-1, -1, -1, -1], # 0
    [0, 1, 2, -1],    # 1
    [0, 3, 4, -1],    # 2
    [1, 3, 4, 5],     # 3
    [1, 2, 5, -1],    # 4
    [0, 1, 4, 5],     # 5
    [0, 2, 3, 4],     # 6
    [3, 4, 5, -1],    # 7
    [3, 4, 5, -1],    # 8
    [0, 2, 3, 4],     # 9
    [0, 1, 4, 5],     # 10
    [1, 2, 5, -1],    # 11
    [0, 3, 4, 5],     # 12
    [0, 1, 2, -1],    # 13
    [0, 3, 4, -1],    # 14
    [-1, -1, -1, -1]  # 15
]

def marching_tetrahedrons(volume, dims, iso):
    """
    volume: 3D array of scalar values [x][y][z]
    dims: tuple (xdim, ydim, zdim)
    iso: isovalue threshold
    Returns: list of triangles, each triangle is a list of 3 points [p0, p1, p2]
    """
    triangles = []
    xdim, ydim, zdim = dims
    
    # Predefined decomposition: 6 tetrahedra per voxel.
    # Each tetrahedron is defined by 4 indices into the 8 voxel corners.
    tetra_decomp = [
        [0, 1, 2, 5], # Tet 1
        [1, 3, 5, 7], # Tet 2
        [0, 2, 4, 6], # Tet 3
        [2, 3, 6, 7], # Tet 4
        [0, 1, 4, 5], # Tet 5
        [4, 5, 6, 7]  # Tet 6
    ]
    
    for x in range(xdim - 1):
        for y in range(ydim - 1):
            for z in range(zdim - 1):
                # Sample 8 corners
                corners = [
                    volume[x][y][z], volume[x+1][y][z],
                    volume[x][y+1][z], volume[x+1][y+1][z],
                    volume[x][y][z+1], volume[x+1][y][z+1],
                    volume[x][y+1][z+1], volume[x+1][y+1][z+1]
                ]
                
                # Get corner positions
                pos = [
                    [x, y, z], [x+1, y, z],
                    [x, y+1, z], [x+1, y+1, z],
                    [x, y, z+1], [x+1, y][z+1],
                    [x, y+1, z+1], [x+1, y+1, z+1]
                ]
                
                for tet_idx in range(6):
                    tet_corners = tetra_decomp[tet_idx]
                    tet_vals = [corners[c] for c in tet_corners]
                    tet_pos = [pos[c] for c in tet_corners]
                    
                    # Compute case index
                    case = 0
                    for i in range(4):
                        if tet_vals[i] >= iso:
                            case |= (1 << i)
                    
                    # Get cut edges for this case
                    cut_edges = LUP[case]
                    
                    # Compute intersection points for cut edges
                    points = []
                    for edge_idx in cut_edges:
                        if edge_idx == -1:
                            break
                        u, v = EDGE_MAP[edge_idx]
                        p_int = compute_intersection(tet_pos[u], tet_pos[v], tet_vals[u], tet_vals[v], iso)
                        points.append(p_int)
                    
                    # Generate triangles
                    if len(points) == 3:
                        triangles.append([points[0], points[1], points[2]])
                    elif len(points) == 4:
                        # Triangulate quad based on case index [S2, unofficial]
                        if case in [5, 10]:
                            triangles.append([points[0], points[2], points[3]])
                            triangles.append([points[0], points[1], points[2]])
                        elif case in [3, 6, 9, 12]:
                            triangles.append([points[1], points[2], points[3]])
                            triangles.append([points[0], points[1], points[3]])
                        
    return triangles
```

## Subtopics

### [Adaptive Octree Marching Tetrahedra](3897-adaptive-octree-marching-tetrahedra.md)
An isosurface extraction method that uses an adaptive octree to subdivide a 3D volume only where the scalar field contains the target isovalue. At the leaf nodes (1x1x1 cubes), the volume is decomposed into tetrahedra, and the Marching Tetrahedra algorithm is applied to generate the mesh. It solves the problem of inefficient uniform-grid processing by reducing memory usage and computational cost for sparse or complex datasets. Unlike [Naive Isosurface Extraction](4328-naive-isosurface-extraction.md) which processes every voxel, this method explicitly constructs an octree data structure to manage resolution adaptivity before decomposing leaf nodes into tetrahedra for precise surface intersection.

### [Naive Isosurface Extraction](4328-naive-isosurface-extraction.md)
Naive Isosurface Extraction is a surface extraction algorithm that processes each tetrahedron independently to generate a collection of individual, unconnected polygons. It differs from standard Marching Tetrahedra by iterating through all tetrahedra and their edges to find intersections with an isosurface, rather than using the standard 14-case lookup table based on vertex signs.

### [GPU Vertex Shader Isosurface Extraction](6706-gpu-vertex-shader-isosurface-extraction.md)
GPU Vertex Shader Isosurface Extraction is a hardware-accelerated method for tessellating large unstructured tetrahedral grids by storing grid data in textures and performing isosurface extraction in the vertex shading unit. It solves the problem of data redundancy and memory limitations inherent in previous register-based GPU methods, which could not handle grids larger than ~1 million tetrahedra due to register pressure and PCI-Express transfer bottlenecks. Unlike its siblings, it uses indirect indexing via vertex texture lookup (Shader Model 3.0) to avoid sending redundant geometry for shared vertices, enabling the processing of millions of tetrahedra.

### [Tetrahedral Volume Integration](9701-tetrahedral-volume-integration.md)
Tetrahedral Volume Integration is a method for computing the scalar volume enclosed by an isosurface generated via tetrahedral decomposition. It solves the problem of quantifying the material volume within a grid cell by summing the volumes of the tetrahedra parts that lie inside the isosurface. Unlike surface extraction methods that only output geometry, this method provides a volumetric metric, distinguishing it from siblings like [Marching Tetrahedrons](3720-marching-tetrahedrons.md) which focus on triangle generation.

### [Barycentric Mapping for Material Interfaces](9849-barycentric-mapping-for-material-interfaces.md)
Barycentric Mapping for Material Interfaces is an algorithm for reconstructing piecewise two-manifold boundary surfaces between multiple materials in a grid where each cell contains fractional volumetric information for each material. It transforms the reconstruction problem to analyze a dual data set where vertices have associated barycentric coordinate tuples representing material fractions. It sets itself apart from standard isosurface extraction by operating directly on volume-fraction data in unstructured triangular meshes, using the geometric properties of Voronoi cells in barycentric space to define interfaces rather than scalar field thresholds. Unlike SLIC, Youngs, or Gueffier algorithms which produce generally discontinuous interfaces and are limited to 2D or specific normal estimates, this algorithm produces a crack-free piecewise two-manifold, handles any number of materials per element, works on any grid structure (via tetrahedral conversion), and does not rely on application-specific hydrodynamics knowledge.

### [3-phase Marching Tetrahedra](11053-3-phase-marching-tetrahedra.md)
An algorithm to extract isosurfaces from tetrahedral meshes on GPU that avoids sparse output arrays by using a prefix sum to determine output offsets, allowing separate handling of cells generating 1 vs 2 triangles. It builds on [Marching Tetrahedrons](3720-marching-tetrahedrons.md) by optimizing the memory layout and execution divergence of the triangle generation phase.

### [Domain Cover via Local Tetrahedrizations](17800-domain-cover-via-local-tetrahedrizations.md)
Domain Cover via Local Tetrahedrizations is an isosurface generation algorithm for large-scale volumetric scattered data that avoids global tessellation or resampling by defining a set of local tetrahedrizations guaranteed to cover the domain. It solves the domain cover problem for scattered data by constructing local tetrahedrizations over stencil point sets, ensuring the union of these tetrahedrizations covers the convex hull of the outer layer points. Unlike [Marching Tetrahedrons](3720-marching-tetrahedrons.md) which operates on a regular grid, this method adapts to irregular point distributions by regularizing the data via an octree-based binning grid, making it suitable for data with non-uniform density where global interpolation is computationally prohibitive.

### [Isosurface Determination in 4-Simplices](24474-isosurface-determination-in-4-simplices.md)
This method extracts the 3-dimensional boundary of a swept trivariate solid by computing the isosurface of a scalar field defined over a 4-simplex (a 5-vertex polytope in 4D space). It adapts the marching tetrahedra algorithm to four dimensions, where the "surface" is a 3D volume composed of tetrahedra. Unlike [Marching Tetrahedrons](3720-marching-tetrahedrons.md), which operates on 3D cells, this method handles the geometric complexity of swept volumes by treating the sweep parameter as a fourth dimension, approximating the resulting boundary with sets of 4D tetrahedra.

### Marching Tetrahedra (Second Algorithm)
An iso-surface extraction method that decomposes a voxel cube using a center cubic lattice (involving more tetrahedra per cube than the first method), resulting in more triangles, higher execution time, but better visual quality for complex models [S13, unofficial]. When averaging values of a tetrahedron with one vertex inside and one outside along a long edge, positions outside the cube have zero value and inside have threshold value, causing artifacts at edges for medium cubes [S13, unofficial]. It generates more triangles than the First Algorithm because each cube participates in a double amount of tetrahedra, leading to higher memory and execution time [S13, unofficial]. It produces higher radius error from vertices and worse area/volume approximation than the First Algorithm, but provides better visual impression for complex models due to human eye sensitivity to edges and gradient changes [S13, unofficial].

### Transmittance-Based Marching Tetrahedra
A surface extraction technique that uses a custom indicator function over 3D space to classify points as inside or outside the mesh based on multi-view transmittance, enabling mesh generation for large-scale scenes [S14, unofficial]. For each point in the 3D space, evaluate its transmittance across all training views. If the transmittance is below 0.5 in at least one training view, classify the point as inside the mesh; otherwise, classify it as outside. Run Marching Tetrahedra on the resulting binary volume to extract the mesh geometry [S14, unofficial]. The transmittance threshold is 0.5 [S14, unofficial]. Using a fixed threshold of 0.5 may misclassify semi-transparent surfaces or noisy transmittance estimates; the method assumes binary occlusion per view [S14, unofficial]. Used for mesh extraction on large-scale scenes in the Tanks & Temples dataset [S14, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The algorithm processes each voxel independently, making it $O(N)$ with respect to the number of voxels $N$. It is highly parallelizable, as each tetrahedron's processing is independent of others, making it well-suited for GPU acceleration [S11, unofficial]. However, the decomposition of each cube into 6 tetrahedra results in approximately 4x more geometry (triangles) than Marching Cubes, leading to higher memory usage and rendering costs [S8, unofficial].

**Measured Performance:**
Performance is significantly slower than Marching Cubes due to the increased vertex count and the complexity of the lookup table logic [S8, unofficial]. The method creates approximately 4x more triangles than Marching Cubes [S8, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Guarantees a manifold, intersection-free mesh without the topological ambiguities of Marching Cubes [S2, unofficial][S4][S8, unofficial]. It is a generic solution for isosurface extraction on all grid types because any geometric cell can be deconstructed into tetrahedra [S10]. It is simpler than Marching Cubes, with only 8 cases to consider (reducible to 3 by symmetry) [S10].
*   **Limitations:** Higher computational cost and memory footprint due to increased triangle count [S3, S8, unofficial]. The quality of the mesh can suffer from artifacts if the decomposition is not consistent or if the isovalue is poorly chosen [S13, unofficial].

**When to Use:**
Use when a guaranteed manifold surface is required, or when working with unstructured tetrahedral grids [S2, unofficial][S9]. It is also suitable for GPU acceleration due to its data-parallel nature [S11, unofficial].

**When Not to Use:**
Avoid when performance is critical and topological ambiguity can be tolerated or resolved via other means (e.g., Marching Cubes with disambiguation tables). Avoid for very large datasets where memory bandwidth is a bottleneck, due to the high output triangle count [S8, unofficial].

## Background
Marching Tetrahedrons was introduced by Doi and Koide as an alternative to Marching Cubes [S8, unofficial]. It was developed to resolve the topological ambiguities present in Marching Cubes, specifically cases 6 and 7, where the connectivity of the isosurface within a cube is ambiguous [S2, S8, unofficial]. By decomposing the cube into tetrahedra, the algorithm ensures that the isosurface intersection is always unique and manifold [S4]. It is used in medical imaging, industrial machinery testing, and scientific visualization of data [S5, unofficial]. It has also seen significant research in GPGPU acceleration due to its simplicity and parallelizability [S10].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
[S2] adrian-sierra/Marching-Tetrahedrons, https://github.com/adrian-sierra/Marching-Tetrahedrons, fetched 2026-10-26 (unofficial)
[S3] Scrawk/Marching-Cubes, https://github.com/Scrawk/Marching-Cubes, fetched 2026-10-26 (unofficial)
[S4] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26
[S5] Volumetric Render Engine - GitHub, https://github.com/mikejernil/volumetric-render-engine, fetched 2026-10-27 (unofficial)
[S6] Torbenhjl/Marching-Tetrahedra-on-CT-headscan, https://github.com/Torbenhjl/Marching-Tetrahedra-on-CT-headscan, fetched 2026-10-27 (unofficial)
[S7] aaron-eugene/PlaneVoxelLab, https://github.com/aaron-eugene/PlaneVoxelLab, fetched 2026-10-27 (unofficial)
[S8] Smooth Voxel Terrain (Part 2) – 0 FPS, https://0fps.net/2012/07/12/smooth-voxel-terrain-part-2/, fetched 2026-10-28 (unofficial)
[S9] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S10] DAV Center: Marching Tetrahedra, https://daac.hpc.mil/gettingStarted/Marching_Tetrahedra.html, fetched 2026-10-29
[S11] Isosurface Extraction on GPU with CUDA - POLARIS, https://polaris.imag.fr/arnaud.legrand/teaching/2009/iso-cuda.html, fetched 2026-10-30 (unofficial)
[S12] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
[S13] Two Methods for Iso-Surface Extraction from Volumetric Data and Their Comparison, https://arxiv.org/abs/2201.03446v1, fetched 2026-10-26 (unofficial)
[S14] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
