# Unstructured and Arbitrary Grid Methods

Also called: Isosurfacing on unstructured meshes, Unstructured Isosurfacing

## Overview
Unstructured and Arbitrary Grid Methods extract isosurfaces from scalar fields defined on non-regular domains, such as unstructured tetrahedral meshes or arbitrary polyhedral cells, where standard grid-based traversal (e.g., [Marching Cubes](23845-marching-cubes.md)) fails due to lack of implicit connectivity [S1]. Unlike [Marching Tetrahedra](11174-marching-tetrahedra-and-decomposition.md), which requires explicit tetrahedral decomposition of hexahedral cells, this approach treats cells as independent geometric primitives or uses spatial hierarchies to bypass connectivity requirements, offering geometric flexibility at the cost of higher per-cell computational complexity [S1].

## How it works
The method operates on discretized domains where cells are not arranged in a regular lattice [G]. It typically employs a spatial hierarchy (e.g., a shallow rectilinear grid or octree) to accelerate ray traversal, as direct cell-to-cell traversal via mesh connectivity is either unavailable or inefficient for certain intersection strategies [S1].

### Inputs and Outputs
- **Input**: A scalar field defined on an unstructured mesh (e.g., tetrahedra or pentahedra) and a ray origin/direction for ray-tracing-based extraction [S1].
- **Output**: A set of intersection points and surface normals forming the isosurface mesh [S1].

### Data Structures
1. **Spatial Hierarchy**: A shallow rectilinear hierarchy (or octree) imposed over the data domain to skip “uninteresting” parameter intervals [S1].
2. **Leaf Nodes**: Store lists of integer indices referencing a global array of all tetrahedra that overlap the leaf node's spatial extent [S1].
    - **Layout**: `LeafNode { indices: List[int] }`
    - **Indices**: Point to a global array `Tetrahedra[]` containing vertex coordinates and scalar values for each cell [S1].
3. **Cell Data**: Each tetrahedron stores vertex positions $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ and scalar values $s_0, s_1, s_2, s_3$ [S1].

### Algorithm Steps
1. **Hierarchy Traversal**: Traverse the spatial hierarchy using incremental traversal to find leaf nodes intersected by the ray [S1].
2. **Leaf Node Processing**: For each intersected leaf node, retrieve the list of overlapping tetrahedra indices [S1].
3. **Cell Intersection Test**: For each tetrahedron in the leaf node's list, treat it as an independent item without using mesh connectivity [S1].
4. **Implicit Isosurface Computation**: Compute the intersection of the parameterized ray and the isoplane directly using implicit plane equations and parametric ray equations [S1].
5. **Barycentric Validation**: Verify the intersection point lies within the tetrahedron by ensuring the barycentric coordinates relative to the tetrahedron vertices are all positive [S1].
6. **Output**: Collect valid intersection points and compute normals (typically via gradient of the scalar field or interpolation of vertex normals) [S1].

### Formulas
- **Ray Equation**: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
- **Barycentric Coordinates**: For a point $\mathbf{p}$ inside a tetrahedron with vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$, the barycentric coordinates $(\lambda_0, \lambda_1, \lambda_2, \lambda_3)$ satisfy $\mathbf{p} = \sum_{i=0}^{3} \lambda_i \mathbf{v}_i$ and $\sum_{i=0}^{3} \lambda_i = 1$ [S1]. The point is inside if $\lambda_i > 0$ for all $i$ [S1].
- **Isoplane Intersection**: The intersection of the ray with the plane defined by three edge-intersection points is solved analytically using the implicit plane equation and parametric ray equation [S1].

### Parameters
- **Leaf Node Resolution**: Chosen such that the number of leaf nodes is approximately equal to the number of tetrahedral elements in the mesh [S1].

### Edge Cases and Pitfalls
- **Ambiguous Configurations**: Standard Marching Cubes suffers from topological inconsistencies in ambiguous face configurations. Unstructured methods avoid this by treating cells independently or using general polygon tracing, but may still require disambiguation techniques (e.g., Asymptotic Decider) if the interpolation scheme within the cell is complex [S1].
- **Precision**: Barycentric coordinate checks must handle floating-point precision issues near cell boundaries to avoid gaps or overlaps [S1].
- **Non-Tetrahedral Cells**: For arbitrary polyhedra (e.g., pentahedra), look-up tables must be constructed for specific cell types (square pyramids, triangular prisms) to handle topological variations accurately [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def unstructured_isosurfacing(ray_origin, ray_direction, isovalue, hierarchy, tetrahedra_array):
    intersections = []
    leaf_nodes = hierarchy.traverse(ray_origin, ray_direction)
    for leaf in leaf_nodes:
        tet_indices = leaf.indices
        for idx in tet_indices:
            tet = tetrahedra_array[idx]
            point = intersect_ray_with_tet_isosurface(ray_origin, ray_direction, tet, isovalue)
            if point is not None:
                if is_point_inside_tetrahedron(point, tet.vertices):
                    intersections.append(point)
    return intersections

def intersect_ray_with_tet_isosurface(ray_origin, ray_direction, tet, isovalue):
    edge_intersections = []
    for i in range(4):
        v0 = tet.vertices[i]
        v1 = tet.vertices[(i + 1) % 4]
        s0 = tet.scalars[i]
        s1 = tet.scalars[(i + 1) % 4]
        if (s0 - isovalue) * (s1 - isovalue) < 0:
            t_edge = (isovalue - s0) / (s1 - s0)
            point = (v0[0] + t_edge*(v1[0]-v0[0]), v0[1] + t_edge*(v1[1]-v0[1]), v0[2] + t_edge*(v1[2]-v0[2]))
            edge_intersections.append(point)
    if len(edge_intersections) == 3:
        p0, p1, p2 = edge_intersections
        normal = cross((p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]), (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]))
        denom = dot(ray_direction, normal)
        if abs(denom) > 1e-9:
            t = dot((p0[0]-ray_origin[0], p0[1]-ray_origin[1], p0[2]-ray_origin[2]), normal) / denom
            if t > 0:
                return (ray_origin[0] + t*ray_direction[0], ray_origin[1] + t*ray_direction[1], ray_origin[2] + t*ray_direction[2])
    return None

def is_point_inside_tetrahedron(point, vertices):
    v0, v1, v2, v3 = vertices
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    e3 = (v3[0]-v0[0], v3[1]-v0[1], v3[2]-v0[2])
    p_v0 = (point[0]-v0[0], point[1]-v0[1], point[2]-v0[2])
    det = dot(e1, cross(e2, e3))
    if abs(det) < 1e-9:
        return False
    u = dot(p_v0, cross(e2, e3)) / det
    v = dot(e1, cross(p_v0, e3)) / det
    w = dot(e1, cross(e2, p_v0)) / det
    return u > 1e-9 and v > 1e-9 and w > 1e-9 and (u + v + w) < 1.0 - 1e-9
```

## Subtopics

### [Isosurface extraction on arbitrary polyhedral grids](951-isosurface-extraction-on-arbitrary-polyhedral-grids.md)
Extracts isosurfaces from scalar fields on arbitrary polyhedral cells (convex, non-convex, planar, or non-planar faces) by approximating the local isosurface as a polygonal surface (isopolygon) using a general polygon tracing procedure. It solves topological inconsistencies and non-2-manifold artifacts inherent in standard Marching Cubes by systematically treating face boundaries and avoiding predefined configuration lookup tables. Unlike Marching Tetrahedra, it operates directly on arbitrary polyhedra without decomposing cells into tetrahedra, offering geometric flexibility at the cost of higher computational complexity per cell. See [Isosurface extraction on arbitrary polyhedral grids](951-isosurface-extraction-on-arbitrary-polyhedral-grids.md).

### [Gallagher-Nagtegaal Bicubic Method](5321-gallagher-nagtegaal-bicubic-method.md)
Generates visually continuous bicubic polynomial patches instead of triangular facets. It extends the marching cubes concept to work on both unstructured and rectilinear meshes. The method processes each volume element in isolation, minimizing information accessed in the inner loop. See [Gallagher-Nagtegaal Bicubic Method](5321-gallagher-nagtegaal-bicubic-method.md).

### [Unstructured Grid Conversion from Hypertree](18857-unstructured-grid-conversion-from-hypertree.md)
Converts a hypertree grid into an all-hexahedral unstructured grid. It enables the use of hypertree data with visualization algorithms that require standard unstructured mesh inputs. The resulting mesh is non-conforming, meaning adjacent cells do not necessarily share faces perfectly. See [Unstructured Grid Conversion from Hypertree](18857-unstructured-grid-conversion-from-hypertree.md).

### Direct Isosurface Extraction from Pentahedral Elements
A method for extracting isosurfaces of scalar fields defined on hybrid unstructured grids containing pentahedral elements (square pyramids and right triangular prisms) directly, avoiding the need to subdivide non-tetrahedral cells into tetrahedra or use indirect triangulation methods [S2]. It constructs look-up tables for square pyramidal and triangular prismatic cells with accurate topological considerations [S2]. Unlike indirect methods that subdivide non-tetrahedral cells into tetrahedra to use marching tetrahedra, or triangulate intersection points using standard algorithms, this method processes nearly all types of hybrid unstructured grids directly without subdivision [S2]. Based on the basic ideas underlying marching cubes and marching tetrahedra [S2].

### Radial Basis Function Splatting
A meshless method to extract crack-free isosurfaces from multiblock data using radial basis functions for continuous interpolation [S3, unofficial]. It extracts a set of sample points that lie on the isosurface and renders the isosurface using splatting [S3, unofficial].

### Isosurfacing of Unstructured Data
Isosurfacing applied to unstructured grids (simplicial complexes), described for the first time in this paper [S1]. It intersects the ray against a polygonal approximation of the volume boundary and tracks the ray from cell-to-cell within the volume using the connectivity information present in the mesh [S1].

## Operating characteristics
- **Performance**: Efficient for large datasets due to hierarchy-based skipping of uninteresting regions [S1]. However, per-cell intersection tests are more expensive than regular grid methods due to the lack of implicit connectivity [S1].
- **Strengths**: Handles arbitrary cell shapes (tetrahedra, pentahedra) without decomposition [S1, S2]. Avoids topological ambiguities of Marching Cubes [S1].
- **Limitations**: Higher computational cost per cell compared to regular grid methods. Requires explicit storage of cell connectivity or spatial hierarchy [S1].
- **When to Use**: When the underlying data is naturally unstructured (e.g., finite element meshes) or when geometric flexibility is required [S1, S2].
- **When Not to Use**: When regular grid data is available and performance is critical, as regular grid methods (e.g., [Marching Cubes](23845-marching-cubes.md)) are faster and simpler [S1].

## Background
The method was introduced in the context of interactive ray tracing for volume visualization, where unstructured grids were processed using a spatial hierarchy to accelerate ray traversal [S1]. The approach was implemented on an SGI Reality Monster, a distributed shared-memory multiprocessor machine, demonstrating that ray tracing could be competitive with hardware z-buffers for large datasets [S1]. The technique was extended to handle hybrid unstructured grids containing pentahedral elements, using look-up tables to process cells directly without subdivision [S2]. Meshless methods using radial basis functions were also proposed for crack-free isosurface extraction from multiblock data [S3, unofficial].

## Sources
[S1] Interactive Ray Tracing for Volume Visualization, https://www.ppsloan.org/publications/tvcg99.pdf, fetched 2026-10-29
[S2] ISOSURFACE EXTRACTION FROM HYBRID UNSTRUCTURED GRIDS CONTAINING PENTAHEDRAL ELEMENTS, https://doi.org/10.5220/0003852506600669, fetched 2026-10-26
[S3] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
