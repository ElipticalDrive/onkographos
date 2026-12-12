# Manifold Dual Contouring with Adaptive Grids

Also called: K-d Tree Based Dual Contouring, k-d tree-based manifold dual contouring, octree-based manifold dual contouring

## Overview
Manifold Dual Contouring with Adaptive Grids is an isosurface extraction method that constructs two-manifold meshes from implicit scalar fields using adaptive spatial hierarchies (k-d trees or octrees) and Quadric Error Function (QEF) minimization [S1]. It solves the problem of generating watertight, topologically correct meshes from complex implicit surfaces while allowing for error-controlled simplification and compact representation, particularly for thin structures [S1]. Unlike standard dual contouring on uniform grids, which may generate excessive polygons on relatively flat surfaces, this method adapts the grid resolution to the surface geometry, ensuring manifold connectivity even when cells contain multiple surface components [S1].

## How it works
The method operates in two primary phases: the construction of the underlying rectilinear grid and the isosurface extraction via error-controlled simplification [S1].

### Inputs and Outputs
*   **Input:** A signed scalar field function $f(\mathbf{x})$ defining the implicit surface (where $f(\mathbf{x})=0$ is the isosurface) and Hermite data (exact intersection points and surface normals) at grid edge crossings [S1].
*   **Output:** A two-manifold triangular mesh representing the isosurface [S1].

### Data Structures
The algorithm utilizes an adaptive spatial hierarchy, specifically a k-d tree or an octree, to represent the implicit object [S1].
*   **Grid Nodes:** Each node in the hierarchy represents a spatial region (a cell) [G].
*   **Hermite Data:** Stored at the edges of the grid cells, containing the exact intersection points of the isosurface with the edges and the surface normals at those points [S1].
*   **QEF Data:** Associated with each leaf node, storing the coefficients for the Quadric Error Function used to determine the vertex position [S1].
*   **Topology Data:** Information required for the manifold criterion topology preserving scheme, ensuring that the resulting mesh is a two-manifold [S1].

### Steps

#### Phase 1: Construction of the Underlying Rectilinear Grid
This phase prepares the adaptive grid and the necessary data for extraction [S1].

1.  **Formulation of QEFs (Sub-phase 1.1):**
    For each edge of the grid cells where the scalar field changes sign, Hermite data is collected. A QEF is formulated for each potential vertex location based on the Hermite data of the intersecting edges. The QEF minimizes the distance to the planes defined by the normals at the intersection points [S1]. The QEF formulation follows the method by Ju et al., specifically determining vertex locations and associated error [S1].
2.  **Generation of the Scalar Field (Sub-phase 1.2):**
    The scalar field $f(\mathbf{x})$ is evaluated or generated over the domain to identify surface intersections [S1].
3.  **Composition of Vertex Data with Hermite Data (Sub-phase 1.3):**
    Vertex data is composed with the Hermite data obtained from the scalar field evaluation. Unlike Marching Cubes, which restricts vertices to grid edges, this method places vertices anywhere inside the grid cube using the collected Hermite data [S1].
4.  **Preparation of the Manifold Criterion Topology Preserving Scheme (Sub-phase 1.4):**
    A topology preserving scheme is prepared to ensure the resulting mesh is a two-manifold. This scheme handles cases where a single cell might contain multiple surface components, preventing non-manifold configurations [S1].
5.  **Construction of the General Mesh (Sub-phase 1.5):**
    A general mesh is constructed in accordance with the topology preserving scheme. This step establishes the initial connectivity and structure before simplification [S1].

#### Phase 2: Isosurface Extraction via Error-Controlled Simplification
This phase performs the actual extraction and simplification on the adaptive grid [S1].

1.  **Generation of the Scalar Field of the Implicit Surface Representation (Sub-phase 2.1):**
    The scalar field is accessed or regenerated as needed for the current level of detail in the adaptive grid [S1].
2.  **Preparation of the Computation of Topology Preserving Vertex Clustering Using QEFs (Sub-phase 2.2):**
    The algorithm prepares to compute vertex positions by clustering Hermite data within each leaf cell of the adaptive grid. The QEFs are assembled for each leaf cell based on the Hermite data from its intersecting edges [S1].
3.  **QEF Controlled Isosurface Simplification on Implicit k-d Tree- or Octree-Based Adaptive Grids (Sub-phase 2.3):**
    *   **Traversal:** The adaptive grid (k-d tree or octree) is traversed. For each leaf node, the QEF is solved to determine the vertex position [S1].
    *   **Vertex Positioning:** The vertex position $\mathbf{v}$ for a leaf cell is the solution to the QEF:
        $$ \mathbf{v} = \arg \min_{\mathbf{x}} \sum_{i} (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2 $$
        where $\mathbf{n}_i$ is the normal and $\mathbf{p}_i$ is the intersection point for the $i$-th Hermite data entry on the cell's edges [S1].
    *   **Simplification:** The QEF minimization acts as a simplification framework, allowing controlled topological simplification of the object. This reduces polygon count while preserving the surface shape and topology [S1].
    *   **Manifold Guarantee:** The topology preserving scheme ensures that even if a cell contains multiple surface components, the resulting mesh is a two-manifold [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def manifold_dual_contouring_adaptive_grid(scalar_field, bounds, max_depth):
    """
    Performs manifold dual contouring on an adaptive grid (k-d tree or octree).
    
    Args:
        scalar_field: Function f(x) returning signed distance.
        bounds: Tuple (min_x, min_y, min_z, max_x, max_y, max_z).
        max_depth: Maximum depth of the adaptive grid.
        
    Returns:
        vertices: List of 3D points.
        triangles: List of triplets of vertex indices.
    """
    vertices = []
    triangles = []
    root = {'bounds': bounds, 'depth': 0}
    traverse(root, scalar_field, max_depth, vertices, triangles)
    return vertices, triangles

def traverse(node, scalar_field, max_depth, vertices, triangles):
    bounds = node['bounds']
    depth = node['depth']
    
    # Check if node should be a leaf
    if depth >= max_depth or not intersects_surface(scalar_field, bounds):
        extract_leaf(node, scalar_field, vertices, triangles)
    else:
        # Subdivide into 8 octants
        children = subdivide_octree(bounds)
        for child in children:
            child['depth'] = depth + 1
            traverse(child, scalar_field, max_depth, vertices, triangles)

def intersects_surface(scalar_field, bounds):
    corners = get_corners(bounds)
    signs = [scalar_field(c) for c in corners]
    return any(s > 0 for s in signs) and any(s < 0 for s in signs)

def subdivide_octree(bounds):
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    mid_x, mid_y, mid_z = (min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2
    children = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                child_bounds = (
                    min_x + dx * (mid_x - min_x), min_y + dy * (mid_y - min_y), min_z + dz * (mid_z - min_z),
                    mid_x + dx * (max_x - mid_x), max_y + dy * (max_y - mid_y), max_z + dz * (max_z - mid_z)
                )
                children.append({'bounds': child_bounds})
    return children

def extract_leaf(node, scalar_field, vertices, triangles):
    bounds = node['bounds']
    edge_data = []
    edges = get_edges(bounds)
    
    # Collect Hermite data from intersecting edges
    for p1, p2 in edges:
        v1 = scalar_field(p1)
        v2 = scalar_field(p2)
        if v1 * v2 < 0:
            t = v1 / (v1 - v2)
            pt = lerp(p1, p2, t)
            grad = compute_gradient(scalar_field, pt)
            norm = normalize(grad)
            edge_data.append({'point': pt, 'normal': norm})
            
    if not edge_data:
        return

    # Solve QEF: minimize sum((n_i . (x - p_i))^2)
    # A = sum(n_i n_i^T), b = sum(n_i (n_i . p_i))
    A = [[0.0]*3 for _ in range(3)]
    b = [0.0]*3
    for hd in edge_data:
        n = hd['normal']
        p = hd['point']
        for i in range(3):
            for j in range(3):
                A[i][j] += n[i] * n[j]
            b[i] += n[i] * dot(n, p)
            
    # Solve A * v = b using Gaussian elimination
    v = solve_linear_system_3x3(A, b)
    
    # Add vertex
    v_idx = len(vertices)
    vertices.append(v)
    
    # Triangulate: sort Hermite points by angle around cell center, fan to vertex [G]
    center = get_center(bounds)
    edge_data.sort(key=lambda hd: angle_around_center(hd['point'], center))
    
    for i in range(len(edge_data)):
        triangles.append((v_idx, i, (i + 1) % len(edge_data)))

def compute_gradient(scalar_field, point):
    epsilon = 1e-5
    x, y, z = point
    fx = scalar_field(x + epsilon, y, z) - scalar_field(x - epsilon, y, z)
    fy = scalar_field(x, y + epsilon, z) - scalar_field(x, y - epsilon, z)
    fz = scalar_field(x, y, z + epsilon) - scalar_field(x, y, z - epsilon)
    return (fx, fy, fz)

def lerp(p1, p2, t):
    return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]), p1[2] + t*(p2[2]-p1[2]))

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0,0,0)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def get_corners(bounds):
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    return [
        (min_x, min_y, min_z), (max_x, min_y, min_z), (max_x, max_y, min_z), (min_x, max_y, min_z),
        (min_x, min_y, max_z), (max_x, min_y, max_z), (max_x, max_y, max_z), (min_x, max_y, max_z)
    ]

def get_edges(bounds):
    corners = get_corners(bounds)
    edges = [
        (corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[3]), (corners[3], corners[0]),
        (corners[4], corners[5]), (corners[5], corners[6]), (corners[6], corners[7]), (corners[7], corners[4]),
        (corners[0], corners[4]), (corners[1], corners[5]), (corners[2], corners[6]), (corners[3], corners[7])
    ]
    return edges

def get_center(bounds):
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    return ((min_x+max_x)/2, (min_y+max_y)/2, (min_z+max_z)/2)

def angle_around_center(pt, center):
    dx, dy, dz = pt[0]-center[0], pt[1]-center[1], pt[2]-center[2]
    return math.atan2(dy, dx)

def solve_linear_system_3x3(A, b):
    # Gaussian elimination for 3x3 system
    M = [A[i][:] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot = M[i][i]
        for j in range(i+1, 3):
            factor = M[j][i] / pivot
            for k in range(i, 4):
                M[j][k] -= factor * M[i][k]
    x = [0.0]*3
    for i in range(2, -1, -1):
        x[i] = M[i][3]
        for j in range(i+1, 3):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return tuple(x)
```

### Parameters
*   **Grid Type:** k-d tree or octree [S1].
*   **Max Depth:** Maximum depth of the adaptive grid [S1].
*   **QEF Formulation:** Based on Ju et al. [S1].
*   **Error Threshold:** Not given in the sources.

### Pitfalls and Edge Cases
*   **Excessive Polygons:** Using uniform grids with a topology preserving scheme (e.g., Greß and Klein) can result in generating too many polygons, particularly on relatively flat surfaces, making rendering difficult [S1]. The adaptive grid helps mitigate this by simplifying the representation [S1].
*   **Multiple Surface Components:** Cells in the adaptive grid may contain multiple surface components. The topology preserving scheme must handle this to ensure the resulting mesh is a two-manifold [S1].
*   **Precision:** The QEF formulation must be numerically stable to ensure accurate vertex positioning [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the depth of the adaptive grid and the number of leaf nodes [S1].
*   **Memory Complexity:** Proportional to the number of nodes in the adaptive grid. Rectilinear grids offer a negligible memory footprint [S1].
*   **Performance:** The k-d tree-based hierarchy is superior to the octree in terms of adapting to the object surface, obtaining more compact implicit representations especially in case of thin object structures [S1].
*   **Strengths:** Generates two-manifold meshes even for cells with multiple surface components; allows controlled topological simplification; compact representation for thin structures [S1].
*   **Limitations:** Rectilinear grids offer negligible memory footprint and support smooth data reconstruction but have reduced geometric flexibility [S1]. Implementation complexity is higher than uniform grid methods due to the adaptive structure and topology preserving scheme [S1].
*   **When to Use:** When a compact, manifold mesh is required from an implicit surface, especially for thin structures or when error-controlled simplification is needed [S1].

## Background
The method was proposed by Greß and Klein, who asserted that the k-d tree-based hierarchy was superior to the octree in terms of adapting to the object surface [S1]. They described a new isosurface extraction algorithm based on k-d-trees instead of octrees in the original dual contouring algorithm by Ju et al. [S1]. The process resulted in the generation of two-manifold meshes even for k-d trees with cells containing multiple surface components [S1]. A simplification framework was created for the surfaces represented by the k-d tree based on quadric error metrics, allowing controlled topological simplification of the object [S1]. The octree algorithm implementation follows the standard process of building an octree hierarchy and performing dual contouring with manifold vertex clustering as described by Schaefer et al. [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
