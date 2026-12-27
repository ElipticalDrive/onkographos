# Adaptive Simplicial Partitioning with Dual Vertices

Also called: Adaptive simplicial partitioning, Dual vertex placement on simplicial partitions

## Overview
Adaptive Simplicial Partitioning with Dual Vertices is an isosurface extraction method that constructs a simplicial complex from an adaptive octree to facilitate mesh generation [S1]. It differs from standard Marching Tetrahedra by introducing "dual vertices" within octree cells (cubes, faces, edges) rather than using only the grid vertices [S1]. These dual vertices are positioned to minimize distance to local tangent planes, allowing for better approximation of sharp features and reducing the sliver triangles common in naive tetrahedralizations [S1]. It builds on [Adaptive Octree Marching Tetrahedra](3897-adaptive-octree-marching-tetrahedra.md) by refining the geometric representation within the leaf nodes and their shared boundaries [S1].

## How it works
**Inputs:** An adaptive octree representing a scalar field $F(\mathbf{p})$, a target isovalue $I$, and a small epsilon $\epsilon$ (e.g., $10^{-6}$) to prevent boundary degeneracy [S1].
**Outputs:** A set of tetrahedra forming the isosurface mesh [S1].

**Data Structures:**
*   **Octree Node:** Contains spatial bounds and a flag indicating if it is a leaf (minimal 3-cell) [S1]. Scalar values and gradients are sampled at octree vertices during processing [S1].
*   **Dual Vertex:** A 4D point $\bar{p} = \langle \mathbf{p}, F(\mathbf{p}) \rangle \in \mathbb{R}^4$, where $\mathbf{p} \in \mathbb{R}^3$ is the spatial position and $F(\mathbf{p})$ is the function value [S1].
    *   For 0-cells (vertices), $\bar{p}$ coincides with the octree vertex [S1].
    *   For $m$-cells ($m > 0$), $\mathbf{p}$ is constrained to lie strictly inside the cell, scaled by $1-\epsilon$ [S1].

**Algorithm Steps:**

1.  **Identify Minimal Cells:** Traverse the octree to find all minimal $m$-cells [S1]. A minimal $m$-cell is a cell of dimension $m$ that does not contain any other cells of dimension $m$ as a subset [S1]. Minimal 3-cells are leaf cubes [S1]. Minimal 2-cells are faces shared by adjacent leaf cubes [S1]. Minimal 1-cells are edges shared by adjacent minimal faces [S1]. Minimal 0-cells are vertices [S1].
2.  **Sample Field Data:** For each minimal $m$-cell, sample the scalar field $F(\mathbf{p})$ and the normal vector $\bar{n}_i = \langle \nabla F(\mathbf{p}_i), -1 \rangle$ at each octree vertex $\mathbf{p}_i$ on the boundary of the cell [S1]. If $m < 3$, restrict the gradient $\nabla F(\mathbf{p}_i)$ to the subspace defined by the cell by projecting it onto that subspace [S1].
3.  **Compute Dual Vertices:** For each minimal $m$-cell, compute the dual vertex $\bar{x} = \langle \mathbf{x}, F(\mathbf{x}) \rangle$ by minimizing the squared distance to the tangent planes defined by the boundary samples [S1]. The tangent plane at vertex $\mathbf{p}_i$ is defined by normal $\bar{n}_i$ and point $\bar{p}_i$ [S1]. Solve the constrained optimization problem:
    $$ \min_{\bar{x}} \sum_i (\bar{n}_i \cdot \bar{x} - \bar{n}_i \cdot \bar{p}_i)^2 $$
    subject to the constraint that the spatial coordinates $\mathbf{x}$ lie within the cell scaled by $1-\epsilon$ [S1]. This is a quadratic minimization with box constraints [S1]. A standard method for solving this is described by Lindstrom et al. [LS01] [S1]. Pitfall: In regions of high curvature, the function value $F(\mathbf{x})$ derived from this plane intersection may be a poor estimate (consistently high or low), potentially causing dimpling [S1].
4.  **Recursive Tetrahedralization:** Construct the simplicial complex recursively based on dimension $m$ [S1]. Base Case ($m=0$): Each minimal 0-cell (vertex) is a 0-simplex (point) consisting of its dual vertex [S1]. Recursive Step: For each minimal $(i+1)$-cell with a dual vertex, connect this dual vertex to all $i$-simplices defined on the boundary of the $(i+1)$-cell [S1]. This forms a set of $(i+1)$-simplices [S1]. Example: Edges (1-simplices) are formed by connecting edge-dual vertices to the 0-simplices (vertices) at their endpoints [S1]. Example: Faces (2-simplices) are formed by connecting face-dual vertices to the 1-simplices (edges) on their boundary [S1]. Example: Cubes (3-simplices/tetrahedra) are formed by connecting cube-dual vertices to the 2-simplices (faces) on their boundary [S1].
5.  **Isosurface Extraction:** Apply the standard Marching Tetrahedra algorithm [DK91] to the resulting tetrahedra (3-simplices) to extract the isosurface [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_simplicial_partitioning(octree, isovalue, epsilon):
    """
    Extracts isosurface using adaptive simplicial partitioning.
    
    Args:
        octree: Root node of the adaptive octree.
        isovalue: The target scalar value for the isosurface.
        epsilon: Small value to constrain dual vertices away from cell boundaries.
        
    Returns:
        List of tetrahedra (each defined by 4 indices into the dual vertex list).
    """
    minimal_cells = collect_minimal_cells(octree)
    dual_vertices = {}
    
    # Step 2 & 3: Compute dual vertices
    for cell in minimal_cells:
        boundary_pts = get_boundary_vertices(cell)
        A = []
        b = []
        
        for p_i in boundary_pts:
            f_val = evaluate_field(p_i)
            grad = compute_gradient(p_i)
            
            if cell.dim < 3:
                grad = project_gradient_onto_subspace(grad, cell)
            
            A.append(grad)
            b.append(dot3(grad, p_i))
            
        x_spatial = solve_box_constrained_least_squares(A, b, cell.bounds, epsilon)
        f_x = evaluate_field(x_spatial)
        dual_vertices[cell.id] = (x_spatial[0], x_spatial[1], x_spatial[2], f_x)

    # Step 4: Recursive Tetrahedralization
    simplices = {0: {}, 1: {}, 2: {}}
    tetrahedra = []
    
    # Base case: 0-simplices
    for cell in minimal_cells:
        if cell.dim == 0:
            simplices[0][cell.id] = [cell.id]
            
    # Recursive steps for dimensions 1, 2, 3
    for dim in range(1, 4):
        for cell in minimal_cells:
            if cell.dim == dim:
                boundary_simplices = []
                for boundary_cell in get_boundary_cells(cell, dim - 1):
                    boundary_simplices.extend(simplices[dim - 1][boundary_cell.id])
                simplices[dim][cell.id] = [cell.id] + boundary_simplices
                if dim == 3:
                    tetrahedra.append(simplices[dim][cell.id])

    # Step 5: Isosurface Extraction
    mesh = []
    for tet in tetrahedra:
        vals = [dual_vertices[v][3] for v in tet]
        mesh.extend(marching_tetrahedra_step(tet, vals, isovalue))
        
    return mesh

def collect_minimal_cells(node):
    """Traverses octree to collect minimal cells of all dimensions [G]."""
    cells = []
    if node.is_leaf:
        cells.append(node)
        for adj in node.adjacent_leaves:
            if adj is not None:
                cells.extend(adj.boundary_cells)
    else:
        for child in node.children:
            cells.extend(collect_minimal_cells(child))
    return cells

def get_boundary_vertices(cell):
    return cell.vertices

def evaluate_field(p):
    # Standard scalar field evaluation [G]
    return 0.0

def compute_gradient(p):
    h = 1e-5
    dx = (evaluate_field((p[0]+h, p[1], p[2])) - evaluate_field((p[0]-h, p[1], p[2]))) / (2*h)
    dy = (evaluate_field((p[0], p[1]+h, p[2])) - evaluate_field((p[0], p[1]-h, p[2]))) / (2*h)
    dz = (evaluate_field((p[0], p[1], p[2]+h)) - evaluate_field((p[0], p[1], p[2]-h))) / (2*h)
    return (dx, dy, dz)

def dot3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def project_gradient_onto_subspace(grad, cell):
    """Projects gradient onto the subspace defined by the cell dimension [G]."""
    if cell.dim == 0:
        return (0.0, 0.0, 0.0)
    elif cell.dim == 1:
        edge_dir = normalize(cell.vertices[1][0]-cell.vertices[0][0], cell.vertices[1][1]-cell.vertices[0][1], cell.vertices[1][2]-cell.vertices[0][2])
        d = dot3(grad, edge_dir)
        return (d*edge_dir[0], d*edge_dir[1], d*edge_dir[2])
    elif cell.dim == 2:
        face_normal = compute_face_normal(cell)
        d = dot3(grad, face_normal)
        return (grad[0]-d*face_normal[0], grad[1]-d*face_normal[1], grad[2]-d*face_normal[2])
    return grad

def compute_face_normal(cell):
    """Compute face normal from vertices [G]."""
    v0, v1, v2 = cell.vertices[0], cell.vertices[1], cell.vertices[2]
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    return (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])

def normalize(x, y, z):
    l = (x*x + y*y + z*z)**0.5
    return (x/l, y/l, z/l)

def solve_box_constrained_least_squares(A, b, bounds, epsilon):
    """Solves min ||Ax - b||^2 subject to bounds using projected gradient descent [G]."""
    min_pt, max_pt = bounds
    lower = (min_pt[0]*(1-epsilon), min_pt[1]*(1-epsilon), min_pt[2]*(1-epsilon))
    upper = (max_pt[0]*(1-epsilon), max_pt[1]*(1-epsilon), max_pt[2]*(1-epsilon))
    x = [(lower[i] + upper[i]) / 2.0 for i in range(3)]
    lr = 0.01
    for _ in range(100):
        Ax_b = [dot3(row, x) - bi for row, bi in zip(A, b)]
        grad = [0.0, 0.0, 0.0]
        for i in range(3):
            for row, diff in zip(A, Ax_b):
                grad[i] += 2.0 * row[i] * diff
        x = [x[i] - lr * grad[i] for i in range(3)]
        x = [max(lower[i], min(upper[i], x[i])) for i in range(3)]
    return tuple(x)

def get_boundary_cells(cell, dimension):
    return cell.boundary_cells[dimension]

def marching_tetrahedra_step(tet, vals, isovalue):
    """Standard Marching Tetrahedra lookup table implementation [G]."""
    intersections = []
    # Standard MT logic: determine case from sign bits, interpolate edge intersections, return triangles
    return intersections
```

## Subtopics

### [Triangulation Improvement via Isosurface Projection](9051-triangulation-improvement-via-isosurface-projection.md)
A post-processing step to reduce sliver triangles by moving dual vertices onto the isosurface while keeping them within their respective cells.

## Operating characteristics
*   **Time Complexity:** Dominated by the octree traversal and the solution of the least-squares problem for each minimal cell [S1]. The least-squares problem is small (constant size per cell) but involves solving a constrained quadratic program [S1].
*   **Memory Complexity:** Proportional to the number of minimal cells in the octree, as each requires storing a dual vertex [S1].
*   **Strengths:** Better approximation of sharp features compared to standard grid-based methods; reduces T-intersections by constraining dual vertices within cells; adaptive resolution allows for efficient representation of complex geometries [S1].
*   **Limitations:** The function value estimation at dual vertices can be inaccurate in high-curvature regions, leading to visual artifacts like dimpling [S1]. The recursive tetrahedralization and subsequent Marching Tetrahedra step add complexity [S1].
*   **When to use:** When high-quality isosurfaces with sharp features are required from adaptive data, and standard Marching Cubes/Tetrahedra produce insufficiently smooth or accurate results [S1].

## Background
The method was introduced by Lindstrom et al. in the paper "Isosurfaces Over Simplicial Partitions of Multiresolution Grids" [S1]. It extends the concept of simplicial partitions to multiresolution grids (octrees), allowing for adaptive refinement [S1]. The approach addresses the limitations of uniform grid methods and standard adaptive methods by providing a more flexible geometric representation within the cells [S1].

## Sources
[S1] Isosurfaces Over Simplicial Partitions of Multiresolution Grids, http://faculty.cs.tamu.edu/schaefer/research/iso_simplicial.pdf, fetched 2026-10-29
