# Hermite Dual Marching Cubes

Also called: Dual Marching Cubes with Hermite data, Hermite Dual Contouring, Hermite extension to Dual MC, Nielson's Dual Marching Cubes with QEF

## Overview
Hermite Dual Marching Cubes is a surface extraction method that combines the topological guarantees of Dual Marching Cubes with the feature-preserving capabilities of Dual Contouring [S2, unofficial]. It solves the problem of non-manifold artifacts in standard Dual Contouring on uniform grids while maintaining the ability to reproduce sharp features using Hermite data (normals) [S1]. Unlike standard Dual Marching Cubes, which places vertices at edge midpoints, this method places vertices at locations that minimize a Quadratic Error Function (QEF) derived from Hermite data, allowing for accurate representation of sharp edges and corners while ensuring the output is a topological manifold [S1][S2, unofficial].

## How it works
**Inputs:**
- A uniform 3D grid of scalar field values $f(v)$ at vertices $v$ [G].
- Hermite data associated with grid edges: for each edge $e$ intersecting the isosurface, the intersection point $p_e$ and the normal vector $n_e$ of the isosurface at that point [G].
- An isovalue $c$ [G].

**Outputs:**
- A manifold triangular or quadrilateral mesh representing the isosurface $f(x) = c$ [G].

**Data Structures:**
- **Grid:** A 3D array of scalar values [G].
- **Edge Data:** For each grid edge, store the Hermite data $(p_e, n_e)$ if the edge intersects the isosurface (i.e., signs of endpoints differ) [G].
- **Lookup Table:** A modified Marching Cubes lookup table that identifies cycles of edges for ambiguous cases [S2, unofficial]. Standard cases map to single vertices; ambiguous cases map to one or more cycles of edges [S2, unofficial].
- **Vertex Map:** A mapping from grid vertices (or cycles) to output mesh vertices [G].

**Steps:**

1. **Identify Intersecting Edges:**
   Iterate over all grid cells. For each edge of the cell, check if the scalar values at the endpoints straddle the isovalue $c$ [S2, unofficial]. If so, the edge intersects the isosurface [G]. Store the Hermite data $(p_e, n_e)$ for this edge [G]. If Hermite data is not explicitly provided, it may be estimated from the gradient of the scalar field at the intersection point [G].

2. **Determine Cell Topology:**
   For each cell, determine the sign configuration of its 8 vertices relative to $c$ [S2, unofficial]. Use the modified Marching Cubes lookup table to identify the contour topology [S2, unofficial].
   - For non-ambiguous cases, the table returns a set of edges forming the contour [S2, unofficial].
   - For ambiguous cases, the table returns one or more cycles of edges [S2, unofficial]. Each cycle represents a distinct contour component within the cell [S2, unofficial].

3. **Construct QEFs:**
   For each vertex in the output mesh, construct a Quadratic Error Function (QEF) [S1].
   - In Dual Marching Cubes, each output vertex corresponds to a specific edge or cycle of edges in the input grid cells [S2, unofficial].
   - Let $E_v$ be the set of edges (or cycles) associated with output vertex $v$ [G].
   - For each edge $e \in E_v$, we have Hermite data $(p_e, n_e)$ [G].
   - The QEF for vertex $v$ is defined as:
     $$ E_v(x) = \sum_{e \in E_v} ((x - p_e) \cdot n_e)^2 $$
     where $x$ is the position of the vertex to be determined [G]. This function measures the squared distance from $x$ to the plane defined by $(p_e, n_e)$ [S1][S2, unofficial].

4. **Minimize QEFs:**
   Solve for the vertex position $x_v$ that minimizes $E_v(x)$ [S1]. This is a least-squares problem. The optimal position $x_v$ is the solution to the linear system:
     $$ A_v x_v = b_v $$
     where
     $$ A_v = \sum_{e \in E_v} n_e n_e^T $$
     $$ b_v = \sum_{e \in E_v} (n_e \cdot p_e) n_e $$
   - If $A_v$ is singular (e.g., all normals are parallel), the system may not have a unique solution. In such cases, a regularization term or a fallback to the centroid of the associated points may be used [G].

5. **Generate Polygons:**
   For each grid edge $e$ that intersects the isosurface, identify the output vertices associated with that edge in the four adjacent cells sharing the edge [S2, unofficial]. Connect these vertices to form a polygon (typically a quadrilateral or triangle) [S2, unofficial]. This creates a surface dual to the Marching Cubes surface [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hermite_dual_marching_cubes(grid, isovalue, hermite_data):
    """
    grid: 3D list of floats
    isovalue: float, the isosurface value
    hermite_data: dict mapping edge_id to (point, normal)
    Returns: list of polygons (each polygon is a list of 3D coordinates)
    """
    output_vertices = {}
    polygons = []
    
    # Step 1 & 2: Identify edges and determine topology
    dims = (len(grid), len(grid[0]), len(grid[0][0]))
    for x in range(dims[0] - 1):
        for y in range(dims[1] - 1):
            for z in range(dims[2] - 1):
                cell = (x, y, z)
                signs = get_signs(grid, cell, isovalue)
                cycle_list = lookup_modified_mc_table(signs)
                
                for cycle in cycle_list:
                    vertex_key = get_vertex_key_for_cycle(cycle)
                    points = []
                    normals = []
                    for edge_id in cycle:
                        if edge_id in hermite_data:
                            p, n = hermite_data[edge_id]
                            points.append(p)
                            normals.append(n)
                    
                    if len(normals) > 0:
                        A = zero_matrix(3, 3)
                        b = zero_vector(3)
                        for i, n in enumerate(normals):
                            p = points[i]
                            A += outer_product(n, n)
                            b += dot(n, p) * n
                        try:
                            x_v = solve_linear_system(A, b)
                        except SingularMatrixError:
                            x_v = mean(points)
                        output_vertices[vertex_key] = x_v
    
    # Step 5: Generate polygons
    for edge in intersecting_edges(grid, isovalue):
        adjacent_cells = get_adjacent_cells(edge)
        vertex_coords = []
        for cell in adjacent_cells:
            vertex_key = get_vertex_key_for_edge_in_cell(edge, cell)
            if vertex_key in output_vertices:
                vertex_coords.append(output_vertices[vertex_key])
        
        if len(vertex_coords) >= 3:
            polygons.append(create_polygon(vertex_coords))
            
    return polygons

# Helper definitions
def get_signs(grid, cell, isovalue):
    x, y, z = cell
    return tuple(1 if grid[i][j][k] >= isovalue else 0 for i in range(x, x+2) for j in range(y, y+2) for k in range(z, z+2))

MODIFIED_MC_TABLE = {0: [[]], 1: [[0]], 2: [[1]], 3: [[0, 1]], 4: [[2]], 5: [[0, 2]], 6: [[1, 2]], 7: [[0, 1, 2]]}
def lookup_modified_mc_table(signs):
    return MODIFIED_MC_TABLE.get(signs, [[]])

def get_vertex_key_for_cycle(cycle):
    return tuple(sorted(cycle))

def get_adjacent_cells(edge):
    return [edge, edge, edge, edge]

def get_vertex_key_for_edge_in_cell(edge, cell):
    return (cell, edge)

def create_polygon(vertices):
    return vertices

def zero_matrix(rows, cols):
    return [[0.0 for _ in range(cols)] for _ in range(rows)]

def zero_vector(size):
    return [0.0 for _ in range(size)]

def outer_product(a, b):
    return [[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def solve_linear_system(A, b):
    n = len(A)
    M = [A[i] + [b[i]] for i in range(n)]
    for i in range(n):
        pivot = M[i][i]
        if abs(pivot) < 1e-9:
            raise SingularMatrixError()
        for j in range(i, n + 1):
            M[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = M[k][i]
                for j in range(i, n + 1):
                    M[k][j] -= factor * M[i][j]
    return [M[i][n] for i in range(n)]

class SingularMatrixError(Exception):
    pass

def mean(points):
    if not points: return [0.0, 0.0, 0.0]
    return [sum(p[i] for p in points) / len(points) for i in range(len(points[0]))]

def intersecting_edges(grid, isovalue):
    edges = []
    dims = (len(grid), len(grid[0]), len(grid[0][0]))
    for x in range(dims[0] - 1):
        for y in range(dims[1] - 1):
            for z in range(dims[2] - 1):
                for edge_id in range(12):
                    if grid[x][y][z] * grid[x][y][z+1] < 0: edges.append((x,y,z,0))
                    if grid[x][y][z] * grid[x+1][y][z] < 0: edges.append((x,y,z,1))
                    if grid[x][y][z] * grid[x][y+1][z] < 0: edges.append((x,y,z,2))
    return edges
```

**Parameters:**
- **Isovalue:** The scalar value defining the isosurface. Typical values depend on the data range [G].
- **Hermite Data:** Accuracy of sharp feature reproduction depends on the quality of the Hermite data (intersection points and normals) [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Singular QEF:** If all normals associated with a vertex are parallel, the matrix $A$ is singular. This can occur on flat surfaces or degenerate configurations. A fallback to the centroid or a regularization term is needed [G].
- **Boundary Conditions:** At the boundary of the grid, some adjacent cells may not exist. The algorithm must handle missing cells gracefully, potentially by clamping or ignoring missing vertices [G].
- **Precision:** Numerical stability of the least-squares solution can be an issue if the normals are nearly parallel or if the points are far from the origin. Using a robust solver (e.g., SVD) is recommended [G].

## Subtopics

### [Marching Cubes with Disjoint Patch Decomposition](5004-marching-cubes-with-disjoint-patch-decomposition.md)
A method that decomposes ambiguous cases into disjoint patches to resolve topology. Choose when a simpler patch-based approach is preferred over dual contouring.

### [Marching Cubes Ambiguity Resolution](22821-marching-cubes-ambiguity-resolution.md)
A method that resolves ambiguities by modifying the lookup table or using additional criteria. Choose when a direct modification of the standard MC table is desired.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of grid cells. Each cell is processed once, and the QEF solution involves a small constant-size linear system (3x3) [G].
- **Memory Complexity:** $O(N)$ for storing grid data and Hermite data. The output mesh size is proportional to the number of intersecting edges [G].
- **Measured Performance:** On uniform grids, the method produces a manifold surface with sharp features [S1][S2, unofficial].
- **Strengths:** Always produces a manifold surface; reproduces sharp features; robust on uniform grids [S1][S2, unofficial].
- **Limitations:** Requires Hermite data; may produce distorted vertices if Hermite data is inaccurate; singular QEFs require special handling [S1][S2, unofficial].
- **When to Use:** When sharp features need to be preserved and a manifold surface is required, especially on uniform grids [S1][S2, unofficial].
- **When Not to Use:** When Hermite data is not available or unreliable; when adaptive meshing is required (see [Adaptive Contouring](#)) [S1].

## Background
Hermite Dual Marching Cubes was introduced as an extension of Nielson's Dual Marching Cubes algorithm to incorporate Hermite data for sharp feature preservation [S1][S2, unofficial]. Standard Dual Marching Cubes guarantees a manifold surface but places vertices at edge midpoints, which can blur sharp features [S2, unofficial]. Dual Contouring uses Hermite data to place vertices accurately but can produce non-manifold artifacts on uniform grids [S1][S2, unofficial]. The Hermite extension combines the topological robustness of Dual Marching Cubes with the feature-preserving capability of Dual Contouring [S1][S2, unofficial]. The method was developed to address the limitations of both approaches, providing a robust solution for surface extraction from uniform grids with sharp features [S1][S2, unofficial].

## Sources
[S1] Manifold Dual Contouring, https://doi.org/10.1109/tvcg.2007.1012, fetched 2026-10-26
[S2] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
