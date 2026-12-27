# Point Implicit Contouring (PIC)

Also called: PIC with implicit connectivity, Point with Implicit Connectivity, Point-based implicit contouring

## Overview
Point Implicit Contouring (PIC) is a sparse voxel storage format that represents a 3D object as a dense voxel grid of material indices or signs, combined with a sparse set of points lying on the object's surface within boundary cells [S1]. Unlike formats that store explicit topology or continuous surface definitions, PIC derives mesh connectivity implicitly from the voxel data (signs or material indices at cell corners) using dual triangulation methods [S1]. It is distinguished from its sibling [Ray-Rep](8022-ray-representation.md) by supporting surface smoothing and eliminating the need for post-editing regularization, though it trades off some CSG speed for this flexibility [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   A uniform Cartesian grid $C$ of size $n \times n \times n$ cells per block [S1].
*   A dense voxel grid $V$ storing material indices or binary signs at the grid nodes (corners) [S1].
*   A sparse set of points $S$ associated with inhomogeneous cells [S1].

**Outputs:**
*   A polygonal mesh where vertices are the points in $S$ and connectivity is determined by the triangulation algorithm applied to the voxel data [S1].

### Data Structures
Each block of the landscape is stored as two arrays:

1.  **Voxel Grid ($V$):** A dense 3D array of integers [S1].
    $$ V = \{ v_{i,j,k} \in \mathbb{Z} \mid i, j, k \in \mathbb{N}, 0 \le i, j, k \le n \} $$
    $v_{i,j,k}$ represents the material index or sign (inside/outside) at the node $(i,j,k)$, which corresponds to the corners of cell $c_{i,j,k}$ [S1].

2.  **Point Cloud ($S$):** A sparse 3D array of 3D vectors [S1].
    $$ S = \{ p_{i,j,k} \in \mathbb{R}^3 \mid i, j, k \in \mathbb{Z}, 0 \le i, j, k < n \land c_{i,j,k} \text{ is inhomogeneous} \} $$
    $p_{i,j,k}$ is the position of a sharp vertex located inside cell $c_{i,j,k}$ [S1]. A cell is **inhomogeneous** if its corners do not have identical materials or signs [S1].

**Memory Layout Details:**
*   **Vertex Quantization:** Sharp vertex positions $p_{i,j,k}$ are quantized relative to the cell boundaries (Axis-Aligned Bounding Box) [S1]. 8 bits per coordinate component are sufficient [S1].
*   **Ghost Cells:** To handle boundary conditions, layers of dummy cells are added [S1]. These "ghost cells" (or halo cells) duplicate data from neighboring blocks and are physically located within the neighbor's memory space [S1].
    *   For seamlessness (no gaps): Overlap adjacent blocks by a layer of thickness equal to one cell [S1].
    *   For smooth normals: Overlap blocks by a layer of thickness equal to two cells [S1].
*   **Optimal Block Size:** For interactive performance, a block size of $32^3$ cells is optimal [S1].

### Algorithm Steps

#### 1. Identification of Boundary Cells
Iterate through all cells $c_{i,j,k}$ in the grid $C$ [S1]. A cell is marked as a boundary (inhomogeneous) cell if the values $v_{i,j,k}$ at its eight corners are not all identical [S1]. Points are stored only for inhomogeneous cells [S1].

#### 2. Triangulation (Mesh Generation)
Connect the stored sharp vertices to form a polygonal mesh [S1]. Any cell-based dual triangulation method can be used, such as Dual Contouring (DC) or Dual Marching Cubes (DMC) [S1].
*   If using **DC**, one sharp vertex is created per boundary cell [S1].
*   If using **DMC**, one to four sharp vertices may be created per boundary cell depending on the sign configuration [S1].

**Inter-cell Dependency Handling:**
Dual triangulation methods have inter-cell dependencies [S1]. To generate a seamless mesh connecting a block to its neighbors, adjacent boundary cells from neighboring blocks must be included in the triangulation process [S1]. This is achieved using ghost cells.
*   **Pitfall:** Polygons formed by ghost cells are used *only* for boundary conditions (seamlessness and smooth normals) and must **NOT** be included in the final polygonal mesh output [S1].

#### 3. Hermite Data Computation (On-Demand)
Hermite data (intersection points and unit surface normals) is not stored explicitly [S1]. It is computed on demand, typically before editing operations [S1].
1.  Create a partial contour (fragment of the polygonal mesh) using the chosen triangulation method (DC/DMC) [S1].
2.  Intersect this partial contour with the active edges of the cells to find intersection points and unit surface normals (Hermite data) [S1].

#### 4. CSG Operations (Boolean Editing)
To perform boolean operations (e.g., union, intersection, difference):
1.  Build a partial contour using a dual triangulation algorithm (DC/DMC) [S1].
2.  Intersect the fragment with active cell edges to obtain Hermite data (segments) [S1].
3.  Perform CSG operations on the voxel grid (points) and the Hermite data (segments) [S1].
4.  Compute new sharp vertex positions based on the result [S1].
*   **Quality:** Even with 8-bit quantization, PIC ensures high-quality reconstruction of sharp edges and corners after boolean operations [S1].

#### 5. Surface Smoothing
PIC supports surface smoothing to remove unwanted sharp edges or improve triangle quality [S1].
1.  Identify vertices in active cells affected by smoothing [S1].
2.  Shift the position of a vertex to the center of mass of vertices from neighboring active cells [S1].
3.  **Constraint:** Average only vertices from neighbors that share an **active face** with the current cell [S1]. A cubic cell has up to six active faces [S1].

#### 6. Post-Editing Update
After editing operations, the ghost cells of all affected blocks must be updated (halo exchange) before triangulation to maintain consistency across block boundaries [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_mesh(block_voxels, block_points, ghost_cells, n):
    """Generates a manifold polygonal mesh from PIC data."""
    faces = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if not is_inhomogeneous(block_voxels, i, j, k, ghost_cells):
                    continue
                sharp_vertex = block_points[(i, j, k)]
                cell_faces = dual_triangulate(block_voxels, sharp_vertex, (i, j, k), ghost_cells)
                # Exclude triangles that use vertices outside the primary block
                valid_faces = [f for f in cell_faces if is_inside_primary_block(f, i, j, k, n)]
                faces.extend(valid_faces)
    return faces

def get_voxel_value(voxels, i, j, k, ghost_cells):
    """Retrieves voxel value, falling back to ghost cells for boundary indices."""
    if 0 <= i < voxels.shape[0] and 0 <= j < voxels.shape[1] and 0 <= k < voxels.shape[2]:
        return voxels[i, j, k]
    return ghost_cells.get((i, j, k), 0)

def is_inhomogeneous(voxels, i, j, k, ghost_cells):
    """Checks if the corners of cell (i,j,k) have different material indices or signs."""
    v000 = get_voxel_value(voxels, i, j, k, ghost_cells)
    return not all(get_voxel_value(voxels, i+dx, j+dy, k+dz, ghost_cells) == v000
                   for dx in (0, 1) for dy in (0, 1) for dz in (0, 1))

def dual_triangulate(voxels, sharp_vertex, cell_idx, ghost_cells):
    """
    Dual Contouring step for a single cell [G].
    Connects the sharp vertex to the midpoints of cell edges crossed by the surface.
    Returns a list of triangles (each triangle is a list of 3 vertices).
    """
    i, j, k = cell_idx
    # Get corner signs
    corners = {}
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                corners[(dx, dy, dz)] = get_voxel_value(voxels, i+dx, j+dy, k+dz, ghost_cells)

    # Find cut edges and compute intersection points (midpoints)
    cut_edges = []
    edge_dirs = [
        ((0,0,0), (1,0,0)), ((0,0,0), (0,1,0)), ((0,0,0), (0,0,1)),
        ((1,0,0), (1,1,0)), ((1,0,0), (1,0,1)),
        ((0,1,0), (1,1,0)), ((0,1,0), (0,1,1)),
        ((0,0,1), (1,0,1)), ((0,0,1), (0,1,1)),
        ((1,1,0), (1,1,1)), ((1,0,1), (1,1,1)), ((0,1,1), (1,1,1))
    ]
    for p1, p2 in edge_dirs:
        if corners[p1] != corners[p2]:
            mid = ((i + p1[0] + p2[0])/2, (j + p1[1] + p2[1])/2, (k + p1[2] + p2[2])/2)
            cut_edges.append(mid)

    # Form triangles connecting sharp_vertex to each cut edge with consistent winding
    triangles = []
    for p1, p2 in cut_edges:
        triangles.append([sharp_vertex, p1, p2])
    return triangles

def is_inside_primary_block(face, i, j, k, n):
    """Checks if all vertices of a triangle lie within the primary block's cell range."""
    for v in face:
        if not (i <= v[0] <= i+1 and j <= v[1] <= j+1 and k <= v[2] <= k+1):
            return False
    return True

def smooth_surface(block_points, block_voxels, ghost_cells):
    """
    Smooths vertex positions by moving them to the center of mass
    of vertices from neighboring active cells sharing an active face.
    """
    for cell_idx, vertex in list(block_points.items()):
        if not is_inhomogeneous(block_voxels, cell_idx[0], cell_idx[1], cell_idx[2], ghost_cells):
            continue
        neighbors = get_active_neighbors_sharing_face(cell_idx, block_voxels, ghost_cells)
        if not neighbors:
            continue
        avg_x = sum(block_points[n][0] for n in neighbors) / len(neighbors)
        avg_y = sum(block_points[n][1] for n in neighbors) / len(neighbors)
        avg_z = sum(block_points[n][2] for n in neighbors) / len(neighbors)
        block_points[cell_idx] = (avg_x, avg_y, avg_z)

def get_active_neighbors_sharing_face(cell_idx, voxels, ghost_cells):
    """Returns indices of neighboring inhomogeneous cells sharing a face."""
    i, j, k = cell_idx
    neighbors = []
    for di, dj, dk in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
        ni, nj, nk = i+di, j+dj, k+dk
        if is_inhomogeneous(voxels, ni, nj, nk, ghost_cells):
            neighbors.append((ni, nj, nk))
    return neighbors
```

## Operating characteristics
*   **Time Complexity:** Triangulation speed is lower than [Ray-Rep](8022-ray-representation.md) but higher than other voxel formats [S1]. CSG operations are slightly slower than Ray-Rep [S1].
*   **Memory Complexity:** Medium uncompressed memory usage [S1]. The dense voxel grid dominates memory, while the point cloud is sparse [S1].
*   **Performance:** Tested on Intel Core i7-2600K @ 3.40 GHz with 16 GB RAM [S1]. Optimal block size for interactivity is $32^3$ cells [S1].
*   **Strengths:**
    *   Supports surface smoothing [S1].
    *   No need for regularization after editing (unlike Ray-Rep) [S1].
    *   High-quality reconstruction of sharp edges/corners after boolean operations [S1].
    *   Wide functionality for voxel terrain design [S1].
*   **Limitations:**
    *   Inter-cell dependencies require ghost cells and halo exchanges, complicating parallelization [S1].
    *   Seams and gaps may appear between adjacent blocks after editing if data is not periodically synchronized [S1].
    *   Lower CSG speed compared to Ray-Rep [S1].

## Background
Point Implicit Contouring was proposed as a representation for voxel terrains in virtual reality systems [S1]. It was introduced in a 2019 study comparing various voxel storage formats, highlighting its advantages in editing and smoothing capabilities over ray-based representations [S1]. The method builds on the concept of sparse voxel grids but adds explicit point storage for surface vertices while retaining implicit connectivity [S1].

## Sources
[S1] REPRESENTATION AND STORAGE OF VOXEL TERRAIN FOR DESIGNING VIRTUAL REALITY SYSTEMS, https://doi.org/10.26102/2310-6018/2019.24.1.019, fetched 2026-10-26
