# Extended Trilinear Triangulation

Also called: Extended MC33, Extended Marching Cubes 33, Extended triangulation to the Marching Cubes 33 algorithm

## Overview
Extended Trilinear Triangulation is a topologically correct isosurface extraction method that extends the Marching Cubes 33 (MC33) algorithm by introducing a three-state vertex classification (`+`, `-`, `=`) to eliminate degenerate triangles while preserving the topological correctness of the trilinear interpolant [S1]. Unlike standard MC33 or earlier extended lookup tables (e.g., Raman and Wenger) which fail to represent the topology of ambiguous cases like Case 10 or 13, this method uses connectivity groups and an interior test to distinguish between topologically distinct configurations (Simple Leaf, Tunnel, Interior Point) [S1]. It solves the dual problem of triangle quality (degeneracy) and topological correctness (ambiguity) simultaneously [S1].

## How it works
### Inputs and Outputs
- **Input**: A scalar field $f$ sampled on a rectilinear grid $H$, an isovalue $\alpha$, and a unit cube defined by 8 vertices $v_0, \dots, v_7$ [S1].
- **Output**: A triangular mesh approximating the isosurface $\bar{S}_\alpha = \{x \in \mathbb{R}^3 \mid g(x) = \alpha\}$ within the cube, where $g$ is the trilinear interpolant [S1].

### Data Structures
- **Vertex Labels**: Each vertex $v_i$ is assigned a label $L(v_i) \in \{+, -, =\}$ [S1].
- **Groups**:
  - **Group of Vertices (GV)**: A set of vertices in a cube connected by a path of the same sign (positive or negative) along the edges or faces of the cube [S1].
  - **Group of Edges (GE)**: A set of edges intersected by the isosurface that are incident to vertices in the same GV [S1].
- **Intersection Points**: Midpoints of intersected edges are used as proxies for intersection locations in the convex hull construction [S1].

### Formulas
The trilinear interpolant $g(x,y,z)$ for a unit cube with vertices $v_0 \dots v_7$ is:
$$
\begin{aligned}
g(x,y,z) &= (1-x)(1-y)(1-z)f(v_0) + (1-x)(1-y)zf(v_4) \\
&\quad + (1-x)y(1-z)f(v_3) + (1-x)yzf(v_7) \\
&\quad + x(1-y)(1-z)f(v_1) + x(1-y)zf(v_5) \\
&\quad + xy(1-z)f(v_2) + xyzf(v_6)
\end{aligned}
$$
where $x,y,z \in [0,1]$ [S1].

### Parameters
- **Isovalue $\alpha$**: The scalar threshold for the isosurface [S1].
- **Interior Test**: The Chernyaev/Custodio test is used to determine the connectivity of vertex groups inside the cube [S1].

### Steps

1. **Vertex Classification**:
   For each vertex $v_i$ of the cube:
   - If $f(v_i) > \alpha$, label $L(v_i) = +$ (positive) [S1].
   - If $f(v_i) < \alpha$, label $L(v_i) = -$ (negative) [S1].
   - If $f(v_i) = \alpha$, label $L(v_i) = =$ (zero) [S1].

2. **Cube Classification**:
   - Count the number of vertices with labels `=` or `+` [S1].
   - If count $\le 4$, the cube is **Positive** [S1].
   - Otherwise, the cube is **Negative** [S1].

3. **Group Identification**:
   - Identify **Groups of Vertices (GV)**: Partition the positive vertices (in a positive cube) or negative vertices (in a negative cube) into sets where vertices in each set are connected by a path of the same sign along the cube's edges or faces [S1].
   - Identify **Groups of Edges (GE)**: For each GV, identify the intersected edges incident to the vertices in that GV [S1].

4. **Interior Test**:
   - Use the interior test (Chernyaev/Custodio) to determine if the groups of vertices are separated or joined inside the cube [S1].
   - Classify the cube into one of three categories:
     - **Simple Leaf**: Groups are separated [S1].
     - **Tunnel**: Groups are joined [S1].
     - **Interior Point**: Specific ambiguous configurations requiring special handling [S1].

5. **Triangulation**:
   Depending on the category and specific case (e.g., Case 13 subcases), apply one of the following triangulation methods [S1]:

   **A. Simple Leaves Triangulation**:
   - For each group $i$, let $G_i = GV_i \cup GE_i$ [S1].
   - Let $W_i$ be the set of intersection points (midpoints of edges in $GE_i$) and vertices in $GV_i$ labeled `=` or `+` [S1].
   - Construct the convex hull $conv(W_i)$ [S1].
   - If $conv(W_i)$ is 3D:
     - Triangulate the boundary $\partial(conv(W_i))$ [S1].
     - Remove triangles that lie entirely on the faces of the cube [S1].
   - If $conv(W_i)$ is 2D (contained in cube faces):
     - Return the triangulation of $conv(W_i)$ [S1].
     - **Exception**: If all cube vertices are `=`, generate no triangulation to avoid duplicates [S1].
   - **Duplicate Prevention**: Track grid faces already triangulated to prevent adjacent cubes from triangulating the same face twice [S1].

   **B. Tunnel Triangulation**:
   - Let $W$ be the set of midpoints of all intersected edges in the cube [S1].
   - Construct $conv(W)$ [S1].
   - If $conv(W)$ is 3D:
     - Triangulate the boundary $\partial(conv(W))$ [S1].
     - Remove triangles where all three vertices belong to the same Group of Edges ($GE_i$) [S1].

   **C. Interior Point Leaves Triangulation**:
   - If a face has all four edges intersected, connect pairs of edges based on the bilinear interpolant behavior on that face to form a polygonal curve [S1].
   - Add a vertex at the cube center [S1].
   - Form triangles connecting the center vertex to the segments of the polygonal curve [S1].

   **D. Case 13 Specifics**:
   - **Case 13.3**: One group of 4 positive vertices. Use the incident negative vertex. Apply Interior Point Leaves triangulation combined with Simple Leaves triangulation on the single negative vertex group [S1].
   - **Case 13.5.1**: Two groups of vertices. Apply Simple Leaves triangulation to both groups [S1].
   - **Case 13.5.2**: Two groups of vertices connected by the interior, with signal change diagonally opposite to one vertex group. Apply Tunnel triangulation combined with Simple Leaves triangulation in the region diagonally opposite to the one vertex positive group [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extended_trilinear_triangulation(cube_vertices, scalar_values, isovalue):
    # Step 1: Vertex Classification
    labels = []
    for i in range(8):
        if scalar_values[i] > isovalue:
            labels.append('+')
        elif scalar_values[i] < isovalue:
            labels.append('-')
        else:
            labels.append('=')

    # Step 2: Cube Classification
    pos_or_zero_count = sum(1 for l in labels if l in ['+', '='])
    is_positive_cube = pos_or_zero_count <= 4

    # Step 3: Group Identification
    # Identify Groups of Vertices (GV) and Groups of Edges (GE)
    # A GV is a connected component of vertices with the dominant sign (+ or -)
    # connected via paths of the same sign on cube edges/faces.
    # '=' vertices are included if connected to the dominant sign region.
    groups = identify_groups(labels, is_positive_cube)

    # Step 4: Interior Test
    # Determine if groups are separated or joined inside the cube.
    # Uses Chernyaev/Custodio test [S1]. Not detailed in sources [S1].
    category = interior_test(groups, scalar_values, isovalue)

    # Step 5: Triangulation
    triangles = []
    if category == 'SimpleLeaf':
        for group in groups:
            triangles.extend(simple_leaves_triangulation(group, labels, cube_vertices))
    elif category == 'Tunnel':
        triangles.extend(tunnel_triangulation(groups, labels, cube_vertices))
    elif category == 'InteriorPoint':
        triangles.extend(interior_point_leaves_triangulation(groups, labels, cube_vertices))

    return triangles

def identify_groups(labels, is_positive_cube):
    # Identify Groups of Vertices (GV) and Groups of Edges (GE) via graph traversal on cube edges/faces.
    # Not detailed in sources [S1].
    pass

def interior_test(groups, scalar_values, isovalue):
    # Interior test (Chernyaev/Custodio) determines if groups are separated or joined inside the cube.
    # Not detailed in sources [S1].
    pass

def simple_leaves_triangulation(group, labels, cube_vertices):
    group_vertices = [cube_vertices[i] for i in group if labels[i] in ['+', '=']]
    group_edges = get_intersected_edges_in_group(group, labels, cube_vertices)

    W = []
    for e in group_edges:
        W.append((e[0] + e[1]) / 2.0)
    for v in group_vertices:
        W.append(v)

    hull = compute_convex_hull_3d(W) # Compute 3D convex hull of points. Standard computational geometry routine [G].

    if hull.is_3d():
        boundary_tris = triangulate_3d_hull_boundary(hull) # Triangulate the boundary of a 3D convex hull. Standard routine [G].
        return [t for t in boundary_tris if not on_cube_face(t)]
    else:
        if all(labels[i] == '=' for i in range(8)):
            return []
        return triangulate_2d_hull(hull) # Triangulate a 2D convex hull. Standard routine [G].

def tunnel_triangulation(groups, labels, cube_vertices):
    all_edges = get_all_intersected_edges(labels, cube_vertices)
    W = [(e[0] + e[1]) / 2.0 for e in all_edges]

    hull = compute_convex_hull_3d(W) # Standard routine [G].

    if hull.is_3d():
        boundary_tris = triangulate_3d_hull_boundary(hull) # Standard routine [G].
        valid_tris = []
        for t in boundary_tris:
            if not all_vertices_in_same_group(t, groups):
                valid_tris.append(t)
        return valid_tris
    return []

def interior_point_leaves_triangulation(groups, labels, cube_vertices):
    polygon = get_polygonal_curve_from_faces(labels, cube_vertices)
    center = sum(cube_vertices, [0.0, 0.0, 0.0]) / 8.0 # Standard average [G].

    triangles = []
    for i in range(len(polygon)):
        v1 = polygon[i]
        v2 = polygon[(i + 1) % len(polygon)]
        triangles.append([center, v1, v2])
    return triangles

def get_intersected_edges_in_group(group, labels, cube_vertices):
    edges = []
    cube_edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    for i, j in cube_edges:
        if i in group and j in group:
            if labels[i] != labels[j] or labels[i] == '=' or labels[j] == '=':
                edges.append((cube_vertices[i], cube_vertices[j]))
    return edges

def get_all_intersected_edges(labels, cube_vertices):
    edges = []
    cube_edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    for i, j in cube_edges:
        if labels[i] != labels[j] or labels[i] == '=' or labels[j] == '=':
            edges.append((cube_vertices[i], cube_vertices[j]))
    return edges

def get_polygonal_curve_from_faces(labels, cube_vertices):
    # Connect edge midpoints on faces with 4 intersected edges based on bilinear interpolant behavior.
    # Not detailed in sources [S1].
    return []

def compute_convex_hull_3d(points):
    # Compute 3D convex hull of points. Standard computational geometry routine [G].
    pass

def triangulate_3d_hull_boundary(hull):
    # Triangulate the boundary of a 3D convex hull. Standard routine [G].
    pass

def triangulate_2d_hull(hull):
    # Triangulate a 2D convex hull. Standard routine [G].
    pass

def on_cube_face(triangle):
    # Check if triangle vertices lie on a cube face plane (x=0, x=1, y=0, y=1, z=0, z=1).
    # Standard geometric check [G].
    pass

def all_vertices_in_same_group(triangle, groups):
    # Check if all three vertices of the triangle belong to the same Group of Edges (GE).
    # Standard set membership check [G].
    pass
```

### Edge Cases and Pitfalls
- **Degenerate Triangles**: Occur in standard MC33 when a vertex equals the isovalue and is classified as positive, causing three incident edges to be intersected at the same point. The `=` label prevents this by excluding such vertices from the positive group's convex hull construction or handling them separately [S1].
- **Skinny Triangles**: Generated when two vertices are close to a grid vertex and the third is far. The convex hull method mitigates this by using midpoints and the interior test to better approximate the trilinear shape [S1].
- **Duplicate Faces**: If all vertices are `=`, no triangulation is generated. Additionally, the algorithm must track grid faces to ensure a face is not triangulated by two adjacent cubes [S1].
- **Topology Ambiguity**: Cases 6.1.1 and 6.1.2 have identical vertex/edge groups but different interpolant topology. The interior test is required to distinguish them [S1].

## Operating characteristics
- **Time Complexity**: The method involves graph traversal for group identification, an interior test (constant time per cube but complex logic), and convex hull construction (constant time for 8 points). It is comparable to MC33 but with higher constant factors due to the interior test and convex hull operations [S1].
- **Memory Complexity**: Requires storing vertex labels, groups, and intersection points per cube. No large lookup tables are needed beyond the logic for group connectivity and interior test [S1].
- **Performance**: The method produces topologically correct meshes with correct Betti numbers (e.g., $b_0=1, b_1=0, b_2=1$ for a simple closed surface) where Raman and Wenger's method fails (e.g., $b_0=4$) [S1].
- **Strengths**: Eliminates degenerate triangles; preserves topological correctness for all 33 cases of the trilinear interpolant; improves triangle quality compared to standard MC33 [S1].
- **Limitations**: More complex implementation than standard MC33; requires careful handling of the interior test and convex hulls; not given in the sources whether it is faster or slower than Asymptotic Decider in practice [S1].

## Background
- **Origin**: The base Marching Cubes algorithm was proposed by Lorensen and Cline in 1987 [S1]. Marching Cubes 33 was proposed by Chernyaev in 1995 to handle topological ambiguities [S1]. The extended lookup table concept was introduced by Raman and Wenger in 2008, but their method only covered 23 of 33 behaviors and failed on ambiguous cases like Case 10 [S1]. Extended Trilinear Triangulation extends MC33 to handle the `=` label and all 33 cases correctly [S1].
- **History**: The method was developed to address the lingering problems of triangle quality and topology correctness in isosurface extraction [S1]. It builds on the topologically correct Marching Cubes 33 algorithm [S1].

## Sources
[S1] An extended triangulation to the Marching Cubes 33 algorithm, https://doi.org/10.1186/s13173-019-0086-6, fetched 2026-10-26
