# Adaptive Contouring via Octree Vertex Clustering

Also called: Adaptive Simplification, Octree-based Vertex Clustering

## Overview
Adaptive Contouring via Octree Vertex Clustering constructs multi-resolution iso-surfaces by clustering vertices of child cells in an octree into a single vertex in a topologically safe manner [S1][S2, unofficial]. It allows an arbitrary number of vertices per cell to significantly reduce polygon count in flat regions, addressing the restrictive single-vertex-per-cell limitation of standard Dual Contouring [S1][S2, unofficial]. Unlike its siblings, it explicitly builds a vertex tree to manage hierarchical simplification and uses QEF minimization to determine the position of clustered vertices [S1][S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   An octree representation of the scalar field [S1][S2, unofficial].
*   An error threshold $\epsilon$ [S1][S2, unofficial].

**Outputs:**
*   A triangle mesh representing the iso-surface [S1][S2, unofficial].
*   Vertices are those marked collapsible that do not have any collapsible ancestors in the vertex tree [S1][S2, unofficial].

### Data Structures
**Vertex Structure:**
Each vertex in the vertex tree contains:
1.  **Parent Pointer:** A reference to the parent vertex in the vertex tree (initially `NULL`) [S1][S2, unofficial].
2.  **QEF:** The Quadratic Error Function matrix and vector associated with the vertex [S1][S2, unofficial].
3.  **Error:** The value of the QEF evaluated at the vertex's current position [S1][S2, unofficial].
The vertex position is computed during QEF minimization [G].

**Octree Cell Structure:**
*   **Collapsed Flag:** A boolean indicating if the cell is collapsed (all clustered vertices satisfy the collapsible criterion and all children are leaves or marked collapsed) [S1][S2, unofficial].

### Algorithm Steps
1.  **Initialization:** Create a vertex tree starting with the vertices at the finest level of the octree [S1][S2, unofficial]. Flag all vertices as collapsible and set their parent pointers to `NULL` [S1][S2, unofficial].
2.  **Bottom-Up Traversal and Clustering:** Traverse octree cells from bottom to top [S1][S2, unofficial]. For each non-leaf cell, consider its eight children [S1][S2, unofficial]. Identify the 12 internal faces shared between these children (four for each Euclidean axis) [S1][S2, unofficial]. Cluster vertices at the root of the vertex tree that are topologically connected by edges dual to these 12 internal faces [S1][S2, unofficial]. For each cluster, combine their QEFs and minimize the error function to find the new vertex location and its associated error [S1][S2, unofficial]. If the new error is less than $\epsilon$, mark the new vertex as collapsible [S1][S2, unofficial].
3.  **Collapsed Cell Marking (Optimization):** Mark a cell as collapsed if all clustered vertices created in that cell satisfy the collapsible criterion and all children are either leaf cells or marked collapsed [S1][S2, unofficial]. This flag is used to truncate traversal in subsequent steps [S1][S2, unofficial].
4.  **Polygon Generation:** Traverse edges that exhibit a sign change [S1][S2, unofficial]. For each vertex on such an edge, follow the parent pointers up the vertex tree to find the last vertex marked as collapsible [S1][S2, unofficial]. Construct polygons connecting these resolved vertices [S1][S2, unofficial]. Discard polygons that collapse to an edge or a vertex [S1][S2, unofficial]. Truncate `cellProc` traversal when encountering a collapsed cell, and truncate `faceProc` traversal on a face if both adjacent cells are collapsed [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_contouring_octree_vertex_clustering(octree, error_threshold):
    # Step 1: Initialization
    vertex_tree = {}
    for v in collect_finest_level_vertices(octree):
        vertex_tree[v.id] = {
            'parent': None,
            'qef_A': v.qef_A,
            'qef_b': v.qef_b,
            'error': v.error,
            'collapsible': v.error < error_threshold
        }

    # Step 2: Bottom-Up Traversal and Clustering
    for cell in collect_non_leaf_cells_bottom_up(octree):
        children = cell.children
        internal_faces = compute_internal_faces(children)
        clusters = find_topologically_connected_vertices(children, internal_faces, vertex_tree)
        
        for cluster in clusters:
            combined_A = sum(v['qef_A'] for v in cluster)
            combined_b = sum(v['qef_b'] for v in cluster)
            new_pos = minimize_qef(combined_A, combined_b)
            new_error = evaluate_qef(combined_A, combined_b, new_pos)
            
            new_vertex = {
                'parent': None,
                'qef_A': combined_A,
                'qef_b': combined_b,
                'error': new_error,
                'collapsible': new_error < error_threshold
            }
            new_id = generate_unique_vertex_id()
            vertex_tree[new_id] = new_vertex
            
            for v in cluster:
                vertex_tree[v.id]['parent'] = new_id
            
            # Step 3: Collapsed Cell Optimization
            if all(vertex_tree[v.id]['collapsible'] for v in cluster) and all_is_leaf_or_collapsed(cell):
                cell.collapsed = True
            else:
                cell.collapsed = False

    # Step 4: Polygon Generation
    triangles = []
    for edge in collect_sign_change_edges(octree):
        resolved = []
        for v in edge.vertices:
            current = v
            while current is not None:
                if vertex_tree[current.id]['collapsible']:
                    resolved.append(vertex_tree[current.id])
                current = vertex_tree[current.id]['parent']
        if len(resolved) >= 3:
            triangles.append(create_triangle(resolved))
        # Discard degenerate polygons (edge or vertex) [S1][S2, unofficial]

    return triangles

# Helper implementations (standard operations or source-not-given steps)
def collect_finest_level_vertices(octree):
    # Recursively traverse octree to collect leaf-level edge intersection vertices [G]
    pass

def collect_non_leaf_cells_bottom_up(octree):
    # Returns non-leaf cells ordered from finest to coarsest [G]
    pass

def compute_internal_faces(children):
    # Returns the 12 internal faces shared among 8 children of an octree cell [G]
    pass

def find_topologically_connected_vertices(children, internal_faces, vertex_tree):
    # Uses recursive octree traversal algorithm from Ju et al. to find edges dual to internal faces [S1]
    pass

def all_is_leaf_or_collapsed(cell):
    return all(child.is_leaf() or child.collapsed for child in cell.children)

def collect_sign_change_edges(octree):
    # Enumerates octree edges where scalar field values change sign [G]
    pass

def evaluate_qef(A, b, x):
    # Computes x^T A x - 2 b^T x [G]
    Ax = [sum(A[i][j] * x[j] for j in range(3)) for i in range(3)]
    return sum(x[i] * Ax[i] for i in range(3)) - 2 * sum(b[i] * x[i] for i in range(3))

def minimize_qef(A, b):
    # Solve 3x3 linear system Ax = b [G]
    pass

def create_triangle(vertices):
    return (vertices[0], vertices[1], vertices[2])
```

### Parameters
*   **error_threshold ($\epsilon$):** The maximum allowed QEF error for a vertex to be considered collapsible. If the error associated with a vertex is less than this threshold, it is marked as collapsible [S1][S2, unofficial].

### Pitfalls and Edge Cases
*   **Non-Manifold Topology:** Clustering topologically connected vertices without additional constraints may yield non-manifold topology (e.g., threads collapsing to single polygons or non-manifold edges) [S1][S2, unofficial]. This is addressed in the sibling article [Manifold Dual Contouring](2138-manifold-dual-contouring.md) [S1][S2, unofficial].
*   **Degenerate Polygons:** If the resulting polygon collapses to an edge or a vertex, it must be discarded [S1][S2, unofficial].
*   **Precision:** QEF minimization requires solving a linear system. Numerical stability should be considered, especially for flat regions where the QEF matrix may be ill-conditioned [G].
*   **Arbitrary Intersections:** The method can handle an arbitrary number of intersections per edge, which is an advantage over some other methods [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The clustering phase involves a bottom-up traversal of the octree [S1][S2, unofficial]. For each non-leaf cell, vertices are clustered by combining QEFs and minimizing them [S2, unofficial]. The polygon generation phase also traverses the octree, but can be optimized by truncating collapsed cells [S1][S2, unofficial].
*   **Memory Complexity:** Requires storing the vertex tree, QEFs for each vertex, and octree structure [S1][S2, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with the resolution of the octree and the complexity of the surface. Flat regions are simplified more aggressively, reducing polygon count [S1][S2, unofficial].
*   **Strengths:**
    *   Reduces polygon count in flat regions [S1][S2, unofficial].
    *   Allows arbitrary number of vertices per cell, unlike standard Dual Contouring [S1][S2, unofficial].
    *   Topologically safe clustering (though may produce non-manifold results without additional constraints) [S1][S2, unofficial].
*   **Limitations:**
    *   May produce non-manifold topology [S1][S2, unofficial].
    *   Optimization via collapsed cells requires careful implementation to ensure correctness [S1][S2, unofficial].
*   **When to Use:** When a multi-resolution iso-surface is desired, and the surface has large flat regions that can be simplified [S1][S2, unofficial].
*   **When Not to Use:** When manifold topology is strictly required (use [Manifold Dual Contouring](2138-manifold-dual-contouring.md) instead) [S1][S2, unofficial].

## Background
*   **Origin:** The method was introduced in the paper "Manifold Dual Contouring" by Yu et al. [S1][S2, unofficial]. It builds upon the Dual Contouring (DC) method, which was restrictive in allowing only one vertex per cell [S1][S2, unofficial].
*   **History:** The method was developed to address the large number of polygons in flat regions produced by uniform contouring algorithms [S1][S2, unofficial]. It uses the recursive octree traversal algorithm from Ju et al. to efficiently find topologically connected vertices [S1][S2, unofficial].
*   **Usage:** Used in surface extraction from volumetric data, particularly when adaptive resolution is beneficial [S1][S2, unofficial].

## Sources
[S1] Manifold Dual Contouring, https://doi.org/10.1109/tvcg.2007.1012, fetched 2026-10-26
[S2] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
