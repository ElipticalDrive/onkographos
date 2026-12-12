# Geometric Mesh Refinement

Also called: Curvature-Based Refinement, Geometric Mesh Creation

## Overview
Geometric Mesh Refinement is a post-processing step that creates a high-detail geometric mesh from a coarse mechanical mesh by refining edges and triangles based on normal angle differences [S1][S2, unofficial]. It solves the problem of insufficient surface resolution in implicit surface rendering by adaptively subdividing triangles where the surface curvature is high [S1]. Unlike red-green schemes which may not be anisotropic, this method produces anisotropic geometry suited to curvature directions, though it can introduce "ghost" points (T-vertices) in specific split cases [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A coarse mechanical mesh (initial geometric mesh), a scalar field function $F(\mathbf{x})$ defining the implicit surface, a user-defined normal angle threshold $\alpha_r$, and a maximum number of refinement passes $N_p$ [S1][S2, unofficial].
*   **Output:** A refined geometric mesh with higher triangle density in high-curvature regions [S1].

**Data Structures:**
*   **Triangle $\tau$:** Defined by three vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ and three edges $e_0, e_1, e_2$ [S2, unofficial].
*   **Normals:** Stored for each vertex and triangle centroid [S1].
*   **Edge Status:** Each edge is marked for refinement or not [S1].

**Parameters:**
*   $\alpha_r$: User-defined threshold for the angle between normals. If the angle exceeds $\alpha_r$, refinement is triggered [S1][S2, unofficial]. Typical values range from $18^\circ$ to $60^\circ$ [S1][S2, unofficial]. The minimal value $-\pi$ implies no refinement [S1][S2, unofficial].
*   $N_p$: Maximum number of refinement passes. Limits recursion to avoid infinite refinement in sharp areas [S1][S2, unofficial].

**Steps:**
1.  **Initialization:** Create an initial geometric mesh by copying the mechanical mesh [S1][S2, unofficial].
2.  **Pass Loop:** Repeat the following refinement pass up to $N_p$ times [S1]:
    3.  **Normal Computation:** Compute normals by measuring the gradient $\nabla F$ at all vertices and triangle centroids of the current mesh [S1].
    4.  **Edge Marking:** For each triangle $\tau$ with edges $e_0, e_1, e_2$:
        *   For each edge $e_i$ connecting vertices $\mathbf{u}$ and $\mathbf{v}$: If the angle between $\mathbf{n}(\mathbf{u})$ and $\mathbf{n}(\mathbf{v})$ is $> \alpha_r$, mark $e_i$ for refinement [S1][S2, unofficial].
        *   For each edge $e_i$ shared with a neighboring triangle $\tau'$: If the angle between the normal of $\tau$ and the normal of $\tau'$ is $> \alpha_r$, mark the *other* two edges of $\tau$ (not $e_i$) for refinement [S1].
    5.  **Refinement Decision:** For each triangle $\tau$:
        *   If no edges are marked, skip $\tau$ [S2, unofficial].
        *   If one edge is marked, split $\tau$ into two triangles by inserting a new vertex at the midpoint of the marked edge [S2, unofficial].
        *   If two edges are marked, split $\tau$ into four triangles [S1][S2, unofficial]. This involves refining the third (unmarked) edge as well to maintain proper triangulation [S2, unofficial]. The new vertex for this third edge is a "ghost" point (not projected to the surface) to match the neighboring triangle [S2, unofficial].
        *   If three edges are marked, split $\tau$ into four triangles (standard barycentric split) [S1][S2, unofficial].
        *   *Note on Two-Edge Split:* If two edges need refinement, choose the split direction that best fits the local curvature direction [S1].
    6.  **Vertex Projection:** For every newly created vertex that is *not* a ghost point, project its position onto the implicit surface using Newton-Raphson iteration [S1][S2, unofficial].
    7.  **Recursion:** Call `REFINE` recursively on all newly created triangles [S2, unofficial].
        *   *Guard:* Limit recursive depth to avoid infinite recursion in degenerate areas [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(v):
    return math.sqrt(dot(v, v))

def normalize(v):
    n = norm(v)
    if n == 0: return [0.0, 0.0, 0.0]
    return [x/n for x in v]

def angle_between(v1, v2):
    cos_a = dot(v1, v2) / (norm(v1) * norm(v2))
    cos_a = max(-1.0, min(1.0, cos_a))
    return math.acos(cos_a)

class Triangle:
    def __init__(self, verts, neighbors=None):
        self.verts = verts  # List of 3 [x,y,z] points
        self.neighbors = neighbors if neighbors else [None, None, None]

def compute_normal(field_func, point):
    eps = 1e-5
    grad = [0.0, 0.0, 0.0]
    for i in range(3):
        p_plus = [point[j] + (eps if j==i else 0) for j in range(3)]
        p_minus = [point[j] - (eps if j==i else 0) for j in range(3)]
        grad[i] = (field_func(p_plus) - field_func(p_minus)) / (2 * eps)
    return normalize(grad)

def project_to_surface(field_func, point, max_iter=10, tol=1e-4):
    current = list(point)
    for _ in range(max_iter):
        f_val = field_func(current)
        if abs(f_val) < tol:
            break
        grad = compute_normal(field_func, current)
        grad_norm_sq = dot(grad, grad)
        if grad_norm_sq == 0:
            break
        current = [current[i] - (f_val / grad_norm_sq) * grad[i] for i in range(3)]
    return current

def centroid_of(verts):
    return [sum(v[i] for v in verts) / 3.0 for i in range(3)]

def refine_triangle(triangle, field_func, alpha_r, max_depth, current_depth):
    if current_depth >= max_depth:
        return [triangle]

    normals_v = [compute_normal(field_func, v) for v in triangle.verts]
    normal_t = compute_normal(field_func, centroid_of(triangle.verts))
    
    neighbor_normals = []
    for n in triangle.neighbors:
        if n is not None:
            neighbor_normals.append(compute_normal(field_func, centroid_of(n.verts)))
        else:
            neighbor_normals.append([0.0, 0.0, 0.0])

    marked_edges = [False, False, False]

    for i in range(3):
        v1_idx = i
        v2_idx = (i + 1) % 3
        if angle_between(normals_v[v1_idx], normals_v[v2_idx]) > alpha_r:
            marked_edges[i] = True

    for i in range(3):
        if neighbor_normals[i] != [0.0, 0.0, 0.0]:
            if angle_between(normal_t, neighbor_normals[i]) > alpha_r:
                marked_edges[(i + 1) % 3] = True
                marked_edges[(i + 2) % 3] = True

    if not any(marked_edges):
        return [triangle]

    num_marked = sum(marked_edges)
    new_verts = [None, None, None]
    is_ghost = [False, False, False]

    for i in range(3):
        if marked_edges[i]:
            mid = [(triangle.verts[i][j] + triangle.verts[(i + 1) % 3][j]) / 2.0 for j in range(3)]
            new_verts[i] = mid
            is_ghost[i] = False

    if num_marked == 2:
        unmarked_idx = marked_edges.index(False)
        mid_unmarked = [(triangle.verts[unmarked_idx][j] + triangle.verts[(unmarked_idx + 1) % 3][j]) / 2.0 for j in range(3)]
        new_verts[unmarked_idx] = mid_unmarked
        is_ghost[unmarked_idx] = True

    for i in range(3):
        if marked_edges[i] and not is_ghost[i]:
            new_verts[i] = project_to_surface(field_func, new_verts[i])

    new_triangles = []
    m0, m1, m2 = new_verts[0], new_verts[1], new_verts[2]
    v0, v1, v2 = triangle.verts

    if num_marked == 1:
        marked_idx = marked_edges.index(True)
        if marked_idx == 0:
            new_triangles.append(Triangle([v0, m0, v2]))
            new_triangles.append(Triangle([v1, m0, v2]))
        elif marked_idx == 1:
            new_triangles.append(Triangle([v0, v1, m1]))
            new_triangles.append(Triangle([v0, m1, v2]))
        elif marked_idx == 2:
            new_triangles.append(Triangle([v0, v1, m2]))
            new_triangles.append(Triangle([v1, v2, m2]))
    else:
        # When two edges are marked, the split direction is chosen to best fit local curvature [S1]
        new_triangles.append(Triangle([v0, m0, m2]))
        new_triangles.append(Triangle([v1, m1, m0]))
        new_triangles.append(Triangle([v2, m2, m1]))
        new_triangles.append(Triangle([m0, m1, m2]))

    return [refine_triangle(t, field_func, alpha_r, max_depth, current_depth + 1) for t in new_triangles]
```

**Edge Cases and Pitfalls:**
*   **Ghost Points (T-Vertices):** When two edges are refined, the third edge is refined with a "ghost" point (not projected) to match the neighbor. These are T-vertices and can be noticeable when zooming very close [S2, unofficial].
*   **Missed Refinement:** The normal-based criterion may miss areas needing refinement (e.g., gaps or hernias) if all normals are aligned [S1][S2, unofficial]. Solutions include using a finer mechanical resolution or a Hessian-based criterion [S1][S2, unofficial].
*   **Infinite Recursion:** Recursive depth must be limited to avoid infinite recursion in degenerate areas [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Produces anisotropic geometry suited to curvature directions [S1].
*   **Limitations:** May miss refinement in regions with aligned normals (e.g., hernias) [S1][S2, unofficial]. Introduces T-vertices in specific cases [S2, unofficial]. Requires gradient computation for every vertex and centroid [S1].
*   **When to use:** When high-quality, curvature-adaptive meshing is required from a coarse mechanical mesh, and T-vertices are acceptable or can be handled by post-processing [S1].
*   **When not to use:** When strict T-vertex-free meshes are required (use red-green refinement instead) [S2, unofficial]. When the field function gradient is expensive or unavailable [S1].

## Background
Geometric Mesh Refinement was introduced in the context of dynamic triangulation of implicit surfaces, particularly for handling topology changes and large deformations [S1][S2, unofficial]. It was developed to provide a high-quality geometric mesh from a coarse mechanical mesh (e.g., from a finite element method) without requiring a globally fine mesh [S1]. The method is part of a pipeline that includes mechanical simulation and implicit surface extraction [S1].

## Sources
[S1] Twinned meshes for dynamic triangulation of implicit surfaces, https://doi.org/10.1145/1268517.1268521, fetched 2026-10-26
[S2] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
