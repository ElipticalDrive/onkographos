# Topology Change Handling (Blending and Splitting)

Also called: Dynamic Topology Management, Surface Blending, Surface Splitting

## Overview
This method handles topological changes (blending and splitting) in dynamic implicit surface rendering by detecting changes on a high-resolution geometric mesh and applying corresponding modifications to a coarse mechanical mesh [S1, unofficial]. It decouples the mechanical simulation from the geometric representation to maintain stable physics while allowing high-detail rendering of merging or separating surfaces [S1, unofficial]. Unlike mass-spring systems which struggle with inverted elements and stability limits, this approach uses a robust Finite Element Method (FEM) for mechanics and adaptive refinement for geometry, enabling larger time steps and finer visual detail without increasing computational strain on the particle system [S1, unofficial].

## How it works
The method operates on two coupled meshes: a coarse **mechanical mesh** (used for physics simulation via FEM) and a fine **geometric mesh** (used for rendering and topology detection) [S1, unofficial]. Topology changes are detected on the geometric mesh; when detected, the mechanical mesh is modified, and the geometric mesh is regenerated [S1, unofficial].

### Data Structures
*   **Mechanical Mesh**: A triangulation of vertices and triangles used for physics simulation [S1, unofficial].
*   **Geometric Mesh**: A refined triangulation derived from the mechanical mesh, used for rendering and topology detection [S1, unofficial].
*   **Border List**: A linked list of border edges (edges belonging to only one triangle), representing a hole in the triangulation [S1, unofficial].

### Common Procedures
1.  **ERASE(τ)**: Removes triangle τ from the mechanical triangulation [S1, unofficial].
2.  **FINDBORDERS()**: Searches the triangulation for border edges among the edges of triangles that have been removed. Neighboring border edges are grouped into linked lists. The algorithm creates exactly two holes, so FINDBORDERS returns two border lists (B1, B2) [S1, unofficial].
3.  **COLLAPSE(E, p)**: Collapses a set of edges E and places the resulting single point at position p [S1, unofficial].

### Parameters
*   `minsplit`: Minimum number of quasi-critical points required to trigger splitting. Default: 4 [S1, unofficial].
*   `αr`: Max angle between normals of geometric points for refinement. User-defined [S1, unofficial].
*   `E`: Young’s modulus for FEM. Range: [100, 3000] [S1, unofficial].
*   `ν`: Poisson’s ratio for FEM. Value: 0.3 [S1, unofficial].
*   `emin`: Maximal edge compression. Value: 1 [S1, unofficial].
*   `emax`: Maximal edge stretching. Value: 2 [S1, unofficial].
*   `ê`: Desired mechanical edge length. User-defined [S1, unofficial].
*   `εe`: Limit for test on edge length variation. Value: 0.1 [S1, unofficial].

### Blending Algorithm
Blending detects interpenetration between two disconnected meshes sampling the same surface [S1, unofficial].

1.  **Detect**: Identify colliding triangles $T$ using `DETECTCOLLIDINGTRIANGLES()` [S1, unofficial]. Collision detection is performed on geometric triangles to maximize precision [S1, unofficial].
2.  **Erase**: For each triangle $\tau \in T$:
    *   `ERASE(NEIGHBORS(τ))`
    *   `ERASE(τ)`
    This removes the colliding triangles and their neighbors from the mechanical mesh [S1, unofficial].
3.  **Find Borders**: `(B1, B2) = FINDBORDERS()` [S1, unofficial]. This returns two border lists corresponding to the holes created in the two merging surfaces [S1, unofficial].
4.  **Adjust**: `(B1, B2) = ADJUST(B1, B2)` [S1, unofficial]. If the border lists have different edge counts, collapse edges from the larger list until they are equal [S1, unofficial].
5.  **Merge**: Weld the borders together [S1, unofficial].
    *   Calculate barycenters $b_1 = \text{barycenter}(B_1)$ and $b_2 = \text{barycenter}(B_2)$ [S1, unofficial].
    *   Define normal $u = b_1 - b_2$ [S1, unofficial].
    *   Project lists onto a plane with normal $u$ [S1, unofficial].
    *   Select starting points as the closest points in this projection [S1, unofficial].
    *   Walk both lists in rotating order and weld corresponding points [S1, unofficial].
    *   The resulting point is placed at the barycenter of the two original points and projected onto the implicit surface [S1, unofficial].

### Splitting Algorithm
Splitting manages the separation of a single surface into two [S1, unofficial].

1.  **Check Threshold**: Let $n$ be the number of quasi-critical points. If $n < \text{minsplit}$, abort [S1, unofficial]. A **quasi-critical point** is a geometric point that could not be projected onto the implicit surface [S1, unofficial].
2.  **Calculate Splitting Plane**:
    *   Let $p_1 \dots p_n$ be the quasi-critical points [S1, unofficial].
    *   Let $\tau_1 \dots \tau_m$ be the mechanical triangles containing these points (quasi-critical triangles) [S1, unofficial].
    *   Let $n_1 \dots n_m$ be the normals of these triangles [S1, unofficial].
    *   Center $p = \text{barycenter}(p_1 \dots p_n)$ [S1, unofficial].
    *   Initialize normal $n = (0,0,0)$ [S1, unofficial].
    *   For each pair $(i, j)$ where $1 \le i < j \le m$:
        *   $n_{ij} = \text{normalize}(n_i \times n_j)$ [S1, unofficial].
        *   $n = n + \text{sign}(n \cdot n_{ij}) \cdot n_{ij}$ [S1, unofficial].
    *   $n = \text{normalize}(n)$ [S1, unofficial].
3.  **Define Plane**: Define plane $P$ with normal $n$ passing through $p$ [S1, unofficial].
4.  **Cut**: Find ring $R$ of mechanical triangles crossing plane $P$ that contain at least one quasi-critical triangle using `RING(P, t_1 \dots t_m)` [S1, unofficial]. Erase $R$ from the mechanical mesh [S1, unofficial].
5.  **Close Holes**:
    *   `(B1, B2) = FINDBORDERS()` [S1, unofficial].
    *   $b_1 = \text{PROJECTPOSITION}(\text{barycenter}(B_1))$ [S1, unofficial].
    *   $b_2 = \text{PROJECTPOSITION}(\text{barycenter}(B_2))$ [S1, unofficial].
    *   `COLLAPSE(B1, b1)` [S1, unofficial].
    *   `COLLAPSE(B2, b2)` [S1, unofficial].

### Edge Cases and Pitfalls
*   **Blending Limitation**: Cannot handle three objects blending at the exact same location trivially, as it would require welding three border lists together [S1, unofficial]. A potential solution is welding two and closing the hole of the third, then re-performing blending [S1, unofficial].
*   **Blending Accuracy**: Depends on the resolution of the geometric mesh, not directly on the field function itself [S1, unofficial].
*   **Splitting Requirement**: Requires geometric refinement [S1, unofficial]. Mechanical points are constrained to the surface, so only triangles linking the two surfaces cross the splitting plane [S1, unofficial]. Refinement must be high enough (high $\alpha_r$) to detect these triangles [S1, unofficial].
*   **Splitting Detection Dependency**: Depends on the projection method [S1, unofficial]. Newton-Raphson showed good results but is not guaranteed for every class of field function, especially $C^0$ continuous ones [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vector math helpers
def dot(a, b): return sum(x*y for x,y in zip(a,b))
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def normalize(v):
    l = (sum(x*x for x in v))**0.5
    return [x/l for x in v] if l > 0 else [0.0, 0.0, 0.0]
def barycenter(points):
    return [sum(p[i] for p in points)/len(points) for i in range(3)]
def sign(x): return 1 if x >= 0 else -1

# Mesh data structures
class Triangle:
    def __init__(self, vertices, neighbors):
        self.vertices = vertices
        self.neighbors = neighbors
        self.normal = [0.0, 0.0, 0.0]
class BorderList:
    def __init__(self, edges): self.edges = edges
class Plane:
    def __init__(self, normal, point): self.normal = normal; self.point = point

# Core operations
def detect_colliding_triangles():
    # Returns list of triangles T from geometric mesh that interpenetrate
    return []

def neighbors(tau):
    return tau.neighbors

def erase(triangles):
    # Removes triangles from mechanical mesh
    pass

def find_borders():
    # Searches edges of removed triangles for border edges (belonging to one triangle)
    # Groups neighboring border edges into linked lists
    # Returns exactly two lists (B1, B2) for the two holes
    return BorderList([]), BorderList([])

def adjust_borders(B1, B2):
    while len(B1.edges) != len(B2.edges):
        if len(B1.edges) > len(B2.edges):
            collapse_edge(B1)
        else:
            collapse_edge(B2)
    return B1, B2

def collapse_edge(border):
    # Collapses one edge from the border list
    pass

def merge_borders(B1, B2):
    b1 = barycenter([e.vertex for e in B1.edges])
    b2 = barycenter([e.vertex for e in B2.edges])
    u = [b1[i]-b2[i] for i in range(3)]
    # Project lists onto plane with normal u
    # Select starting points as closest points in projection
    start1, start2 = find_closest_points_in_projection(B1, B2, u)
    # Walk both lists in rotating order and weld corresponding points
    # Resulting point placed at barycenter of two original points, projected to surface
    pass

def find_closest_points_in_projection(B1, B2, u):
    # Projects border vertices to plane normal u, finds closest pair
    return None, None

def count_quasi_critical_points():
    return 0

def get_quasi_critical_points():
    return []

def get_quasi_critical_triangles():
    return []

def find_ring_crossing_plane(plane, triangles):
    # Returns ring R of mechanical triangles crossing plane P containing at least one quasi-critical triangle
    return []

def project_to_surface(point):
    # Projects point to implicit surface (e.g., Newton-Raphson)
    return point

def collapse(edges, point):
    # Collapses set of edges to point
    pass

def blending_algorithm():
    T = detect_colliding_triangles()
    for tau in T:
        erase(neighbors(tau))
        erase(tau)
    B1, B2 = find_borders()
    B1, B2 = adjust_borders(B1, B2)
    merge_borders(B1, B2)

def splitting_algorithm():
    n = count_quasi_critical_points()
    if n < minsplit:
        return
    p_list = get_quasi_critical_points()
    tau_list = get_quasi_critical_triangles()
    m = len(tau_list)
    p = barycenter(p_list)
    n_vec = [0.0, 0.0, 0.0]
    for i in range(m):
        for j in range(i + 1, m):
            ni = tau_list[i].normal
            nj = tau_list[j].normal
            nij = normalize(cross(ni, nj))
            dot_val = dot(n_vec, nij)
            sign_val = sign(dot_val)
            n_vec = [n_vec[k] + sign_val * nij[k] for k in range(3)]
    n_vec = normalize(n_vec)
    plane_P = Plane(normal=n_vec, point=p)
    R = find_ring_crossing_plane(plane_P, tau_list)
    erase(R)
    B1, B2 = find_borders()
    b1 = project_to_surface(barycenter([e.vertex for e in B1.edges]))
    b2 = project_to_surface(barycenter([e.vertex for e in B2.edges]))
    collapse(B1.edges, b1)
    collapse(B2.edges, b2)
```

## Subtopics

### [Twinned meshes for dynamic triangulation of implicit surfaces](23526-twinned-meshes-for-dynamic-triangulation-of-implicit-surface.md)
Decouples mechanical simulation and geometric rendering into two separate dynamic triangulations to achieve stable physics and high-detail rendering simultaneously.

## Operating characteristics
*   **Complexity**: Collision detection is implemented using a naive $O(n^2)$ algorithm in the source, though faster algorithms are noted as available for real-time approaches [S1, unofficial].
*   **Performance**: Tested on a Pentium M 2GHz with 2GB RAM and nVidia Quadro FX Go1400 [S1, unofficial].
*   **Strengths**:
    *   Accuracy of blending depends on geometric mesh resolution, not the field function itself, allowing high precision [S1, unofficial].
    *   Coarse mechanical mesh resolution does not impact topology management, only geometric resolution matters [S1, unofficial].
    *   Allows larger time steps and finer visual detail without increasing computational strain on the particle system [S1, unofficial].
*   **Limitations**:
    *   **Blending**: Cannot trivially handle three objects blending at the exact same location, as it requires welding three border lists [S1, unofficial].
    *   **Splitting**: Requires high geometric refinement (high $\alpha_r$) to detect triangles crossing the splitting plane, as mechanical points are constrained to the surface [S1, unofficial].
    *   **Splitting Detection**: Depends on the projection method (e.g., Newton-Raphson), which is not guaranteed for all field functions, especially $C^0$ continuous ones [S1, unofficial].
    *   **Multiple Splitting**: Extending splitting to multiple locations is harder than blending, requiring clustering of quasi-critical points (e.g., k-means) [S1, unofficial].

## Background
This method was introduced in the paper "Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes" [S1, unofficial]. It addresses the limitations of mass-spring systems, which often fail to recover from inverted elements and are constrained by stability issues that limit triangulation detail [S1, unofficial]. By using a robust Finite Element Method (FEM) for mechanics and adaptive refinement for geometry, it allows for stable simulation of complex topological changes [S1, unofficial].

## Sources
[S1] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)
