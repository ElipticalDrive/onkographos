# Medial Axis Detection via Foot Point Method

Also called: Blum's MAT, Foot Point Method for Medial Axis, Grass fire model, Medial Axis Transform

## Overview
This method detects the medial axis (MA) of a general implicit surface by analyzing characteristic lines (normals) and detecting changes in foot points, providing subgrid accuracy without requiring thinning or post-processing [S1]. It differs from discrete distance-transform skeletons by generating continuous skeletons via differential equations or geometric projection, though it suffers from boundary perturbation sensitivity and topological artifacts like excessive sub-branches at concave vertices [S2, unofficial].

## How it works
**Inputs:** An implicit surface function $F(\mathbf{x})$ defined on a 3D grid [S1].
**Outputs:** A set of medial axis points $M$ and a Local Feature Size (LFS) field $\lambda(\mathbf{x})$ [S1].

**Data Structures:**
*   **Grid:** 3D array of voxels $V(i,j,k)$ [S2, unofficial].
*   **Occupancy Function:** $\gamma(V(i,j,k)) = 1$ if the voxel belongs to the object $S$, $0$ otherwise [S2, unofficial].
*   **Medial Axis Set:** $M = \{ \mathbf{m} \}$, where $\mathbf{m}$ are 3D coordinates of detected MA points [S1].
*   **LFS Field:** Scalar field $\lambda(\mathbf{x})$ storing the distance from grid node $\mathbf{x}$ to the closest point in $M$ [S1].

**Algorithm Steps:**

1.  **Grid Iteration:** Iterate over every point $\mathbf{q}$ on the grid [S1].
2.  **Find Primary Foot Point:** Find the foot point $\mathbf{p}$ on the surface, which is the nearest point on the surface to $\mathbf{q}$ [S1]. This is achieved using gradient descent on the implicit surface function [S1]. The line segment $\overline{\mathbf{p}\mathbf{q}}$ is perpendicular to the surface and forms a *characteristic* [S1].
3.  **Find Secondary Point:** Find the point $\mathbf{q}^*$ along the characteristic (away from $\mathbf{p}$) that intersects the current voxel's far face (the boundary of the voxel cube) [S1].
4.  **Find Secondary Foot Point:** Find the foot point $\mathbf{p}^*$ associated with $\mathbf{q}^*$ using the same gradient descent method as in Step 2 [S1].
5.  **Angle Check:** Calculate the angle $\theta$ between the line segments $\overline{\mathbf{p}\mathbf{q}}$ and $\overline{\mathbf{p}^*\mathbf{q}^*}$ [S1]. If $\theta > \alpha$ (where $\cos(\alpha) = 0.9$), the segment $\overline{\mathbf{p}\mathbf{p}^*}$ crosses the medial axis [S1].
6.  **Locate MA Point:** Determine the position of the medial axis point $\mathbf{m}$ along the segment $\overline{\mathbf{p}\mathbf{p}^*}$ [S1]. This is calculated using a first-order (tangent plane) approximation to the surface at point $\mathbf{p}^*$ [S1].
7.  **Construct LFS Field:** After constructing the set $M$, create the LFS field $\lambda(\mathbf{x})$ by finding the distance to the closest medial axis point $\mathbf{m} \in M$ at each grid node [S1]. For efficiency, restrict this field to the subset of grid nodes that bound the isosurface [S1]. The $\lambda$ field serves as a conservative estimate of the distance to the true MA, ensuring $\varepsilon$-sampling for subsequent particle distribution [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gradient(F, p, h=1e-5):
    """Central difference gradient for implicit surface F."""
    grad = [0.0, 0.0, 0.0]
    for i in range(3):
        p_plus = p.copy()
        p_plus[i] += h
        p_minus = p.copy()
        p_minus[i] -= h
        grad[i] = (F(p_plus) - F(p_minus)) / (2.0 * h)
    return grad

def vector_norm(v):
    return math.sqrt(sum(c*c for c in v))

def normalize(v):
    n = vector_norm(v)
    if n < 1e-12: return [0.0, 0.0, 0.0]
    return [c/n for c in v]

def dot_product(u, v):
    return sum(a*b for a, b in zip(u, v))

def intersect_voxel_far_face(q, char_dir, voxel_size=1.0):
    """Ray-box intersection for the far face of the voxel containing q."""
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if char_dir[i] > 1e-12:
            t_min = max(t_min, (0.0 - q[i]) / char_dir[i])
            t_max = min(t_max, (voxel_size - q[i]) / char_dir[i])
        elif char_dir[i] < -1e-12:
            t_min = max(t_min, (voxel_size - q[i]) / char_dir[i])
            t_max = min(t_max, (0.0 - q[i]) / char_dir[i])
    return [q[i] + t_max * char_dir[i] for i in range(3)]

def find_foot_point_gradient_descent(q, F, max_iter=50, tol=1e-6):
    """Finds the nearest point p on the implicit surface F(x)=0 to point q."""
    p = q.copy()
    for _ in range(max_iter):
        grad_F = compute_gradient(F, p)
        norm_grad = vector_norm(grad_F)
        if norm_grad < 1e-8:
            break
        F_p = F(p)
        step = F_p / norm_grad
        p_new = [p[i] - step * normalize(grad_F)[i] for i in range(3)]
        if vector_norm([p_new[i] - p[i] for i in range(3)]) < tol:
            break
        p = p_new
    return p

def locate_ma_on_segment(p, p_star, F, p_star_grad):
    """Intersect segment pp* with tangent plane at p* (first-order approximation)."""
    n = p_star_grad
    d = [p_star[i] - p[i] for i in range(3)]
    denom = dot_product(n, d)
    if abs(denom) < 1e-12:
        return p_star
    t = dot_product(n, [p_star[i] - p[i] for i in range(3)]) / denom
    return [p[i] + t * d[i] for i in range(3)]

def detect_medial_axis(grid_nodes, F, cos_alpha_threshold=0.9):
    """Detects medial axis points using the foot point method."""
    M = set()
    for q in grid_nodes:
        p = find_foot_point_gradient_descent(q, F)
        char_dir = normalize([q[i] - p[i] for i in range(3)])
        q_star = intersect_voxel_far_face(q, char_dir)
        p_star = find_foot_point_gradient_descent(q_star, F)
        p_star_grad = compute_gradient(F, p_star)
        vec_pq = char_dir
        vec_p_star_q_star = normalize([q_star[i] - p_star[i] for i in range(3)])
        cos_theta = dot_product(vec_pq, vec_p_star_q_star)
        if cos_theta < cos_alpha_threshold:
            m = locate_ma_on_segment(p, p_star, F, p_star_grad)
            M.add(tuple(m))
    return M

def compute_lfs_field(M, grid_nodes_bounding_isosurface):
    """Computes the Local Feature Size field lambda(x)."""
    lambda_field = {}
    for x in grid_nodes_bounding_isosurface:
        min_dist = float('inf')
        for m in M:
            dist = vector_norm([x[i] - m[i] for i in range(3)])
            if dist < min_dist:
                min_dist = dist
        lambda_field[tuple(x)] = min_dist
    return lambda_field
```

**Parameters:**
*   $\alpha$: Threshold for MA crossing detection. $\cos(\alpha) = 0.9$ is used in the source [S1].
*   `max_iter`: Maximum iterations for gradient descent (default 50) [G].
*   `tol`: Convergence tolerance for gradient descent (default $10^{-6}$) [G].

**Edge Cases and Pitfalls:**
*   **Singular Points:** The algorithm considers only the MA proper, not the singular points where the MA terminates [S1].
*   **Boundary Sensitivity:** The method is sensitive to boundary perturbations [S2, unofficial].
*   **Topological Artifacts:** The MAT is not inherently topology-preserving and generates excessive sub-branches at every concave vertex, complicating thin-wall extraction [S2, unofficial]. Post-pruning is often required for usability [S2, unofficial].
*   **Conservative Estimate:** The $\lambda$ field must be a conservative estimate (less than or equal to true distance) to ensure $\varepsilon$-sampling [S1].

## Subtopics

### [Sizing Field Construction](10996-sizing-field-construction.md)
Generates a scalar field $h(\mathbf{x})$ controlling particle distribution density. It enforces $\delta$-Lipschitz continuity to prevent abrupt triangle size changes. It builds on the medial axis detection provided by this method by utilizing the resulting local feature size to initialize the field.

## Operating characteristics
*   **Accuracy:** Provides subgrid accuracy without thinning or post-processing [S1].
*   **Complexity:** The accuracy of the LFS field fundamentally relies on the underlying accuracy of the medial axis detection algorithm [S1]. The construction of the LFS field is restricted to grid nodes bounding the isosurface for efficiency [S1].
*   **Strengths:** Robust to free parameters, does not require thinning or post-processing of similar methods [S1].
*   **Limitations:** Suffers from boundary perturbation sensitivity and topological artifacts (sub-branches) [S2, unofficial]. Unlike thinning, it produces continuous skeletons but may not match geometrical features well without pruning [S2, unofficial].
*   **When not to use:** When topology preservation is critical or when thin-wall extraction is required without significant post-pruning [S2, unofficial].

## Background
The Medial Axis Transform (MAT) was pioneered by Blum in 1967 for biomedical applications [S2, unofficial]. It is analogous to the propagation of a grass fire: a fire set around an object's boundary progresses inwards at a constant speed, and the skeleton is the locus where wave fronts meet [S2, unofficial]. Equivalently, it is the locus of centers of maximum inscribed spheres [S2, unofficial]. While much previous effort concentrated on 2-D domains, attempts have been made to translate the concept into the discrete 3-D world using discrete metrics and distance transformations [S2, unofficial]. The algorithm relies on the foot point method, which finds the nearest surface point using gradient descent [S1].

## Sources
[S1] Topology, Accuracy, and Quality of Isosurface Meshes Using Dynamic Particles, https://doi.org/10.1109/tvcg.2007.70604, fetched 2026-10-30
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
