# QEF-based vertex placement

Also called: Quadratic Error Function vertex placement, QEF minimization

## Overview
QEF-based vertex placement determines the position of a single dual vertex inside each grid cell intersecting an isosurface by minimizing a quadratic error function derived from Hermite data (intersection points and surface normals) [G]. It sets itself apart from sibling methods like [Surface Nets](921-surface-nets.md) by optimizing for feature preservation rather than simple averaging, and from [Dual Contouring](778-dual-contouring.md) variants that use brute-force or topological heuristics by providing a unified mathematical framework for vertex optimization [G].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid, where each cell contains scalar values or occupancy states at its vertices or centers [G]. They generate a mesh by placing a single vertex inside each grid cell intersecting the isosurface, rather than on cell edges [G]. The vertex position is determined either by optimizing a quadratic error function using Hermite data (intersection points and normals) or by averaging edge intersection points [G].

The core mechanism is the minimization of the Quadratic Error Function (QEF) [G]. For a cell $c$, let $E_c$ be the set of active edges where the scalar field changes sign [G]. For each edge $e \in E_c$, let $p_e$ be the intersection point and $n_e$ be the unit normal vector at that point [G]. The QEF is defined as:

$$ E(v) = \sum_{e \in E_c} (n_e \cdot (v - p_e))^2 $$

This can be rewritten in matrix form as $\|Av - b\|^2$, where $A$ is a matrix with rows $n_e^T$ and $b$ is a vector with entries $n_e \cdot p_e$ [G]. The optimal vertex position $v_c$ is the solution to the linear system:

$$ A^T A v_c = A^T b $$

Let $M = A^T A$ and $rhs = A^T b$. The matrix $M$ is a $3 \times 3$ symmetric positive semi-definite matrix [G]. The solution is found by solving $M v_c = rhs$ [G]. If $M$ is singular or ill-conditioned (e.g., normals are collinear), regularization is applied [G]. Common regularization includes adding a small multiple of the identity matrix to $M$ or using Singular Value Decomposition (SVD) with truncation of small singular values [G]. The resulting vertex is typically clamped to the cell boundaries to ensure it remains within the voxel [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def place_qef_vertex(cell_min, cell_max, intersections):
    """
    cell_min: [x, y, z] lower bound of the voxel
    cell_max: [x, y, z] upper bound of the voxel
    intersections: list of (p, n) tuples where p is intersection point, n is normal
    Returns: vertex position clamped to cell bounds
    """
    A = [[0.0]*3 for _ in range(3)]
    b = [0.0, 0.0, 0.0]
    for p, n in intersections:
        A[0][0] += n[0]*n[0]; A[0][1] += n[0]*n[1]; A[0][2] += n[0]*n[2]
        A[1][1] += n[1]*n[1]; A[1][2] += n[1]*n[2]
        A[2][2] += n[2]*n[2]
        dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        b[0] += dot_np * n[0]; b[1] += dot_np * n[1]; b[2] += dot_np * n[2]
    
    # Compute M = A^T A and rhs = A^T b
    M = [[0.0]*3 for _ in range(3)]
    rhs = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            M[i][j] = A[i][0]*A[j][0] + A[i][1]*A[j][1] + A[i][2]*A[j][2]
        rhs[i] = A[i][0]*b[0] + A[i][1]*b[1] + A[i][2]*b[2]
        
    # Solve M v = rhs using Gaussian elimination with partial pivoting [G]
    aug = [M[i][:] + [rhs[i]] for i in range(3)]
    for i in range(3):
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        pivot = aug[i][i]
        if abs(pivot) < 1e-12:
            return [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
        for j in range(i, 4):
            aug[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
    v = [aug[i][3] for i in range(3)]
    
    # Clamp to cell bounds [G]
    return [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
```

## Subtopics

### [Dual Contouring](778-dual-contouring.md)
A feature-preserving isosurface extraction method that constructs a dual graph where grid cells become mesh vertices and edge intersections become faces. Choose it when exact reconstruction of creases and apexes is required.

### [Dual Contouring QEF Solver](1424-dual-contouring-qef-solver.md)
Implements QEF solving via regularized SVD with deterministic Cartesian quadrant slotting for topology generation. Choose it for robust, watertight manifold output with guaranteed non-self-intersecting quads.

### [Classical Dual Contouring with Estimated Normals](5802-classical-dual-contouring-with-estimated-normals.md)
Relies on analytically estimated surface normals derived from local SDF gradients rather than ray-intersected normals or learned features. Choose it when only SDF input is available and sharp features are less critical.

## Background
Originated in the context of dual contouring for isosurface extraction, QEF-based placement was introduced to solve the problem of sharp feature preservation in marching cubes [G]. It allows for the exact reconstruction of creases and apexes by placing vertices directly on sharp features via QEF minimization [G].

## Sources
Not given in the sources.
