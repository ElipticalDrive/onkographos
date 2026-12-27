# QEF-based vertex placement


## Overview
QEF-based vertex placement determines the position of a single dual vertex inside a grid cell intersecting an isosurface by minimizing a quadratic error function derived from Hermite data (intersection points and surface normals) [G]. It solves the problem of preserving sharp geometric features (creases, apexes, mechanical corners) that standard marching cubes methods tend to round by snapping the vertex to the intersection of the local tangent planes defined by the normals [G]. It sets itself apart from siblings like [Simplified Dual Contouring](1580-simplified-dual-contouring.md) by optimizing vertex position via linear algebra rather than using fixed heuristics like cell centering, and from [Neural Dual Contouring](2183-neural-dual-contouring.md) by relying on explicit gradient-based normals rather than learned predictions [G].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid, where each cell contains scalar values or occupancy states at its vertices or centers [G]. They generate a mesh by placing a single vertex inside each grid cell intersecting the isosurface, rather than on cell edges [G]. The vertex position is determined either by optimizing a quadratic error function using Hermite data (intersection points and normals) or by averaging edge intersection points [G].

For QEF-based methods specifically, the core mechanism is the minimization of the function:
$$ E(v) = \sum_{i} (n_i \cdot (v - p_i))^2 $$
where $v$ is the vertex position, and for each active edge $i$ in the cell, $p_i$ is the intersection point and $n_i$ is the unit normal vector at that point [Dual Contouring](778-dual-contouring.md). This expands to the linear system:
$$ M v = b $$
where $M = \sum_i n_i n_i^T$ is a $3 \times 3$ symmetric matrix and $b = \sum_i (n_i \cdot p_i) n_i$ is a 3D vector [Dual Contouring QEF Solver](1424-dual-contouring-qef-solver.md). The solution $v$ is typically clamped to the cell boundaries to ensure it remains within the voxel [Classical Dual Contouring with Estimated Normals](5802-classical-dual-contouring-with-estimated-normals.md).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_qef_vertex(cell_min, cell_max, intersections):
    """
    Solves the QEF for a single voxel cell.
    
    Args:
        cell_min: List[float] of length 3, lower bound of the voxel.
        cell_max: List[float] of length 3, upper bound of the voxel.
        intersections: List of tuples (p, n), where p is intersection point (List[float] len 3)
                       and n is unit normal (List[float] len 3).
    
    Returns:
        List[float] of length 3, the clamped vertex position.
    """
    # Initialize M (3x3 symmetric) and rhs (3x1)
    M = [[0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0]]
    rhs = [0.0, 0.0, 0.0]
    
    # Accumulate QEF components: M += n*n^T, rhs += (n.p)*n
    for p, n in intersections:
        dot_np = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        for i in range(3):
            for j in range(3):
                M[i][j] += n[i] * n[j]
            rhs[i] += dot_np * n[i]
            
    # Solve M v = rhs using Gaussian elimination with partial pivoting [G]
    # Augmented matrix [M | rhs]
    aug = [M[i][:] + [rhs[i]] for i in range(3)]
    
    for i in range(3):
        # Partial pivoting
        pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
        
        pivot = aug[i][i]
        
        # Check for singularity/ill-conditioning
        if abs(pivot) < 1e-12:
            # Fallback to cell center if singular [G]
            return [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
            
        # Normalize pivot row
        for j in range(i, 4):
            aug[i][j] /= pivot
            
        # Eliminate other rows
        for k in range(3):
            if k != i:
                factor = aug[k][i]
                for j in range(i, 4):
                    aug[k][j] -= factor * aug[i][j]
                    
    # Extract solution
    v = [aug[i][3] for i in range(3)]
    
    # Clamp to cell bounds [G]
    clamped_v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]
    
    return clamped_v
```

## Subtopics

### [Dual Contouring](778-dual-contouring.md)
A feature-preserving isosurface extraction method that generates a manifold mesh from a discretized scalar field by placing a single vertex inside each intersected cell. It sets itself apart by defining the topology for connecting these interior vertices into crack-free quadrilateral faces. Choose it for sharp feature preservation in uniform grids.

### [Dual Contouring QEF Solver](1424-dual-contouring-qef-solver.md)
Focuses on the numerical solution of the QEF, specifically using Regularized SVD Truncation to handle singular matrices when normals are collinear or coplanar. It sets itself apart by providing robust fallbacks (e.g., cell center) and mass-centroid regularization to prevent vertex drift. Choose it when normals are degenerate or for robust numerical solving.

### [Simplified Dual Contouring](1580-simplified-dual-contouring.md)
Bypasses the linear system solve by using a fixed geometric heuristic (averaging intersection points or returning the cell center) to determine vertex positions. It sets itself apart by trading geometric accuracy for computational simplicity. Choose it for performance-critical applications.

### [Manifold Dual Contouring](2138-manifold-dual-contouring.md)
Extends QEF placement to octree grids by integrating a topology-preserving vertex-clustering algorithm that enforces Euler characteristic constraints to guarantee a 2-manifold mesh. It sets itself apart by allowing multiple contour components within a single octree cell. Choose it for adaptive grids requiring strict manifoldness.

### [Neural Dual Contouring](2183-neural-dual-contouring.md)
Replaces the hand-crafted QEF minimization with a neural network that predicts vertex positions directly from the input field. It sets itself apart by eliminating the need for explicit surface gradients or solving linear systems. Choose it for data-driven reconstruction or when gradients are unavailable.

### [Classical Dual Contouring with Estimated Normals](5802-classical-dual-contouring-with-estimated-normals.md)
Derives Hermite data (normals) directly from the SDF gradient using numerical differentiation rather than relying on pre-computed or analytic normals. It sets itself apart by being suitable for general implicit fields where explicit normals are unavailable. Choose it when exact normals are not provided.

### [DCx (Dual Contouring over Expanded Cubes)](9342-dcx-dual-contouring-over-expanded-cubes.md)
Adapts QEF principles for Unsigned Distance Functions (UDFs) by replacing sign-based detection with gradient-based projection and using a V2M lookup table on 2x2x2 "expanded cubes". It sets itself apart by handling sparse active cube distributions and reconstructing non-manifold surfaces. Choose it for UDF inputs.

### [Fast Dual Contouring](15258-fast-dual-contouring.md)
Optimizes the QEF assembly and solving process for fixed-size cell grids, using voxel-wise SDF gradients and coarse search for intersections to produce meshes with improved edge sharpness. It sets itself apart by prioritizing edge sharpness over GPU implementation availability. Choose it for high-performance extraction from SuperSDF outputs.

### [Dual Contouring with Schmitz Particle Method](21494-dual-contouring-with-schmitz-particle-method.md)
Avoids global QEF minimization by using local force accumulation (Schmitz particles) to refine vertex positions based on distances from cell corners to intersection planes. It sets itself apart by iteratively updating positions without solving a linear system. Choose it for force-based smoothing without exact Hermite data.

### Dual Contouring with Sparse Continuation Cells
A contouring method that reconstructs the swept volume surface from the sparse continuation output (CS, CV, CI) using dual contouring, avoiding dense grid stamping [S1, unofficial]. It sets itself apart by operating directly on sparse continuation cells without requiring a dense grid. Choose it for swept volume reconstruction from sparse data. Steps include extracting unique edges from the continuation cell indices CI using `igl::unique_simplices` to match libigl's sparse dual_contouring input format, computing normals at grid vertices using normalized central finite-difference gradient of the cell values CS lightly smoothed over grid neighbours, and performing root finding for crossings using linear interpolation of CS values identical to Marching Cubes, with root finding turned off for the final position calculation [S1, unofficial]. Normal accuracy using finite-difference gradient is measured at ~10 degrees error, which is better than the P-C-from-argmin method's ~16 degrees error [S1, unofficial]. Dual Contouring produces cleaner results than Marching Cubes: flat faces remain flat, no terracing on curves, and crisp edges, while remaining watertight [S1, unofficial].

## Background
Dual Contouring was introduced by Yu as a feature-preserving isosurface extraction method [G]. It builds upon the concept of placing dual vertices inside cells, a principle shared with Surface Nets, but distinguishes itself by using Hermite data to optimize vertex position via QEF minimization [G]. The method has been extended to handle adaptive grids, neural networks, and unsigned distance fields, as detailed in its variants.

## Sources
[S1] Python bindings (nanobind) with zero-overhead numba.cfunc transform, https://github.com/alecjacobson/swept-volumes/pull/1, fetched 2026-10-26 (unofficial)
