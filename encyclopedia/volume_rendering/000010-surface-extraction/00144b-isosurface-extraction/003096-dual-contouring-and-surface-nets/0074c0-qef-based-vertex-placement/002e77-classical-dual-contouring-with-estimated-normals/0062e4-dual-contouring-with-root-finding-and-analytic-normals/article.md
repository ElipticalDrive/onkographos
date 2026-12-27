# Dual Contouring with Root Finding and Analytic Normals


## Overview
A dual contouring variant that improves feature crispness by using root finding to locate exact surface crossings on edges and computing normals analytically at those points, rather than interpolating or using grid-based approximations [S1, unofficial]. It builds on [Classical Dual Contouring with Estimated Normals](5802-classical-dual-contouring-with-estimated-normals.md) by replacing grid-based or interpolated normals with analytic normals derived from the closest brush point [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: A continuous swept-SDF evaluator $f(t)$, a grid of vertices, and a set of brush points $C$ (one per cell or region, representing the implicit surface approximation) [S1, unofficial].
- Output: A polygonal mesh representing the isosurface at level $\text{iso} = 10^{-3}$ [S1, unofficial].

**Data structures:**
- `CV_argmins`: A map or array storing the argmin time $t$ for each grid vertex, representing the nearest point on the continuous surface (CS) [S1, unofficial].
- `brush_points`: A dictionary mapping cell identifiers to their associated brush point $C$ [S1, unofficial].

**Steps:**
1. **Identify Edge Crossings:** For each edge in the dual contouring grid where the sign of the original SDF changes, identify it as a crossing edge [S1, unofficial].
2. **Root Finding:** Perform root finding using bisection on the sign-changing edge using the continuous swept-SDF to locate the exact intersection point $P$ [S1, unofficial].
   - The bisection operates on the continuous swept-SDF evaluator over the edge parameter interval $[0, 1]$ [S1, unofficial].
   - To ensure efficiency, reuse the continuation's own per-point optimizer (e.g., `gradient_descent_test` on the same $f(t)/gf(t)$) [S1, unofficial].
   - Warm-start the optimizer from the nearest grid vertex's argmin time $CV\_argmins$ [S1, unofficial].
   - This ensures each edge-point evaluation is a cheap local descent, not a cold global search, so the value matches the continuous surface (CS) [S1, unofficial].
3. **Compute Analytic Normal:** At the intersection point $P$, compute the normal as $P - C$, where $C$ is the closest brush point at the tangent time [S1, unofficial].
   - Because the surface is the iso=$10^{-3}$ level set, the crossing sits $\sim \text{iso}$ off the brush, so $P - C$ is well-defined and represents the outward brush normal [S1, unofficial].
4. **Mesh Generation:** Use the computed vertices and normals to generate quadrilaterals within each cell, following the standard dual contouring topology, but using the precise $P$ and analytic normal for feature preservation [G].

**Parameters:**
- Isovalue: $10^{-3}$ [S1, unofficial].
- Bisection tolerance: Not given in the sources.
- Optimizer steps: Not given in the sources.

**Edge cases and pitfalls:**
- **Precision:** The method relies on the continuity of the swept-SDF. Discontinuities may break the bisection [G].
- **Boundary:** Ensure $CV\_argmins$ is valid for all grid vertices; otherwise, the warm-start may fail [G].
- **Degenerate Input:** If the brush point $C$ coincides with $P$, the normal $P-C$ is zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_descent(f, t0, max_iter=10, step=0.1):
    """Cheap local descent to find argmin of f(t) starting from t0."""
    t = t0
    for _ in range(max_iter):
        f_plus = f(t + step)
        f_minus = f(t - step)
        grad = f_plus - f_minus
        if abs(grad) < 1e-8:
            break
        t -= step * grad / (2 * step)
        t = max(0.0, min(1.0, t))
    return t

def dual_contouring_root_finding(grid_edges, brush_points, cv_argmins, swept_sdf_eval, iso=1e-3):
    """
    Perform dual contouring with root finding and analytic normals.
    Args:
        grid_edges: List of edges, each edge is a tuple (v1, v2, f1, f2, cell_id)
                    where v1, v2 are vertices, f1, f2 are SDF values, and cell_id indexes brush_points.
        brush_points: Dict mapping cell_id to brush point C.
        cv_argmins: Dict mapping vertex_id to argmin time t.
        swept_sdf_eval: Function evaluating the continuous swept-SDF.
        iso: Isovalue for the surface.
    Returns:
        List of vertices with normals: [(P, normal), ...]
    """
    vertices = []

    for edge in grid_edges:
        v1, v2, f1, f2, cell_id = edge

        # Check for sign change on the original SDF
        if f1 * f2 > 0:
            continue

        # Warm-start from nearest grid vertex's argmin time
        t_start = cv_argmins.get(v1, 0.5)

        # Define swept-SDF evaluator for this edge
        def swept_sdf(t):
            t_opt = local_descent(lambda tt: swept_sdf_eval(v1 + tt * (v2 - v1)), t_start)
            return swept_sdf_eval(v1 + t_opt * (v2 - v1))

        # Bisection bracket
        t_low, t_high = 0.0, 1.0
        s_low, s_high = swept_sdf(t_low), swept_sdf(t_high)

        # Ensure bracket contains a root; if not, skip
        if s_low * s_high > 0:
            continue

        for _ in range(20): # Fixed iterations for bisection
            t_mid = (t_low + t_high) / 2.0
            s_mid = swept_sdf(t_mid)
            if s_low * s_mid < 0:
                t_high = t_mid
                s_high = s_mid
            else:
                t_low = t_mid
                s_low = s_mid

        t_intersection = (t_low + t_high) / 2.0

        # Compute intersection point P
        P = (v1[0] + t_intersection * (v2[0] - v1[0]),
             v1[1] + t_intersection * (v2[1] - v1[1]),
             v1[2] + t_intersection * (v2[2] - v1[2]))

        # Find closest brush point C at the tangent time
        C = brush_points[cell_id]

        # Compute analytic normal
        normal_vec = (P[0]-C[0], P[1]-C[1], P[2]-C[2])
        norm_len = (normal_vec[0]**2 + normal_vec[1]**2 + normal_vec[2]**2)**0.5
        if norm_len < 1e-8:
            normal = (0.0, 0.0, 0.0)
        else:
            normal = (normal_vec[0]/norm_len, normal_vec[1]/norm_len, normal_vec[2]/norm_len)

        vertices.append((P, normal))

    return vertices
```

## Subtopics

### Varadhan et al. Extended Dual Contouring
An improved reconstruction algorithm for accurate polygonization of implicit surfaces from volumetric data, capable of reconstructing thin features while avoiding creation of additional handles [S2]. It uses directed distances (distance along a direction) to perform an exact edge intersection test to detect intersections of the edge with a surface [S2]. The algorithm combines this edge intersection test with the original dual contouring algorithm, takes into account the characteristics of the grid and considers complex edges, enumerates all intersections along the edges, separates them into components, and reconstructs the isosurface locally within each cell [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Recovers sharp features that grid-gradient normals round off; the demo DC surface is visibly crisper [S1, unofficial].
- **Limitations:** Requires a continuous swept-SDF evaluator; not applicable to methods like Marching Cubes where linear-interpolation crossings already sit at the tolerance floor [S1, unofficial].
- **When to use:** When crisp features are critical and a continuous SDF is available [G].
- **When not to use:** When performance is critical and features are not sharp, or when the SDF is not continuous [G].

## Background
The method originates from work on swept volumes and dual contouring, specifically exploring the benefits of root finding for feature preservation [S1, unofficial]. It builds on the classical dual contouring approach but enhances it with analytic normals derived from the closest brush point [S1, unofficial]. The extended dual contouring by Varadhan et al. provides a theoretical foundation for handling complex edges and thin features [S2].

## Sources
[S1] Python bindings (nanobind) with zero-overhead numba.cfunc transform, https://github.com/alecjacobson/swept-volumes/pull/1, fetched 2026-10-26 (unofficial)
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
