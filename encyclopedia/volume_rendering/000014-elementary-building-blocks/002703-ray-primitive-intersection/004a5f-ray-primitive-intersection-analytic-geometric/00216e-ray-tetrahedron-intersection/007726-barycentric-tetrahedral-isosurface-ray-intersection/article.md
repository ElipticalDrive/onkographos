# Barycentric Tetrahedral Isosurface Ray Intersection

Also called: Unstructured mesh ray intersection

## Overview
This method intersects a ray with an isosurface implicitly defined within a tetrahedral cell of an unstructured mesh using barycentric interpolation [S1]. It reduces the density constraint to a linear equation in the ray parameter $t$, distinguishing it from methods requiring quadratic solutions or explicit surface reconstruction [S1].

## How it works
**Inputs and Outputs**
*   **Input**: Ray origin $\mathbf{a}$, ray direction $\vec{b}$ (assumed normalized) [G], tetrahedron vertices $\mathbf{p}_i = (x_i, y_i, z_i)$ for $i=0..3$ [S1], vertex densities $\rho_i$ [S1], isovalue $\rho_{\text{iso}}$ [S1], and precomputed plane parameters $\vec{\mathbf{n}}_i, \mathbf{q}_i$ [S1].
*   **Output**: Intersection parameter $t$, intersection point $\mathbf{p}(t)$, and normal vector $\vec{\mathbf{N}}$ [S1]. If no valid intersection exists, the method returns failure [G].

**Data Structures**
The tetrahedron is defined by four vertices $\mathbf{p}_i$ [S1]. Each vertex $\mathbf{p}_i$ has an associated scalar density $\rho_i$ [S1]. Precomputed plane equations $f_i(\mathbf{p})$ are required for efficient barycentric coordinate calculation [S1].

**Plane Equation Definition**
For each face $i$ opposite vertex $\mathbf{p}_i$, a plane equation $f_i(\mathbf{p})$ is defined such that $f_i(\mathbf{p}_i) = 1$ and $f_i(\mathbf{p}_j) = 0$ for $j \neq i$ [S1]. The equation takes the form $f_i(\mathbf{p}) = \vec{\mathbf{n}}_i \cdot (\mathbf{p} - \mathbf{q}_i)$, where $\vec{\mathbf{n}}_i$ is the normal vector and $\mathbf{q}_i$ is a point on the plane [S1]. The barycentric coordinate $\alpha_i$ for any point $\mathbf{p}$ is simply $f_i(\mathbf{p})$ [S1].

**Steps**
1.  **Precompute Plane Parameters**: For each vertex $i$, determine $\vec{\mathbf{n}}_i$ and $\mathbf{q}_i$ such that $f_i(\mathbf{p}) = \vec{\mathbf{n}}_i \cdot (\mathbf{p} - \mathbf{q}_i)$ satisfies the barycentric conditions [S1]. Note that $\vec{\mathbf{n}}_i$ is constant for the tetrahedron [S1].
2.  **Formulate Linear Equation**: Substitute the ray equation $\mathbf{p}(t) = \mathbf{a} + t\vec{b}$ into the density interpolation formula:
    $$ \rho(t) = \sum_{i=0}^3 f_i(\mathbf{a} + t\vec{b})\rho_i = \rho_{\text{iso}} $$
    Since $f_i(\mathbf{a} + t\vec{b}) = \vec{\mathbf{n}}_i \cdot (\mathbf{a} - \mathbf{q}_i) + t (\vec{\mathbf{n}}_i \cdot \vec{b})$, the equation becomes linear in $t$:
    $$ t \left( \sum_{i=0}^3 \rho_i (\vec{\mathbf{n}}_i \cdot \vec{b}) \right) + \sum_{i=0}^3 \rho_i (\vec{\mathbf{n}}_i \cdot (\mathbf{a} - \mathbf{q}_i)) = \rho_{\text{iso}} $$
    Let $A = \sum_{i=0}^3 \rho_i (\vec{\mathbf{n}}_i \cdot \vec{b})$ and $B = \sum_{i=0}^3 \rho_i (\vec{\mathbf{n}}_i \cdot (\mathbf{a} - \mathbf{q}_i)) - \rho_{\text{iso}}$ [S1]. The equation is $A t + B = 0$ [S1].
3.  **Solve for $t$**:
    *   If $|A| < \epsilon$ (where $\epsilon$ is a small epsilon, e.g., $10^{-30}$ for stability with large coefficients), the source code treats this as a special case for linear or quadratic solutions, typically returning no intersection [S1].
    *   Otherwise, $t = -B / A$ [S1].
4.  **Validate Intersection**: Calculate the intersection point $\mathbf{p}(t) = \mathbf{a} + t\vec{b}$ [G]. Compute barycentric coordinates $\alpha_i = f_i(\mathbf{p}(t))$ for all $i=0..3$ [S1]. If $\alpha_i > 0$ for all $i$, the intersection is inside the tetrahedron and is accepted [S1]. Otherwise, reject [S1].
5.  **Compute Normal**: If accepted, compute the normal vector $\vec{\mathbf{N}}$ as:
    $$ \vec{\mathbf{N}} = \sum_{i=0}^3 \rho_i \vec{\mathbf{n}}_i $$
    This normal is constant within the tetrahedron for linear barycentric interpolation [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def barycentric_tetra_isosurface_intersect(ray_origin, ray_dir, tetra_vertices, vertex_densities, rho_iso, plane_normals, plane_points):
    # plane_normals and plane_points are precomputed per the source [S1]
    A = 0.0
    B = 0.0
    for i in range(4):
        n_dot_b = dot(plane_normals[i], ray_dir)
        n_dot_a_minus_q = dot(plane_normals[i], ray_origin - plane_points[i])
        A += vertex_densities[i] * n_dot_b
        B += vertex_densities[i] * n_dot_a_minus_q
    B -= rho_iso
    if abs(A) < 1e-30:
        return None
    t = -B / A
    p = ray_origin + t * ray_dir
    for i in range(4):
        alpha_i = dot(plane_normals[i], p - plane_points[i])
        if alpha_i <= 0:
            return None
    normal = vec3(0, 0, 0)
    for i in range(4):
        normal += vertex_densities[i] * plane_normals[i]
    return {'t': t, 'point': p, 'normal': normalize(normal)}
```

**Parameters**
*   $\epsilon$: Epsilon for stability check. Source suggests $10^{-30}$ for maximum stability with large coefficients [S1].

**Edge Cases and Pitfalls**
*   **Degenerate $A$**: If $A \approx 0$, the ray direction is orthogonal to the effective gradient of the density field within the cell, or the density variation is negligible. The source code modifies special cases for linear or quadratic solutions, assuming $A$ is nonzero in the standard derivation [S1].
*   **Precision**: Use high-precision arithmetic for plane equation evaluations if coefficients are large to avoid numerical instability [S1].

## Subtopics

### [Fast Convex Polygon Wrapper (FCPW) Accelerator](1664-fast-convex-polygon-wrapper-fcpw-accelerator.md)
Uses convex hulls to accelerate ray traversal, differing in its use of explicit polygonal approximations rather than implicit barycentric interpolation.

### [Plücker-based Tetrahedral Cell Intersection](1767-pl-cker-based-tetrahedral-cell-intersection.md)
Uses Plücker coordinates for intersection tests, offering a different algebraic approach to ray-tetrahedron intersection.

### [Point-in-Tetrahedron Test via Barycentric Coordinates](2591-point-in-tetrahedron-test-via-barycentric-coordinates.md)
Provides the fundamental geometric test used in step 4 of this method.

### [Tetrahedron Face Extraction](3742-tetrahedron-face-extraction.md)
Details the geometry of tetrahedron faces, relevant for precomputing plane equations.

### [Skeleton Parameter Minimization for Ray Intersection](3975-skeleton-parameter-minimization-for-ray-intersection.md)
Optimizes ray intersection by reducing the search space, a complementary optimization technique.

### [Deformed element ray intersection](5148-deformed-element-ray-intersection.md)
Handles non-linear or deformed elements, whereas this method assumes linear barycentric interpolation.

### [Mesh Shader Tetrahedron Intersection Optimization](5174-mesh-shader-tetrahedron-intersection-optimization.md)
Focuses on GPU-specific optimizations for this type of intersection.

### [Raytracing Cell-Organized Irregular Volumes](5257-raytracing-cell-organized-irregular-volumes.md)
Discusses acceleration structures for unstructured meshes, which this method operates on.

### [Point Calculus Faceted Solid Raycasting](18547-point-calculus-faceted-solid-raycasting.md)
An alternative approach to raycasting on unstructured grids using point calculus.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per tetrahedron, involving a constant number of dot products and arithmetic operations [G].
*   **Memory Complexity**: $O(1)$ auxiliary memory per tetrahedron, assuming plane parameters are precomputed and stored with the mesh [G].
*   **Strengths**: Simple linear solution; robust with proper epsilon handling; naturally provides normals [S1].
*   **Limitations**: Assumes linear density variation within the tetrahedron; requires precomputed plane equations; sensitive to numerical precision if coefficients are large [S1].
*   **When to Use**: Ideal for unstructured tetrahedral meshes with linearly interpolated scalar fields where isosurface extraction is required [G].
*   **When Not to Use**: Not suitable for higher-order interpolation schemes without modification; less efficient than hierarchical acceleration structures for large volumes [G].

## Background
This method is based on the work of Schwarze, as cited in the source [S1]. The approach was implemented with modifications for stability, specifically handling cases where the linear coefficient $A$ might be zero and using a very small epsilon ($10^{-30}$) for numerical stability [S1]. It is part of the broader field of interactive ray tracing for volume visualization on unstructured meshes [S1].

## Sources
[S1] Interactive Ray Tracing for Volume Visualization, https://www.ppsloan.org/publications/tvcg99.pdf, fetched 2026-10-29
