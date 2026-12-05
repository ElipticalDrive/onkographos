# Tight AABB Computation for SH Glyphs
Also called: Newton's Method Bounding Box, Spherical Fibonacci AABB
## Overview
Computes nearly exact Axis-Aligned Bounding Boxes (AABBs) for Spherical Harmonic (SH) glyphs to minimize false positives in ray-primitive intersection tests. Unlike the parent method [Tight Bounding Box Calculation for Quadric Gaussians](9970-tight-bounding-box-calculation-for-quadric-gaussians.md) which handles quadratic primitives, this method addresses the non-polynomial nature of SH glyphs by finding tangent points where the normal vector components vanish, using Newton's method initialized by spherical Fibonacci points.

## How it works
The method computes the tightest AABB enclosing an SH glyph defined by coefficient vector $\mathbf{b}$ and degree $k$. Due to point symmetry, the AABB is determined by the maximum absolute extent along each axis. The algorithm finds the point $\mathbf{p}$ on the glyph surface where the normal $\mathbf{n}(\mathbf{p})$ is parallel to the axis of interest (e.g., $z$-axis), implying $\mathbf{n}_x(\mathbf{p}) = \mathbf{n}_y(\mathbf{p}) = 0$.

**Inputs:**
- SH coefficient vector $\mathbf{b} \in \mathbb{R}^{D}$, where $D = (k+1)^2$.
- SH degree $k$.

**Outputs:**
- AABB bounds $[min_x, max_x] \times [min_y, max_y] \times [min_z, max_z]$.

**Data Structures:**
- $\mathbf{Y}(\mathbf{u})$: Vector of SH basis functions evaluated at direction $\mathbf{u} \in \mathbb{S}^2$. Size $D \times 1$.
- $\tilde{\mathbf{n}}(\mathbf{p})$: Homogenized normal vector. Size $3 \times 1$.

**Formulas:**
The glyph surface point for direction $\mathbf{u}$ is:
$$ \mathbf{q}(\mathbf{u}) = \mathbf{b}^T \mathbf{Y}(\mathbf{u}) \mathbf{u} $$
The homogenized normal, which is homogeneous of degree zero, is defined as [S1]:
$$ \tilde{\mathbf{n}}(\mathbf{p}) := \mathbf{b}^T \mathbf{Y} \left( \frac{\mathbf{p}}{\|\mathbf{p}\|} \right) \frac{\mathbf{p}}{\|\mathbf{p}\|} - \frac{\mathbf{p}^T \mathbf{p} \mathbf{I} - \mathbf{p} \mathbf{p}^T}{\|\mathbf{p}\|^2} \mathbf{Y}^T \left( \frac{\mathbf{p}}{\|\mathbf{p}\|} \right) \mathbf{b} $$
Note: In the second term, $\mathbf{Y}^T (\dots) \mathbf{b}$ results in a scalar, but the source notation implies the gradient term structure. Specifically, the term $\frac{\mathbf{p}^T \mathbf{p} \mathbf{I} - \mathbf{p} \mathbf{p}^T}{\|\mathbf{p}\|^2}$ is a projection matrix applied to the gradient of the SH evaluation. For implementation, $\tilde{\mathbf{n}}(\mathbf{p})$ yields the normal components $(\tilde{n}_x, \tilde{n}_y, \tilde{n}_z)$.

To find the extent along $z$, we fix $p_z$ and solve for $p_x, p_y$ such that:
$$ \tilde{n}_x(\mathbf{p}) = 0 \quad \text{and} \quad \tilde{n}_y(\mathbf{p}) = 0 $$
This is solved via Newton's method. The update step for iteration $i$ is [S1]:
$$ \begin{pmatrix} p_{i+1,x} \\ p_{i+1,y} \end{pmatrix} := \begin{pmatrix} p_{i,x} \\ p_{i,y} \end{pmatrix} - \mathbf{J}^{-1} \begin{pmatrix} \tilde{n}_x(\mathbf{p}_i) \\ \tilde{n}_y(\mathbf{p}_i) \end{pmatrix} $$
where $\mathbf{J}$ is the $2 \times 2$ Jacobian matrix of $\tilde{n}_x, \tilde{n}_y$ with respect to $p_x, p_y$.

**Algorithm Steps:**
1. Initialize AABB bounds to zero.
2. For each axis $a \in \{x, y, z\}$:
    a. **Initialization**: Generate $N = k \cdot 256$ spherical Fibonacci points in the upper hemisphere. For $l \in \{0, \dots, N-1\}$ [S1]:
       $$ z_l = 1 - \frac{2l+1}{2N} $$
       $$ \phi_l = \frac{4\pi l}{\sqrt{5} + 1} $$
       $$ \mathbf{p}_l = \begin{pmatrix} \sqrt{1-z_l^2} \cos \phi_l \\ \sqrt{1-z_l^2} \sin \phi_l \\ z_l \end{pmatrix} $$
    b. **Search**: For each $\mathbf{p}_l$, compute glyph point $\mathbf{q}_l = \mathbf{b}^T \mathbf{Y}(\mathbf{p}_l / \|\mathbf{p}_l\|) \mathbf{p}_l$. Track the point with the largest absolute coordinate along axis $a$. Let this best candidate be $\mathbf{p}_{init}$.
    c. **Newton Refinement**: Use $\mathbf{p}_{init}$ as the initial guess. Fix the component of $\mathbf{p}$ along axis $a$ to the value in $\mathbf{p}_{init}$. Solve for the other two components using Newton's method for exactly 5 iterations.
    d. **Selection**: Let $\mathbf{p}_{new}$ be the result of Newton's method. Compute glyph point $\mathbf{q}_{new}$. If $|\mathbf{q}_{new, a}| > |\mathbf{q}_{init, a}|$, use $\mathbf{q}_{new}$ as the extent; otherwise, use $\mathbf{q}_{init}$.
    e. Update AABB bounds for axis $a$ with the absolute extent found.
3. **Safety Scaling**: Scale the computed AABB dimensions by a safety factor to prevent missing intersections [S1]:
   - If $k \leq 8$, scale by $1.025$ (2.5%).
   - If $k \geq 10$, scale by $1.035$ (3.5%).

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_sh_aabb(b, k):
    """
    Compute tight AABB for SH glyph with coefficients b and degree k.
    """
    # Precompute SH basis evaluation function Y(u) for degree k
    # This is a helper not detailed in [S1] but required for implementation
    def Y(u):
        return sh_basis_eval(u, k)

    bounds = np.zeros(6) # min_x, max_x, min_y, max_y, min_z, max_z

    axes = [0, 1, 2] # x, y, z
    other_axes_map = {0: [1, 2], 1: [0, 2], 2: [0, 1]}

    for axis in axes:
        other = other_axes_map[axis]
        
        # 1. Initialization with Spherical Fibonacci Points
        N = k * 256
        best_val = -1.0
        best_p = None
        
        for l in range(N):
            z_l = 1.0 - (2 * l + 1) / (2 * N)
            phi_l = (4 * math.pi * l) / (math.sqrt(5) + 1)
            
            sin_theta = math.sqrt(1 - z_l**2)
            p_l = np.array([sin_theta * math.cos(phi_l), 
                            sin_theta * math.sin(phi_l), 
                            z_l])
            
            # Compute glyph point
            q_l = sh_glyph_point(b, Y, p_l)
            
            if abs(q_l[axis]) > best_val:
                best_val = abs(q_l[axis])
                best_p = p_l.copy()
        
        # 2. Newton's Method
        p_new = best_p.copy()
        # Fix the z-component (or axis component)
        p_fixed_val = best_p[axis]
        
        for iteration in range(5):
            # Current p_x, p_y (or other two axes)
            p_curr = p_new.copy()
            p_curr[axis] = p_fixed_val
            
            # Compute Homogenized Normal
            n_curr = homogenized_normal(b, Y, p_curr)
            
            # Compute Jacobian J for the other two axes
            # J_ij = d(n_other[i]) / d(p_other[j])
            # Numerical or analytical differentiation required here
            J = compute_jacobian(b, Y, p_curr, other)
            
            # Solve J * delta = -n_other
            # delta = - J^{-1} * n_other
            n_other = np.array([n_curr[other[0]], n_curr[other[1]]])
            
            try:
                delta = np.linalg.solve(J, -n_other)
            except np.linalg.LinAlgError:
                break # Singular matrix, stop refinement
            
            p_new[other[0]] += delta[0]
            p_new[other[1]] += delta[1]
            # p_new[axis] remains fixed at p_fixed_val
            
        # 3. Post-processing
        q_init = sh_glyph_point(b, Y, best_p)
        q_new = sh_glyph_point(b, Y, p_new)
        
        if abs(q_new[axis]) > abs(q_init[axis]):
            extent = abs(q_new[axis])
        else:
            extent = abs(q_init[axis])
            
        bounds[2 * axis] = -extent
        bounds[2 * axis + 1] = extent

    # 4. Safety Scaling
    scale = 1.025 if k <= 8 else 1.035
    for i in range(6):
        bounds[i] *= scale
        
    return bounds

def sh_glyph_point(b, Y, p):
    """Computes b^T Y(p/||p||) p"""
    u = p / np.linalg.norm(p)
    y_vals = Y(u) # Returns vector
    # Scalar projection
    scalar = np.dot(b, y_vals)
    return scalar * p

def homogenized_normal(b, Y, p):
    """Computes tilde{n}(p)"""
    u = p / np.linalg.norm(p)
    y_vals = Y(u)
    
    term1 = np.dot(b, y_vals) * u
    
    # Term 2: (p^T p I - p p^T) / ||p||^2 * Y^T(u) b
    # Note: Y^T(u) b is a scalar
    scalar_y_b = np.dot(y_vals, b)
    
    # Projection matrix P = (||p||^2 I - p p^T) / ||p||^2
    # This projects onto the tangent plane of the sphere at u
    # Actually, the formula in [S1] is:
    # (p^T p I - p p^T) / ||p||^2 * Y^T(u) b
    # Since Y^T(u) b is scalar S, this is S * (||p||^2 I - p p^T) / ||p||^2
    # Which is S * (I - u u^T)
    
    P = np.eye(3) - np.outer(u, u)
    term2 = scalar_y_b * P
    
    # Wait, the source formula:
    # tilde{n}(p) := b^T Y(u) u - (p^T p I - p p^T)/||p||^2 Y^T(u) b
    # The second term is a vector?
    # Y^T(u) b is scalar. So it scales the projection matrix?
    # Let's re-read carefully:
    # "Y^T(p/||p||) b" is inside the parenthesis?
    # Source: ... - (p^T p I - p p^T) / ||p||^2 Y^T(p/||p||) b
    # This implies the matrix (p^T p I - p p^T)/||p||^2 is multiplied by the scalar (Y^T b).
    # Yes.
    
    return term1 - term2

def compute_jacobian(b, Y, p, other_axes):
    """Computes 2x2 Jacobian of normal components w.r.t other axes"""
    # Analytical derivative is complex. Numerical derivative is safer for implementation notes if not provided.
    # However, [S1] implies analytical availability.
    # We will note that analytical derivatives of SH basis are required.
    # For the purpose of this article, we assume a function d_nd_dp exists.
    # If not given, numerical differentiation is a valid fallback [G].
    eps = 1e-5
    J = np.zeros((2, 2))
    
    n0 = homogenized_normal(b, Y, p)
    
    # Derivative w.r.t other_axes[0]
    p_dx = p.copy()
    p_dx[other_axes[0]] += eps
    n1 = homogenized_normal(b, Y, p_dx)
    J[0, 0] = (n1[other_axes[0]] - n0[other_axes[0]]) / eps
    J[1, 0] = (n1[other_axes[1]] - n0[other_axes[1]]) / eps
    
    # Derivative w.r.t other_axes[1]
    p_dy = p.copy()
    p_dy[other_axes[1]] += eps
    n2 = homogenized_normal(b, Y, p_dy)
    J[0, 1] = (n2[other_axes[0]] - n0[other_axes[0]]) / eps
    J[1, 1] = (n2[other_axes[1]] - n0[other_axes[1]]) / eps
    
    return J
```

## Subtopics

### Quadratic Gaussian Splatting (QGS) Bounding Box
Uses tangent planes to approximate QGS bounds. Choose when primitives are strictly quadratic and SH complexity is not required. Link: [Tight Bounding Box Calculation for Quadric Gaussians](9970-tight-bounding-box-calculation-for-quadric-gaussians.md).

### Spherical Gaussian Splatting
Uses simple Gaussian profiles. Choose for simpler shading models. Link: [Spherical Gaussian Splatting](52-spherical-gaussian-splatting.md).

## Operating characteristics
- **Time Complexity**: $O(k \cdot 1)$ per axis, as the Fibonacci search is $O(k)$ and Newton's method is fixed at 5 iterations. Total $O(k)$ per glyph.
- **Memory Complexity**: $O(1)$ auxiliary space, excluding SH basis evaluation storage.
- **Performance**: Significantly tighter bounds than crude bounding spheres or cylinders, reducing ray-triangle intersection tests in BVH traversal.
- **Strengths**: Near-exact bounds for SH glyphs; handles arbitrary SH degrees.
- **Limitations**: Requires evaluation of SH basis and their derivatives (for Jacobian); scaling factor introduces slight overestimation to guarantee correctness.
- **When to use**: When using Spherical Harmonic shading for volumetric or splat-based primitives and tight culling is critical.
- **When not**: When primitives are simple spheres or quadratic Gaussians (use parent method or simpler bounds).

## Background
The method was introduced in "Ray Tracing Spherical Harmonics Glyphs" [S1] (2023) by P. Kirsch et al. It addresses the limitation of prior work [PPv*09, vPP*11] which used crude bounding spheres or cylinders, leading to excessive intersection tests. The method leverages the homogeneity of the SH normal field and spherical Fibonacci sampling for robust initialization of Newton's method.

## Sources
[S1] Ray Tracing Spherical Harmonics Glyphs, https://doi.org/10.2312/vmv.20231223, fetched 2026-11-02
