# Parabolic Sphere Tracing

Also called: Analytical tracing in a single cell, Parabolic ray tracing

## Overview
Parabolic Sphere Tracing is a ray marching method for rendering heterogeneous media where the squared refractive index (RIF) varies linearly within geometric cells [S1]. It solves the ray tracing equations analytically by assuming the ray trajectory is a second-order polynomial (parabola) within each cell, allowing for exact intersection detection with planar boundaries without iterative stepping [S1]. It sets itself apart from standard sphere tracing by replacing the constant-speed assumption with a physically accurate parabolic path derived from the Eikonal equation, enabling efficient rendering of complex glass effects like bubbles and surface irregularities [S1].

## How it works
**Inputs:**
- Initial ray origin $\mathbf{x}_0$ and direction $\mathbf{p}_0$ (momentum) [S1].
- A voxel grid defining the medium, where each voxel is subdivided into tetrahedral cells [S1].
- Squared RIF values $\eta^2_i$ at the vertices of each tetrahedron [S1].
- A Signed Distance Field (SDF) $S(\mathbf{x})$ for surface boundaries (e.g., glass panel faces or bubbles) [S1].

**Outputs:**
- Intersection point $\mathbf{x}_{hit}$ and parameter $\tau_{hit}$ along the parabolic ray [S1].
- Updated ray state for the next cell [S1].

**Data Structures:**
- **RIF Grid:** A 3D grid of voxels. Each voxel contains 8 vertices. Each vertex stores a scalar $\eta^2$ [S1].
- **Tetrahedral Decomposition:** Each voxel is divided into 6 tetrahedra [S1]. Each tetrahedron is defined by 4 vertex indices [G].
- **Cell Coefficients:** For each tetrahedron, precomputed coefficients $\{A_0, A_1, A_2, A_3\}$ defining the linear RIF function [S1].

**Method Steps:**

1.  **Define RIF within a Cell:**
    Inside a tetrahedral cell, the squared refractive index is defined as a linear function of position:
    $$ \eta^2(\mathbf{x}) = A_0 + \boldsymbol{\gamma} \cdot \mathbf{x} $$
    where $\boldsymbol{\gamma} = [A_1, A_2, A_3]^T$ is the constant gradient of the squared RIF [S1]. The coefficients $\{A_0, A_1, A_2, A_3\}$ are derived from barycentric interpolation of the squared RIF values $\{\eta^2_0, \eta^2_1, \eta^2_2, \eta^2_3\}$ at the tetrahedron's vertices [S1].

2.  **Compute Ray Trajectory:**
    The ray position $\mathbf{x}(\tau)$ and momentum $\mathbf{p}(\tau)$ as functions of the ray parameter $\tau$ are given by second-order polynomials:
    $$ \mathbf{x}(\tau) = \frac{1}{4}\boldsymbol{\gamma} \tau^2 + \mathbf{p}_0\tau + \mathbf{x}_0 $$
    $$ \mathbf{p}(\tau) = \frac{1}{2}\boldsymbol{\gamma} \tau + \mathbf{p}_0 $$
    where $\mathbf{x}_0$ and $\mathbf{p}_0$ are the initial position and direction (momentum) at the start of the cell [S1].

3.  **Verify Eikonal Equation:**
    The condition $\|\mathbf{p}(\tau)\| = \eta(\mathbf{x}(\tau))$ is satisfied for all $\tau$ if it holds at $\tau=0$ [S1]. This holds because $\|\mathbf{p}(\tau)\|^2 = \frac{1}{4} \|\boldsymbol{\gamma}\|^2 \tau^2 + \boldsymbol{\gamma} \cdot \mathbf{p}_0 \tau + \|\mathbf{p}_0\|^2$ and $\eta^2(\mathbf{x}(\tau)) = A_0 + \boldsymbol{\gamma} \cdot \mathbf{x}(\tau)$ expand identically when the initial condition $\|\mathbf{p}_0\| = \eta(\mathbf{x}_0)$ is met [S1].

4.  **Determine Step Size $\Delta \tau$:**
    To step to the next intersection, calculate the maximum safe $\Delta \tau$ based on the SDF $S(\mathbf{x})$ [S1]. The arc length $s$ is related to $\tau$ by $ds = \eta(\mathbf{x}(\tau)) d\tau$ [S1]. Since $\eta \ge 1$, using $\Delta \tau = S(\mathbf{x}_k)$ may lead to missed intersections because the physical distance covered is larger than $S(\mathbf{x}_k)$ [S1]. A safe upper bound for $\Delta \tau$ is found by locally approximating $\eta$ by its minimum value within the current cell, $\eta_{min}$, yielding $\Delta \tau \le S(\mathbf{x}_k) / \eta_{min}$ [S1].

5.  **Find Intersection with Planar Boundary:**
    To find the intersection with a planar boundary defined by $\mathbf{n} \cdot \mathbf{x} = q$, substitute $\mathbf{x}(\tau)$ into the plane equation [S1]. This yields a quadratic equation for $\tau$:
    $$ \frac{1}{4}(\mathbf{n} \cdot \boldsymbol{\gamma}) \tau^2 + (\mathbf{n} \cdot \mathbf{p}_0) \tau + (\mathbf{n} \cdot \mathbf{x}_0 - q) = 0 $$
    Solve the quadratic equation for $\tau$ [S1].

6.  **Handle SDF Discontinuities:**
    If the ray starts near an SDF discontinuity (e.g., glass surface), $S(\mathbf{x}_k)$ may be overestimated [S1]. To avoid errors, ensure the RIF grid is larger than 1 unit in the glass thickness direction so that a ray inside a tetrahedron does not cover both the discontinuity zone and a panel face [S1].

7.  **Update and Repeat:**
    Update $\mathbf{x}_0 \leftarrow \mathbf{x}(\tau_{hit})$ and $\mathbf{p}_0 \leftarrow \mathbf{p}(\tau_{hit})$ [S1]. Determine which tetrahedron the ray enters next and repeat from Step 1 [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_quadratic(a, b, c):
    """Solve a*t^2 + b*t + c = 0. Returns smallest positive root or None."""
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return None
        t = -c / b
        return t if t > 1e-9 else None
    delta = b*b - 4*a*c
    if delta < 0:
        return None
    sqrt_delta = math.sqrt(delta)
    t1 = (-b - sqrt_delta) / (2*a)
    t2 = (-b + sqrt_delta) / (2*a)
    roots = []
    if t1 > 1e-9: roots.append(t1)
    if t2 > 1e-9: roots.append(t2)
    return min(roots) if roots else None

def parabolic_sphere_trace(ray_origin, ray_momentum, grid, sdf):
    """
    ray_origin: (x, y, z)
    ray_momentum: (px, py, pz)
    grid: Object providing get_cell_coeffs(tet_id) -> (A0, gamma_x, gamma_y, gamma_z)
          and get_eta2_min(tet_id) -> min_eta2
          and find_tet_containing_point(point) -> tet_id
          and get_tet_planes(tet_id) -> list of (normal, q)
    sdf: Function sdf(x, y, z) -> distance
    """
    x0 = ray_origin
    p0 = ray_momentum
    
    # Determine initial tetrahedron
    tet_id = grid.find_tet_containing_point(x0)
    
    while True:
        # Get cell coefficients
        A0, gx, gy, gz = grid.get_cell_coeffs(tet_id)
        gamma = (gx, gy, gz)
        min_eta2 = grid.get_eta2_min(tet_id)
        min_eta = math.sqrt(min_eta2)
        
        # Calculate safe step size in tau
        dist = sdf(x0[0], x0[1], x0[2])
        # Guard against negative distances or zero
        if dist <= 0:
            # Hit surface or inside object, handle termination or reflection
            break 
            
        delta_tau = dist / min_eta
        
        # Find intersection with any planar boundary of the current tetrahedron
        planes = grid.get_tet_planes(tet_id)
        min_tau_hit = None
        
        for n, q in planes:
            # Quadratic coefficients for n . x(tau) = q
            # n . (1/4 * gamma * tau^2 + p0 * tau + x0) = q
            # (1/4 * n.g) tau^2 + (n.p0) tau + (n.x0 - q) = 0
            
            a = 0.25 * (n[0]*gamma[0] + n[1]*gamma[1] + n[2]*gamma[2])
            b = n[0]*p0[0] + n[1]*p0[1] + n[2]*p0[2]
            c = n[0]*x0[0] + n[1]*x0[1] + n[2]*x0[2] - q
            
            t_hit = solve_quadratic(a, b, c)
            
            if t_hit is not None and 0 < t_hit <= delta_tau:
                if min_tau_hit is None or t_hit < min_tau_hit:
                    min_tau_hit = t_hit
        
        # If no boundary intersection found within safe step, step to end of safe distance
        if min_tau_hit is None:
            tau_step = delta_tau
        else:
            tau_step = min_tau_hit
            
        # Update ray state
        tau = tau_step
        x1_x = 0.25 * gamma[0] * tau**2 + p0[0] * tau + x0[0]
        x1_y = 0.25 * gamma[1] * tau**2 + p0[1] * tau + x0[1]
        x1_z = 0.25 * gamma[2] * tau**2 + p0[2] * tau + x0[2]
        
        p1_x = 0.5 * gamma[0] * tau + p0[0]
        p1_y = 0.5 * gamma[1] * tau + p0[1]
        p1_z = 0.5 * gamma[2] * tau + p0[2]
        
        x0 = (x1_x, x1_y, x1_z)
        p0 = (p1_x, p1_y, p1_z)
        
        # Check if we hit a boundary exactly
        if min_tau_hit is not None:
            # Intersection found
            return x0, p0, tau_step
            
        # Move to next tetrahedron
        # [G] The sources do not specify the grid traversal algorithm; standard ray-box/tet traversal or spatial acceleration structures are used to find the next intersected tetrahedron.
        tet_id = grid.find_next_tetray(x0, p0)
        if tet_id is None:
            break # Ray left the volume
```

**Parameters:**
- **RIF Grid Resolution:** Must be a multiple of the bubble voxel grid resolution to guarantee no intersection with a bubble is missed while stepping through the tetrahedron [S1].
- **Glass Thickness:** The RIF grid should be larger than 1 unit in the glass thickness direction to avoid covering both the SDF discontinuity zone and a panel face [S1].

**Edge Cases and Pitfalls:**
- **$\tau$ vs Arc Length:** The ray parameter $\tau$ is not arc length $s$ [S1]. Using $\Delta \tau = S(\mathbf{x}_k)$ directly may lead to missed intersections because the physical distance is larger [S1].
- **SDF Overestimation:** If the ray starts near an SDF discontinuity, $S(\mathbf{x}_k)$ may be overestimated [S1]. This is mitigated by ensuring the RIF grid is larger than 1 in the thickness direction [S1].
- **Precision:** Solving the quadratic equation for intersection requires careful handling of near-zero coefficients [G].

## Subtopics

### [Parabolic Sphere Tracing for Heterogeneous Media Gradient Estimation](14538-parabolic-sphere-tracing-for-heterogeneous-media-gradient-es.md)
This method estimates transmitted caustics by finding stationary optical paths through a heterogeneous refractive medium (such as a glass panel) using a gradient-based optimizer. It computes the gradient of the Optical Path Length (OPL) using paraxial ray theory to handle non-linear ray trajectories in varying index of refraction (RIF) fields. It sets itself apart from [Paraxial Ray Tracing](14547-paraxial-ray-tracing.md) by explicitly deriving the gradient corrections required for heterogeneous media where the RIF varies spatially, enabling the use of quasi-Newton solvers for caustic estimation.

### [Paraxial Ray Tracing](14547-paraxial-ray-tracing.md)
Paraxial ray tracing is a method for tracing rays in the vicinity of a central ray by computing first-order perturbations $\delta \mathbf{x}$ and $\delta \mathbf{p}$, allowing for the estimation of caustics and light transport. It builds on [Parabolic Sphere Tracing](14525-parabolic-sphere-tracing.md) by leveraging the analytical solution of rays in media with linear squared refractive index to propagate a bundle of nearby rays efficiently.

## Operating characteristics
- **Time Complexity:** $O(1)$ per cell intersection, as the ray trajectory and boundary intersections are solved analytically [S1]. The total time depends on the number of cells traversed [S1].
- **Memory Complexity:** $O(N)$ for storing the RIF grid and tetrahedral decomposition, where $N$ is the number of voxels [S1].
- **Measured Performance:** In the source, rendering was performed at $1024 \times 1024$ resolution with 1M samples per pixel using Mitsuba3 [S1]. The RIF grid resolution was $1024 \times 1024 \times 2$ and the bubble voxel grid was $64 \times 64 \times 1$ [S1].
- **Strengths:** Exact intersection detection with planar boundaries; physically accurate ray paths in heterogeneous media; efficient for glass rendering with bubbles and surface irregularities [S1].
- **Limitations:** Limited to media where squared RIF is linear within cells; requires tetrahedral decomposition of voxels; sensitive to SDF discontinuities if grid resolution is not handled correctly [S1].
- **When to Use:** Rendering of hand-blown glass panels, heterogeneous refractive media with linear RIF gradients, and caustic estimation in such media [S1].

## Background
Parabolic Sphere Tracing was introduced in the paper "Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering" [S1]. It is designed to model and render hand-blown glass panels, handling surface irregularities, bubbles, and heterogeneous refractive index [S1]. The method leverages the analytical solution of ray tracing equations in media with linear squared refractive index, allowing for efficient and accurate rendering of complex glass effects [S1].

## Sources
[S1] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
