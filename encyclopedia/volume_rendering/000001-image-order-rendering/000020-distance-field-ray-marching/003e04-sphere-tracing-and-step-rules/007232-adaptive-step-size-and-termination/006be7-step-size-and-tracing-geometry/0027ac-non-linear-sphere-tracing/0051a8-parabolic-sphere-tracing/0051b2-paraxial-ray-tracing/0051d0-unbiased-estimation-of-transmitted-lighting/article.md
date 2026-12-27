# Unbiased Estimation of Transmitted Lighting

Also called: Fermat's Principle Path Tracing, Two-Point Tracing for Caustics

## Overview
This method estimates transmitted caustics by finding direct light paths between a receptor point and a light source using Fermat’s principle, handling both refractive interfaces and heterogeneous media [S1]. It distinguishes itself from surface-only techniques like Manifold Walk by characterizing curved light paths inside heterogeneous materials, allowing unified estimation of surface and volume-induced caustics [S1].

## How it works
**Inputs:**
- Receptor point $\mathbf{x}_0$ [S1].
- Light source point $\mathbf{x}_n$ [S1].
- $n-1$ intermediate points $\mathbf{x}_i$ ($1 \le i \le n-1$) lying on refractive interfaces defined by Signed Distance Functions (SDFs) $g_i$ [S1].
- Refractive Index Function (RIF) $\eta(\mathbf{x})$ [S1].

**Outputs:**
- The optical path length $L$ and the path configuration satisfying Fermat's principle [S1].

**Data Structures:**
- The RIF $\eta(\mathbf{x})$ is approximated within a single cell (e.g., a tetrahedron or voxel) such that $\eta^2(\mathbf{x})$ is linear:
  $$ \eta^2(\mathbf{x}) = A_0 + A_1 x + A_2 y + A_3 z = A_0 + \boldsymbol{\gamma} \cdot \mathbf{x} $$
  where $\boldsymbol{\gamma} = [A_1, A_2, A_3]^T$ is a constant gradient vector $\nabla \eta^2 = \boldsymbol{\gamma}$ [S1].
- Bubbles are considered as opaque obstacles to limit path estimation complexity [S1]. The implementation uses a voxel grid for bubbles, and the RIF resolution must be a multiple of the bubble voxel grid resolution to guarantee no missed intersections while stepping through cells [S1].

**Steps:**
1. **Formulate Optical Path Length:** Define the optical path length $L$ between $\mathbf{x}_0$ and $\mathbf{x}_n$ through the intermediate points:
   $$ L(\mathbf{x}_0, \dots, \mathbf{x}_n) = \sum_{k=0}^{n-1} \int_{\mathbf{x}_k}^{\mathbf{x}_{k+1}} \eta(\mathbf{x}) \, ds $$
   [S1]

2. **Apply Fermat's Principle:** Seek paths where the variation of the optical path length is zero ($dL = 0$) [S1]. This defines a variational problem where the physical paths are the stationary points of $L$ [S1].

3. **Solve for Ray Trajectories in Heterogeneous Media:**
   If the RIF satisfies the linear squared condition $\eta^2(\mathbf{x}) = A_0 + \boldsymbol{\gamma} \cdot \mathbf{x}$, the ray trajectory $\mathbf{x}(\tau)$ and momentum $\mathbf{p}(\tau)$ are second-order polynomials [S1]:
   $$ \mathbf{x}(\tau) = \frac{1}{4}\boldsymbol{\gamma} \tau^2 + \mathbf{p}_0 \tau + \mathbf{x}_0 $$
   $$ \mathbf{p}(\tau) = \frac{1}{2}\boldsymbol{\gamma} \tau + \mathbf{p}_0 $$
   where $\mathbf{p}(\tau)$ is the momentum vector satisfying $\|\mathbf{p}(\tau)\| = \eta(\mathbf{x}(\tau))$ [S1]. The constant $\mathbf{p}_0$ is determined by the initial direction at $\mathbf{x}_0$ [S1].

4. **Handle Refractive Interfaces:**
   For interfaces defined by SDFs $g_i$, the intermediate points $\mathbf{x}_i$ must lie on the zero-level set of $g_i$ [S1]. The solver adjusts $\mathbf{x}_i$ to minimize $L$ while satisfying $g_i(\mathbf{x}_i) = 0$ [S1].

5. **Check for Obstacles:**
   During the tracing of the path segments, check for intersections with bubbles [S1]. Bubbles are treated as opaque obstacles; if a path intersects a bubble, it is discarded or considered invalid [S1].

6. **Iterative Optimization:**
   Use a numerical optimizer to find the set of intermediate points $\{\mathbf{x}_1, \dots, \mathbf{x}_{n-1}\}$ that minimizes $L$ (or satisfies $dL=0$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_fermat_path(x0, xn, interfaces, rif_params):
    # interfaces: list of SDF functions g_i
    # rif_params: tuple (A0, gamma) for eta^2(x) = A0 + gamma . x
    n = len(interfaces)
    # [G] Initialize intermediate points on interfaces via linear interpolation and projection
    x = [project_to_sdf(linear_interp(x0, xn, i), interfaces[i]) for i in range(n)]
    max_iterations = 1000
    tolerance = 1e-6
    step_size = 1e-3
    for _ in range(max_iterations):
        points = [x0] + x + [xn]
        L = 0.0
        for k in range(len(points) - 1):
            # [G] Compute optical path length along segment using analytical quadratic trajectory or numerical quadrature
            L += integrate_eta(points[k], points[k+1], rif_params)
        grad_L = []
        for i in range(n):
            # [G] Compute gradient of L w.r.t x[i]
            grad_L.append(gradient_wrt_xi(L, x, i, interfaces, rif_params))
        for i in range(n):
            x[i] = x[i] - step_size * grad_L[i]
            x[i] = project_to_sdf(x[i], interfaces[i])
        grad_norm = math.sqrt(sum(v**2 for v in grad_L))
        if grad_norm < tolerance:
            break
    # Sources do not specify the exact bubble intersection test
    if intersect_bubble_grid(points):
        return None
    return x, L

def linear_interp(x0, xn, t):
    return x0 + t * (xn - x0)

def project_to_sdf(x, g):
    # [G] Newton-Raphson projection onto g(x) = 0
    return x

def integrate_eta(p_start, p_end, rif_params):
    # [G] Analytical or numerical integration of eta along the segment
    return 0.0

def gradient_wrt_xi(L, x, i, interfaces, rif_params):
    # [G] Numerical or analytical gradient of L w.r.t x[i]
    return 0.0

def intersect_bubble_grid(points):
    # Sources do not specify the exact bubble intersection test
    return False
```

**Parameters:**
- `max_iterations`: Not given in the sources [S1].
- `tolerance`: Not given in the sources [S1].
- `step_size`: Not given in the sources [S1].
- RIF Resolution: In the example, $1024 \times 1024 \times 2$ for the RIF [S1].
- Bubble Voxel Grid: $64 \times 64 \times 1$ [S1].
- Note: RIF resolution must be a multiple of the bubble voxel grid resolution to guarantee no missed intersections [S1].

**Edge Cases and Pitfalls:**
- Bubbles are considered opaque obstacles to limit complexity [S1].
- Multiple paths may exist between two points; all must be found for unbiasedness [S1].
- Precision issues may arise when enforcing $g_i(\mathbf{x}_i) = 0$ exactly [G].

## Subtopics

### [Fermat-Path-Tracing](20558-fermat-path-tracing.md)
A path-finding method that simulates any number of diffractions or reflections by minimizing the optical path length according to Fermat’s principle. It is distinguished from Min-Path-Tracing (MPT) by its specific objective function: while MPT minimizes a generic cost function, FPT explicitly minimizes the optical path length. This makes it suitable for unbiased estimation of transmitted lighting in complex environments involving refractive interfaces and heterogeneous media, building on the parent framework of [Unbiased Estimation of Transmitted Lighting](14564-unbiased-estimation-of-transmitted-lighting.md).

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Implemented in Mitsuba3 using the standard path tracing integrator with 1M samples per pixel [S1]. Rendered at $1024 \times 1024$ resolution [S1].
- **Strengths:** Unified estimation of surface and volume-induced caustics; handles heterogeneous media with analytical solutions for specific RIF forms [S1].
- **Limitations:** Bubbles are treated as opaque, limiting the ability to model transmission through bubbles; complexity of path estimation increases with the number of interfaces [S1].
- **When to use:** When unbiased estimation of transmitted caustics through complex refractive interfaces and heterogeneous media is required [S1].
- **When not to use:** When performance is critical and approximate caustics are acceptable, or when bubbles need to be transparent [G].

## Background
The method is based on Fermat's principle, a fundamental principle in optics characterizing light ray trajectories [S1]. It was proposed to address the difficulty of finding direct paths between a receptor and a light source in the presence of refractive interfaces or media, where multiple paths may exist [S1]. The approach is similar in spirit to Manifold Walk but extends it to heterogeneous materials [S1]. It was implemented in Mitsuba3 and illustrated with a hand-blown cylinder glass panel [S1].

## Sources
[S1] Parabolic Sphere Tracing of Signed Distance Fields for Old Glass Modelling and Rendering, https://doi.org/10.1109/tvcg.2025.3613853, fetched 2026-11-05
