# Quadric Tracing

Also called: Augmented Sphere Tracing (contextual variant)

## Overview
Quadric tracing accelerates sphere tracing by precomputing an augmented distance field using quadric surfaces (second-degree algebraic surfaces) to bound or unbound scene geometry, reducing the number of Signed Distance Function (SDF) evaluations [S1]. It solves the slowdown of sphere tracing near surfaces and with increasing scene complexity, where function evaluation time and convergence slow drastically [S1]. Unlike relaxed sphere tracing (which uses a scalar to determine step size and reverts if too large) or enhanced sphere tracing (which uses previous two radii to approximate planar surfaces), quadric tracing uses precomputed geometric bounds to accelerate convergence [S1]. It supports two configurations: (i) accelerating raytracing without losing precision (original SDF still needed), or (ii) entirely replacing the SDF with an interpolated surface [S2, abstract only, unofficial]. It builds on [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md).

## How it works
**Inputs:**
*   Ray $r(t) = \mathbf{p}_0 + t\mathbf{v}$, where $\mathbf{p}_0$ is the origin and $\mathbf{v}$ is the normalized direction vector [S1].
*   Precomputed grid of quadric parameters and SDF values [S1].
*   Original SDF function $f(\mathbf{p})$ (for configuration i) [S1].

**Outputs:**
*   Hit distance $t$ and hit point $\mathbf{p}$, or failure [G].

**Data Structures:**
*   **Grid Cell:** 128 bits total per cell [S1].
    *   Quadric of revolution: 96 bits (3 floats) [S1]. Defined relative to grid point $\mathbf{p}_c$ [S1]. The axis of revolution direction $\mathbf{n} \in \mathbb{R}^3$ ($|\mathbf{n}|_2 = 1$) is multiplied by $2 + k$ to store the quadric parameters [S1].
    *   SDF value: 32 bits (1 float) [S1].
*   **Quadric Parameters:**
    *   Scalar $k \in [-1, 1]$ encoding the shape (eccentricity and curvature) [S1].
    *   Conic coefficients $A(k), B(k), C(k)$ derived from $k$:
        $$A(k) = k^2$$
        $$B(k) = 2(k - 1/2)$$
        $$C(k) = -k$$
    *   These define the implicit equation $A \cdot x^2 + B \cdot y^2 + C \cdot y = 0$ in the local 2D plane [S1].

**Preprocessing (Offline/Initialization):**
For every cell in parallel on the GPU [S1]:
1.  Start from the quadric origin $\mathbf{p}_c$ [S1].
2.  Shoot rays in $N$ uniformly sampled directions $\mathbf{v}_i$ ($i = 1, \dots, N$) [S1].
3.  Sphere trace each ray $\mathbf{p}_c + t\mathbf{v}_i$ until the surface or the bounding box is reached [S1].
4.  For each ray-surface intersection $(x_i, y_i, z_i) := \mathbf{p}_c + t_i\mathbf{v}_i$, compute the unique $k_i \in [-1, 1]$ defining the quadric of revolution touching the surface at that point [S1].
    *   Operate in the 2D plane defined by $\mathbf{v}_i$ and normal $\mathbf{n}$ [S1].
    *   Let $\mathbf{q} = (q_x, q_y) \in \mathbb{R}^2$ be the rotated projection where $\mathbf{n}$ is the y-axis [S1].
    *   Solve for $k$ using the quadratic equation:
        $$q_x^2 \cdot k^2 + (2 \operatorname{sgn}(q_y) \cdot q_y^2 - q_y) \cdot k - q_y^2 = 0$$
    *   Select the smaller solution for $k_i$ [S1].
5.  Determine the cell's $k$: $k := \min\{k_i \mid i \in \{1, \dots, N\}\}$ to obtain the narrowest candidate unbounding quadric region [S1].
6.  Store $\mathbf{n}(2+k)$ and the SDF value in the grid cell [S1].

**Rendering (Per Ray):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quadric_trace(ray_origin, ray_dir, grid, sdf, t_max, epsilon):
    t = 0.0
    while t < t_max:
        p = ray_origin + t * ray_dir
        cell = grid.query(p)
        n = cell.quadric_axis / (2 + cell.k)  # Recover normalized axis
        k = cell.k
        A, B, C = conic_coefficients(k)
        
        # Transform ray to local quadric space (align n to z-axis)
        p_loc, v_loc = transform_to_local(p, ray_dir, n)
        x0, y0, z0 = p_loc
        vx, vy, vz = v_loc
        
        # Ray-quadric intersection coefficients
        a = A * vx**2 + A * vy**2 + B * vz**2
        b = 2 * A * x0 * vx + 2 * A * y0 * vy + 2 * B * z0 * vz + C * vz
        c = A * (x0**2 + y0**2) + B * z0**2 + C * z0
        
        # Solve quadratic
        roots = solve_quadratic(a, b, c)
        t1, t2 = roots if roots else (-float('inf'), float('inf'))
        
        # Handle hyperbola branch omission
        if abs(k) < 0.5:
            if (z0 + t1 * vz) * k < 0:
                t1 = -float('inf')
            if (z0 + t2 * vz) * k < 0:
                t2 = float('inf')
        
        # Select first valid intersection t_quad
        if t1 == -float('inf'):
            t_quad = t2
        elif 0 < t2 < float('inf'):
            t_quad = t1
        elif t1 < 0:
            t_quad = float('inf')
        else:
            t_quad = 0
            
        # Step selection
        d_quad = t_quad  # Distance is invariant under rigid transformation
        d_sdf = sdf(p)
        
        if d_quad < d_sdf and d_quad > 0:
            step = d_quad
        else:
            step = d_sdf
            
        if step == 0:
            step = epsilon  # Avoid infinite loop on degenerate cases
        t += step
        
        if d_sdf < epsilon:
            return t, p
    return None, None  # Escaped
```

**Parameters:**
*   $k \in [-1, 1]$: Encodes the shape of the quadric (eccentricity and curvature) [S1].
*   $N$: Number of uniformly sampled directions during preprocessing [S1].
*   $\epsilon$: Small convergence threshold for surface hit detection [G].
*   $t_{max}$: Maximum ray distance for termination [G].

**Pitfalls:**
*   For $|k| < 1/2$ (hyperbolas), the solution corresponding to the unwanted branch must be omitted [S1].
*   If the quadric does not contain the whole cell that it is assigned to, the acceleration is zero or negligible for some positions [S1].
*   Using $k > 1$ was never found to be faster when using quadratic bounds [S3].

## Subtopics

### Enhanced Sphere Tracing with Quadratic Bounds
Combines regular or improved quadratic Taylor bounds with enhancements: Sub-stepping, ES+1, and Adaptive computation of $\gamma F_n$ [S3]. With enhancements, quadratic bounds provide massive performance gains over linear bounds with same enhancements: $\times 4.0$ and $\times 1.7$ speedups on test scenes [S3]. With enhancements, quadratic bounds provide $\times 6.7$ and $\times 4.1$ speedups over the naive method on test scenes [S3]. Using $k > 1$ was never found to be faster when using quadratic bounds [S3].

## Operating characteristics
*   **Speedup:** Offers 20% to 100% speedup in rendering static scenes [S1][S2, abstract only, unofficial].
*   **Complexity:** Reduces the number of SDF evaluations by taking larger steps along the ray [S1].
*   **Strengths:** Amortizes the slowdown caused by the complexity of the geometry [S1]. Effective for grazing rays [S3].
*   **Limitations:** Requires preprocessing time and memory for the grid [S1]. Acceleration is negligible if the quadric does not contain the whole cell [S1].
*   **When to use:** Static scenes with complex implicit surfaces where SDF evaluation is expensive [S1].

## Background
Quadric tracing was introduced to accelerate sphere tracing for implicit surfaces defined by SDFs, which are often expensive to compute [S1]. It generalizes the unbounding sphere and separating plane approach to unbounding quadrics for any SDF [S1]. The method was developed by Csaba Bálint et al. at Eötvös Loránd University, Budapest, Hungary [S1].

## Sources
[S1] A Geometric Method for Accelerated Sphere Tracing of Implicit Surfaces, https://doi.org/10.14232/actacyb.290007, fetched 2026-10-26
[S2] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S3] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
