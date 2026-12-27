# Quadric Tracing

Also called: Augmented Sphere Tracing (contextual variant)

## Overview
Quadric tracing is a method to accelerate sphere tracing by precomputing an augmented distance field using quadric surfaces (second-degree algebraic surfaces) to bound or unbound scene geometry, reducing the number of Signed Distance Function (SDF) evaluations [S1]. It solves the slowdown of sphere tracing near surfaces and with increasing scene complexity, where function evaluation time and convergence slow drastically [S1]. Unlike relaxed sphere tracing (which uses a scalar to determine step size and reverts if too large) or enhanced sphere tracing (which uses previous two radii to approximate planar surfaces), quadric tracing uses precomputed geometric bounds to accelerate convergence [S1]. It supports two configurations: (i) accelerating raytracing without losing precision (original SDF still needed), or (ii) entirely replacing the SDF with an interpolated surface [S2, abstract only, unofficial].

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
1.  **Initialization:** $t \leftarrow 0$ [G].
2.  **Marching Loop:**
    *   If $t > t_{max}$, break [G].
    *   Current position $\mathbf{p} = \mathbf{p}_0 + t\mathbf{v}$ [G].
    *   Query the grid cell containing $\mathbf{p}$ to retrieve quadric parameters ($\mathbf{n}, k$) and SDF value $d_{grid}$ [S1].
    *   **Quadric Intersection:**
        *   Transform ray to local quadric space where axis of revolution is $\mathbf{z}$ (or align $\mathbf{n}$ to $\mathbf{z}$) [S1]. Let local ray be $\mathbf{p}_{loc} + t\mathbf{v}_{loc}$ [S1].
        *   Compute quadratic coefficients for ray-quadric intersection:
            $$a = A \cdot v_{x}^2 + A \cdot v_{y}^2 + B \cdot v_{z}^2$$
            $$b = 2A \cdot x_0 \cdot v_{x} + 2A \cdot y_0 \cdot v_{y} + 2B \cdot z_0 \cdot v_{z} + C \cdot v_{z}$$
            $$c = A \cdot (x_0^2 + y_0^2) + B \cdot z_0^2 + C \cdot z_0$$
        *   Solve $at^2 + bt + c = 0$ for roots $t_1 \le t_2$ [S1].
        *   If no real roots, interval $I := [-\infty, +\infty]$ [S1].
        *   If $|k| < 1/2$ (hyperbolas), omit unwanted branch [S1]:
            *   If $(z_0 + t_1 v_{z}) \cdot k < 0$, $I := [-\infty, t_2]$ [S1].
            *   If $(z_0 + t_2 v_{z}) \cdot k < 0$, $I := [t_1, +\infty]$ [S1].
        *   Select first intersection $t_{quad}$:
            *   $t_{quad} := t_2$ if $t_1 = -\infty$ [S1].
            *   $t_{quad} := t_1$ if $0 < t_2 < +\infty$ [S1].
            *   $t_{quad} := \infty$ if $t_1 < 0$ [S1].
            *   $t_{quad} := 0$ if otherwise [S1].
    *   **Step Selection:**
        *   Calculate step size $d_{quad}$ from $t_{quad}$ (mapped back to global space if necessary) [S1].
        *   Evaluate original SDF at $\mathbf{p}$ to get $d_{sdf} = f(\mathbf{p})$ [S1].
        *   Use $d_{quad}$ as the step size if it is valid and larger than $d_{sdf}$ (acceleration), otherwise use $d_{sdf}$ [S1]. *Note: The source states quadric tracing intersects the ray with the precomputed quadric to accelerate tracing convergence, often yielding a step size that skips several grid cells [S1]. It stops when the computed distance value dips below a threshold, switching to enhanced sphere tracing for final convergence [S1].*
        *   Let $d_{step}$ be the chosen step size [G].
    *   **Advance:** $t \leftarrow t + d_{step}$ [G].
    *   **Termination:** If $d_{sdf} < \epsilon$, hit surface [G].
3.  **Shading:** Compute properties upon hit [G].

**Pitfalls:**
*   For $|k| < 1/2$, the solution corresponding to the unwanted hyperbola branch must be omitted [S1].
*   If the quadric does not contain the whole cell, acceleration is zero or negligible [S1].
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
