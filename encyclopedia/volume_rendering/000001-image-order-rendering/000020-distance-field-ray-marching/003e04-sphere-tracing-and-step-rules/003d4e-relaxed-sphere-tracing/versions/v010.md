# Relaxed Sphere Tracing

Also called: Keinert et al. sphere tracing

## Overview
Relaxed Sphere Tracing is a ray marching algorithm that accelerates traversal by scaling up the conservative step size of standard sphere tracing by a factor of $1 + \omega$ [S1, unofficial][S2, unofficial][S4, unofficial]. It improves performance over basic sphere tracing by taking larger steps, while reverting to the standard step size if the unbounding spheres of two consecutive steps are disjoint to ensure no intersections are skipped [S1, unofficial][S2, unofficial][S4, unofficial]. It is distinct from Enhanced Sphere Tracing, which optimally approximates planar surfaces using tangential sphere constraints [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{p} \in \mathbb{R}^3$, ray direction $\mathbf{v} \in \mathbb{R}^3$, Signed Distance Function Estimate (SDFE) $f: \mathbb{R}^3 \rightarrow \mathbb{R}$, relaxation parameter $\omega \ge 0$, maximum iteration count $i_{max}$, and convergence threshold $\epsilon$ [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Output:** Distance traveled along the ray $t \in [0, +\infty)$ [S1, unofficial][S2, unofficial][S3, unofficial].

**Data Structures:**
*   $t$: Accumulated distance along the ray (float).
*   $i$: Current iteration counter (integer).
*   $r_i$: SDF value (unbounding radius) at the current step $i$ (float).
*   $r_{i+1}$: SDF value at the next step $i+1$ (float).
*   $d_i$: Tentative step size for iteration $i$ (float).

**Algorithm Steps:**
1.  **Initialization:** Set iteration counter $i := 0$, previous radius $r_i := 0$, next radius $r_{i+1} := +\infty$, and accumulated distance $t := 0$ [S1, unofficial][S2, unofficial][S3, unofficial].
2.  **Loop Condition:** While $i < i_{max}$ and $r_{i+1}$ is not too small (i.e., $r_{i+1} > \epsilon$):
    a.  **Calculate Tentative Step:** Compute the relaxed step size $d_i := r_i + \omega \cdot r_i = r_i(1 + \omega)$ [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
    b.  **Evaluate SDF:** Evaluate the SDF at the tentative new position: $r_{i+1} := f(\mathbf{p} + (t + d_i) \cdot \mathbf{v})$ [S1, unofficial][S2, unofficial][S3, unofficial].
    c.  **Disjoint Sphere Check:** If the unbounding spheres of the current and next steps are disjoint, indicated by $d_i > r_i + r_{i+1}$, the algorithm must revert to the basic sphere tracing step size to prevent skipping intersections [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]:
        i.  Set $d_i := r_i$ [S1, unofficial][S2, unofficial][S3, unofficial].
        ii. Re-evaluate the SDF at the corrected position: $r_{i+1} := f(\mathbf{p} + (t + d_i) \cdot \mathbf{v})$ [S1, unofficial][S2, unofficial][S3, unofficial].
    d.  **Update State:** Advance the ray and update radii:
        i.  $t := t + d_i$ [S1, unofficial][S2, unofficial][S3, unofficial].
        ii. $r_i := r_{i+1}$ [S1, unofficial][S2, unofficial][S3, unofficial].
        iii. Increment $i := i + 1$ [S1, unofficial][S2, unofficial][S3, unofficial].
3.  **Termination:** The loop terminates when $i \ge i_{max}$ or $r_{i+1} \le \epsilon$ [S1, unofficial][S2, unofficial][S3, unofficial].

**Pseudocode:**
```python
def relaxed_sphere_tracing(ray_origin, ray_direction, sdf, max_steps, relaxation_param, epsilon):
    """
    Relaxed Sphere Tracing algorithm by Keinert et al.
    
    Args:
        ray_origin: Camera origin (vec3)
        ray_direction: Ray direction (vec3, will be normalized)
        sdf: Signed Distance Function callable sdf(p)
        max_steps: Maximum number of iterations
        relaxation_param: Relaxation parameter omega (float >= 0)
        epsilon: Convergence threshold (float)
        
    Returns:
        t: Distance traveled along the ray (float)
    """
    # Normalize direction to ensure step sizes match Euclidean distances
    v = ray_direction / (ray_direction.x**2 + ray_direction.y**2 + ray_direction.z**2)**0.5
    
    t = 0.0
    i = 0
    r_i = 0.0
    r_next = float('inf')
    
    while i < max_steps and r_next > epsilon:
        # Calculate tentative step size: d_i = r_i * (1 + omega)
        d_i = r_i * (1.0 + relaxation_param)
        
        # Evaluate SDF at tentative new position
        p_tentative = ray_origin + (t + d_i) * v
        r_next = sdf(p_tentative)
        
        # Check if unbounding spheres are disjoint
        # Condition: d_i > r_i + r_next
        if d_i > r_i + r_next:
            # Revert to basic sphere tracing step size
            d_i = r_i
            # Re-evaluate SDF at corrected position
            p_corrected = ray_origin + (t + d_i) * v
            r_next = sdf(p_corrected)
            
        # Update accumulated distance and current radius
        t = t + d_i
        r_i = r_next
        i = i + 1
        
    return t
```

**Parameters:**
*   $\omega$: The relaxation parameter used to scale up the step size. A typical value example given is 0.6, resulting in a step factor of 1.6 [S4, unofficial]. The sources do not specify an optimal range, but it must be non-negative [S1, unofficial][S2, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Disjoint Spheres:** If the unbounding spheres of two consecutive steps are disjoint ($d_i > r_i + r_{i+1}$), the algorithm falls back to the basic step size $d_i := r_i$ to ensure no intersection is skipped [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
*   **Precision:** The check $d_i > r_i + r_{i+1}$ relies on floating-point arithmetic. In degenerate cases where surfaces are very close or the ray grazes a surface, precision errors might trigger unnecessary fallbacks or, conversely, miss disjoint conditions if not handled with a small tolerance [G].
*   **Initial Step:** The initialization $r_i := 0$ and $r_{i+1} := +\infty$ ensures the first step is calculated correctly [S1, unofficial][S2, unofficial][S3, unofficial]. However, if the ray starts exactly on the surface ($f(\mathbf{p}) = 0$), $r_i$ becomes 0, leading to $d_i = 0$ [G]. The loop condition $r_{i+1} > \epsilon$ handles termination, but care must be taken to avoid infinite loops if $\epsilon$ is too small or if the SDF returns 0 repeatedly [G].
*   **Direction Normalization:** The algorithm assumes $\mathbf{v}$ is a unit vector. If the input direction is not normalized, step sizes will be scaled incorrectly relative to the Euclidean distance returned by the SDF, causing convergence errors [G].

## Subtopics

### [Incremental Minimum Step Relaxed Sphere Tracing](19529-incremental-minimum-step-relaxed-sphere-tracing.md)
Incremental Minimum Step Relaxed Sphere Tracing is a variant that accelerates traversal by combining the step-scaling logic of Relaxed Sphere Tracing with an incrementally increasing minimum step size. It adjusts the step size based on the previous distance estimate to handle glassy artifacts at low step counts.

### Relaxed Sphere Tracing with Backward Correction
A ray marching algorithm that uses a relaxed sphere tracing step combined with a backward correction if the step size decreases significantly [S5, unofficial]. It initializes $t=0$, $pft=0$, $or=TRACE\_OR$, and loops $i$ from 0 to $stepcount-1$ [S5, unofficial]. It evaluates $ft = sdf(RAY(r,t))$ [S5, unofficial]. If $ft < pft \times (or - 1)$, it performs a backward correction: $t -= (or - 1) \times pft$, then re-evaluates $ft = sdf(RAY(r,t))$ [S5, unofficial]. If $ft \le 0$, it returns $vec2(t - stepsize, t)$ [S5, unofficial]. Otherwise, it advances: $t += ft \times or + stepsize$ [S5, unofficial]. After the loop, it returns $vec2(t - stepsize, t)$ [S5, unofficial].

### BlobTree Distance Bound Correction
A method to correct the signed distance bound for BlobTree models to allow large steps in Sphere Tracing outside the object's compact support [S6]. Let $b: \mathbb{R}^3 \rightarrow \mathbb{R}$ be the scalar field function of a BlobTree, $T$ be the threshold, and $\lambda$ be the Lipschitz bound of $b$ [S6]. Let $d(\mathbf{p}, \Omega)$ be the distance to the boundary of the domain $\Omega$ [S6]. The corrected function $f(\mathbf{p})$ is: $f(\mathbf{p}) = \begin{cases} (T - b(\mathbf{p}))/\lambda & \text{if } \mathbf{p} \in \Omega \\ T/\lambda + d(\mathbf{p}, \Omega) & \text{otherwise} \end{cases}$ [S6]. For standard BlobTrees, $b(\mathbf{p}) = 0$ for $\mathbf{p} \notin \Omega$, making the distance bound constant and equal to $T/\lambda$ outside the object, which yields small values outside and slows algorithms such as Sphere Tracing [S6].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time Complexity:** The algorithm reduces the number of iterations compared to basic sphere tracing by taking larger steps, thus improving performance [S1, unofficial][S2, unofficial][S4, unofficial]. However, the disjoint sphere check adds a conditional branch and potential re-evaluation of the SDF, which may introduce overhead in cases where the fallback is frequent [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space, storing only a few scalar variables ($t, i, r_i, r_{next}, d_i$) [S1, unofficial][S2, unofficial][S3, unofficial].

**Measured Performance:**
*   The algorithm was implemented in GLSL and tested on scenes with planar surfaces and complex geometry [S2, unofficial].
*   It improves performance over basic sphere tracing by taking larger steps [S1, unofficial][S2, unofficial][S4, unofficial].
*   Enhanced Sphere Tracing was found to be decisively better than Relaxed Sphere Tracing in performance metrics (error-decrease velocity) across all iteration counts, outperforming it on every iteration count despite the enhanced algorithm's more expensive step construction [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement, provides significant speedup over basic sphere tracing for smooth surfaces, and guarantees no intersections are skipped through the fallback mechanism [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Limitations:** Performance degrades if the fallback to basic sphere tracing is frequent (e.g., near complex or highly curved surfaces) [G]. It is less optimal than Enhanced Sphere Tracing for planar surfaces [S2, unofficial].

**When to Use:**
*   Use when a simple acceleration technique is needed for smooth SDFs and implementation simplicity is prioritized over maximum performance [G].
*   Avoid when high accuracy on planar surfaces is required or when Enhanced Sphere Tracing is available, as it offers better convergence rates [S2, unofficial].

## Background
**Origin:**
*   The algorithm was presented by Keinert et al. in 2014 [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
*   It was later used in Claybook to implement a real-time simulation based computer game [S4, unofficial].

**History and Development:**
*   Sphere tracing was originally introduced by Hart in 1994 [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
*   Keinert et al. noted that the step size of basic sphere tracing is often too conservative and proposed scaling it up by a factor of $1 + \omega$ [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].
*   Csaba Bálint and Gábor Valasek later proposed Enhanced Sphere Tracing, which builds on the disjoint sphere check from Relaxed Sphere Tracing but optimizes the step size for planar surfaces [S2, unofficial][S4, unofficial].

**Applications:**
*   Real-time rendering of implicit surfaces [G].
*   Computer games (e.g., Claybook) [S4, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S3] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
[S4] Csaba Bálint 1. Introduction 2. Sphere Tracing 3. Relaxed ..., https://people.inf.elte.hu/csabix/publications/articles/WSPS_2019_Poster.pdf, fetched 2026-10-29 (unofficial)
[S5] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
[S6] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
