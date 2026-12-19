# Enhanced Sphere Tracing

Also called: Aggressive Marching, Aggressive Ray Marching, Aggressive Sphere Tracing, Bálint and Valasek method, Over-relaxed sphere tracing, Sphere tracing with over-relaxation

## Overview
Enhanced Sphere Tracing is a family of ray-marching acceleration techniques that increase the step size beyond the conservative signed distance field (SDF) value to reduce the number of iterations required for convergence [S1][S5, S8, unofficial]. It addresses the performance bottleneck of standard sphere tracing, particularly at grazing angles where the ray travels nearly parallel to the surface, causing standard steps to become excessively small [S1]. The method sets itself apart from its siblings by using either a constant over-relaxation multiplier (Aggressive Marching) or a geometric prediction based on the previous two steps (Bálint and Valasek method) to take larger leaps, while incorporating safety checks to prevent missing intersections [S5, S8, unofficial].

## How it works
The method comprises two primary variants: **Aggressive Marching** (constant over-relaxation) and **Enhanced Sphere Tracing** (geometric prediction with over-relaxation) [S1][S5, S8, unofficial]. Both require a conservative SDF $f(\mathbf{p})$ where the field never overstates the distance to the surface [S3, unofficial].

### Inputs and Outputs
*   **Inputs:** Ray origin $\mathbf{p} \in \mathbb{R}^3$, ray direction $\mathbf{v} \in \mathbb{R}^3$ (unit length, $|\mathbf{v}|=1$), SDF function $f$, maximum step count $i_{max}$, convergence threshold $\epsilon$ (or minimum radius), and method-specific parameters ($\alpha$, $\omega$, $\sigma$) [S8, unofficial].
*   **Outputs:** Distance $t \in [0, +\infty)$ traveled along the ray to the surface [S8, unofficial].

### Data Structures
The algorithm maintains a history of the last two SDF values (radii) and the previous step size to predict the next step [S5, S8, unofficial].
*   $r_{i-1}$: Radius of the unbounding sphere at the previous-to-last step.
*   $r_i$: Radius of the unbounding sphere at the last step.
*   $r_{i+1}$: Radius of the unbounding sphere at the current step.
*   $d_i$: Step size taken to reach the current position.
*   $t$: Total distance traveled along the ray.

### Aggressive Marching (Constant Over-Relaxation)
This variant, attributed to Keinert et al. [S3, S8, unofficial], multiplies the SDF value by a constant factor $\alpha > 1$ to accelerate convergence.

1.  **Initialize:** $t = 0$, $r_{prev} = 0$ [S5, S8, unofficial].
2.  **Loop:** While $i < i_{max}$ and $|f(\mathbf{p} + t\mathbf{v})| > \epsilon$:
    *   Query SDF: $d = f(\mathbf{p} + t\mathbf{v})$ [S1].
    *   Calculate Step: $step = \alpha \cdot |d|$ [S1].
    *   **Safety Check:** If the step is too large (implementation dependent, often checking against a global Lipschitz bound $\lambda$ or local gradient), fallback to standard sphere tracing ($step = |d|$) [S2][S4, unofficial].
    *   Update Position: $t = t + step$.
    *   Increment $i$.

**Parameters:**
*   $\alpha$: Aggressive factor. Default 1.5 [S1]. Range 1.2–1.8 is effective; higher values cause holes in thin geometry [S1].
*   $\sigma$: Overstepping factor in range $[0, 1]$. Used in some implementations to scale the safe stepping distance $o(p) = (1+\sigma)\frac{|f(p)|}{\lambda}$ [S2]. Typical $\sigma \approx 1.2$ reduces queries by factor 1.2 [S2].

### Enhanced Sphere Tracing (Geometric Prediction)
This variant, by Bálint and Valasek [S5, S8, unofficial], assumes the surface is locally flat and uses the previous two steps to predict the optimal step size. It combines this prediction with an over-relaxation factor $\omega$ [S5, S8, unofficial].

1.  **Initialize:**
    *   $t = 0$
    *   $r_{i-1} = 0$
    *   $r_i = 0$
    *   $r_{i+1} = +\infty$
    *   $d_i = 0$
    *   $i = 0$ [S5, S8, unofficial].
2.  **Loop:** While $i < i_{max}$ and $r_{i+1}$ is not too small (i.e., $> \epsilon$):
    *   **Predict Next Radius:** Calculate the expected radius $r_{next}$ using geometric similarity of triangles formed by the ray and the unbounding spheres [S5, S8, unofficial]:
        $$ r_{next} = r_i \cdot \frac{d_i - r_{i-1} + r_i}{d_i + r_{i-1} - r_i} $$
        [S5, S8, unofficial]
    *   **Calculate Step Size:** Apply over-relaxation $\omega$ to the predicted geometry. The step $d_i$ is calculated as [S5, S8, unofficial]:
        $$ d_i = r_i + \omega \cdot r_i \cdot \frac{d_i - r_{i-1} + r_i}{d_i + r_{i-1} - r_i} $$
        Note: Some sources define the step directly as $d_i = r_{i-1} + \omega \cdot r_{next}$ [S5, unofficial]. The formula above is the explicit expansion found in Algorithm 3 of [S5, S8, unofficial].
        *   $\omega$: Relaxation parameter. Range $(0, 1]$ [S5, S8, unofficial]. Typical value 1.6 is cited in [S3, unofficial] for over-relaxation, but [S5, S8, unofficial] specify $\omega \in (0, 1)$ to decrease boldness in concave regions [S3, S5, S8, unofficial].
    *   **Advance Ray:**
        *   Proposed new position: $\mathbf{p}_{new} = \mathbf{p} + (t + d_i)\mathbf{v}$ [S5, S8, unofficial].
        *   Query SDF: $r_{i+1} = f(\mathbf{p}_{new})$ [S5, S8, unofficial].
    *   **Safety Check (Overlap):**
        *   If $d_i > r_i + r_{i+1}$, the spheres are disjoint, indicating a potential missed intersection (surface is locally concave or non-planar) [S5, S8, unofficial].
        *   **Fallback:** Reset step to conservative value: $d_i = r_i$. Re-evaluate $r_{i+1} = f(\mathbf{p} + (t + d_i)\mathbf{v})$ [S5, S8, unofficial].
    *   **Update History:**
        *   $t = t + d_i$
        *   $r_{i-1} = r_i$
        *   $r_i = r_{i+1}$
        *   $i = i + 1$

**Pseudocode (Bálint and Valasek Variant):**
```python
def enhanced_sphere_tracing(p, v, f, max_steps, epsilon, omega):
    t = 0.0
    r_prev = 0.0      # r_{i-1}
    r_curr = 0.0      # r_i
    r_next = float('inf') # r_{i+1}
    d_step = 0.0      # d_i
    
    for i in range(max_steps):
        if r_next <= epsilon:
            break
            
        if i == 0:
            # First step initialization: standard sphere tracing [G]
            d_step = abs(f(p))
        else:
            # Geometric prediction for next radius
            numerator = d_step - r_prev + r_curr
            denominator = d_step + r_prev - r_curr
            
            if abs(denominator) < 1e-9:
                d_step = r_curr
            else:
                # Predicted radius r_pred
                r_pred = r_curr * (numerator / denominator)
                # Step size with over-relaxation
                d_step = r_curr + omega * r_pred
        
        # Advance ray
        p_new = p + (t + d_step) * v
        r_next = f(p_new)
        
        # Safety check: spheres must overlap (d_step <= r_curr + r_next)
        if d_step > r_curr + r_next:
            # Fallback to standard sphere tracing step
            d_step = abs(r_curr)
            p_new = p + (t + d_step) * v
            r_next = f(p_new)
            
        # Update history
        t += d_step
        r_prev = r_curr
        r_curr = r_next
        
    return t
```

### Edge Cases and Pitfalls
*   **Thin Geometry:** Aggressive marching ($\alpha > 1$) can cause the ray to trespass two surfaces in thin areas, leaving the ray outside the shape and causing infinite marching or small holes [S1].
*   **Non-Conservative Fields:** Over-relaxation is unsound if the SDF overstates the distance. The field must be conservative (never overstate distance) [S3, unofficial].
*   **Non-Planar Surfaces:** The geometric prediction assumes local flatness. On non-smooth surfaces (e.g., Mandelbulb fractals), the performance gain is marginal, and the algorithm performs similarly to basic sphere tracing [S5, S6, unofficial].
*   **Convergence Condition:** For aggressive marching, convergence requires $|1 - \alpha \sin \theta| < 1$, where $\theta$ is the angle between the ray and surface normal [S1].

## Subtopics

### [Parallel Sphere Carving Algorithm](4165-parallel-sphere-carving-algorithm.md)
The Parallel Sphere Carving Algorithm is a method for automatically computing tight bounding volumes (convex polyhedra or ellipsoids) for objects defined by conservative signed distance fields (SDFs). It solves the problem of generating acceleration structures for implicit surfaces without requiring knowledge of the underlying primitive representation. Unlike standard sphere tracing which discards empty segments along a ray to find an intersection, Sphere Carving discards empty volumes (spheres) in space to find a bounding volume of the surface. It is agnostic of the function representation, requiring only a conservative SDF query, and provides strict bounding guarantees that neural approaches lack.

### Overstepping
A technique where you march a small distance further outside the Minimum Distance Sphere (MDS) edge to decrease the number of times marched, increasing performance [S10, unofficial]. It marches to the edge of the MDS, then a small distance further outside [S10, unofficial]. If the original MDS and the new MDS overlap, it continues; if they do not overlap, it steps back to the edge of the first MDS and continues normally [S10, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces the number of SDF queries significantly [S1][S5, S6, unofficial]. For aggressive marching with $\alpha=1.5$, the minimum number of steps $k$ decreases from 52 to 33 for a grazing angle of 10 degrees ($d=1.0, \epsilon=5 \times 10^{-5}$) [S1].
*   **Performance:** Enhanced sphere tracing performs up to 50% better than relaxed sphere tracing (Keinert et al.) and basic sphere tracing in terms of error-decrease velocity [S5, S6, unofficial]. On the Mandelbulb fractal, it shows a consistent advantage up to 1.5 times better than the relaxed algorithm [S5, S6, unofficial].
*   **Memory:** Low memory overhead, requiring only storage of the last two radii and step sizes [S5, unofficial].
*   **Strengths:** Faster convergence at grazing angles; stabilizes training in neural rendering by allowing sampling behind the surface [S1]; robust on smooth surfaces [S5, unofficial].
*   **Limitations:** Can produce artifacts (holes) on very thin geometry [S1]; marginal gain on non-smooth/fractal surfaces [S5, S6, unofficial]; requires conservative SDFs [S3, unofficial].

## Background
The over-relaxation concept was introduced by Keinert et al. in 2014 as "Relaxed Sphere Tracing" [S3, S8, unofficial]. The geometric prediction variant, later termed "Enhanced Sphere Tracing", was proposed by Bálint and Valasek in 2018 [S5, S8, unofficial]. The method is used in real-time ray marching for SDF rendering [S5, unofficial] and differentiable rendering of neural implicit surfaces [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] Segment Tracing Using Local Lipschitz Bounds, https://doi.org/10.1111/cgf.13951, fetched 2026-10-26
[S3] Over-relax the viewport sphere tracer so scaled fields stop dropping out, https://github.com/kmatzen/sinter/pull/79, fetched 2026-10-27 (unofficial)
[S4] aparis69/Segment-Tracing, https://github.com/aparis69/Segment-Tracing, fetched 2026-10-27 (unofficial)
[S5] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S6] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
[S7] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S8] Csaba Bálint 1. Introduction 2. Sphere Tracing 3. Relaxed ..., https://people.inf.elte.hu/csabix/publications/articles/WSPS_2019_Poster.pdf, fetched 2026-10-29 (unofficial)
[S9] Modelado de geometría mediante "Signed Distance Functions" y desarrollo de algoritmos para su intersección, https://core.ac.uk/download/478827061.pdf, fetched 2026-10-30 (unofficial)
[S10] Sphere Tracing GPU An evaluation of the Sphere Tracing algorithm and a GPU designed to run it, https://odr.chalmers.se/items/37b0e53f-fc76-4b0e-96d8-8e864573ada9/full, fetched 2026-10-29 (unofficial)
