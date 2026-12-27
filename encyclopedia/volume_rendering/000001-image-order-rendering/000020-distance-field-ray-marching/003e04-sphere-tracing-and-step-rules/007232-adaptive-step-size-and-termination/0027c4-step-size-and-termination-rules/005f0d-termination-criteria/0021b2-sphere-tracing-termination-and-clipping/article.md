# Sphere Tracing Termination and Clipping

Also called: Sphere Tracing Stopping Criteria, Sphere Tracing Termination Conditions

## Overview
Sphere Tracing Termination and Clipping defines the conditions under which a ray-marching loop evaluating a Signed Distance Field (SDF) or similar scene function must halt, ensuring the ray either hits a surface, escapes the scene, or stops due to computational limits [S1]. It distinguishes itself from sibling methods like [Early Ray Marching Termination (Threshold)](13009-early-ray-marching-termination-threshold.md) by focusing on geometric proximity ($d < \delta$) and oscillation detection rather than accumulated opacity or density thresholds [S1]. It builds on [Termination Criteria](17794-termination-criteria.md) by providing specific, robust stopping rules for distance-field traversal [G].

## How it works
The method operates on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates the scene function $f(\mathbf{p})$ at position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine step size and check termination [G].

**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
*   Scene function $f(\mathbf{p})$ returning signed distance [G].
*   Maximum iteration count $k_{max}$ [S1].
*   Stopping distance threshold $\delta$ [S1].
*   Far plane clipping depth $t_{far}$ [S1].

**Outputs:**
*   Boolean indicating surface hit [G].
*   Final distance $t$ or intersection point $\mathbf{p}$ [G].

**Data Structures:**
*   `prev_d`: A scalar storing the distance value from the previous iteration to detect oscillation [S1].

**Parameters:**
*   $\delta = 0.0003$: Stopping distance threshold [S1].
*   $k_{max} = 200$: Maximum sphere tracing iterations [S1].
*   $t_{far} = 5.0$: Far plane clipping depth [S1].

**Steps:**
1.  Initialize $t = 0.0$ [G].
2.  Initialize `prev_d` to `None` to track distance history for oscillation detection [G].
3.  Loop for $i$ from 0 to $k_{max} - 1$:
    a.  **Far Plane Check:** If $t > t_{far}$, terminate as miss/escape [S1].
    b.  **Position:** Compute $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
    c.  **Evaluation:** Compute $d = f(\mathbf{p})$ [S1].
    d.  **Validity Check:** If $d$ is infinite or NaN, terminate as miss [G].
    e.  **Surface Hit Check:** If $|d| < \delta$, terminate as hit [S1].
    f.  **Oscillation Check:** If `prev_d` is not `None`, compare current $d$ with previous $d_{bk-1}$; if $|d - d_{bk-1}| < 6\delta$, terminate to prevent infinite loops in flat or noisy regions [S1].
    g.  **Update History:** Store $d$ in `prev_d` for the next iteration [G].
    h.  **Step Size:** Compute $\Delta t = |d|$ (standard sphere tracing step size equals the signed distance magnitude) [G].
    i.  **Advance:** $t \leftarrow t + \Delta t$ [G].
4.  If loop completes without hitting surface or oscillation, terminate as miss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sphere_trace_termination(ray_origin, ray_direction, scene_func, 
                             max_iterations=200, delta=0.0003, far_plane=5.0):
    """
    Sphere tracing loop with oscillation detection and far plane clipping.
    """
    t = 0.0
    prev_d = None
    
    for _ in range(max_iterations):
        # Far plane clipping
        if t > far_plane:
            return False, t
        
        p = ray_origin + ray_direction * t
        d = scene_func(p)
        
        # Guard against unbounded scene functions returning inf/nan
        if math.isinf(d) or math.isnan(d):
            return False, t
        
        # Surface hit: distance below threshold
        if abs(d) < delta:
            return True, t
        
        # Oscillation check
        if prev_d is not None:
            if abs(d - prev_d) < 6 * delta:
                return False, t
        
        prev_d = d
        
        # Step size: standard sphere tracing uses the absolute distance
        step = abs(d)
        # Clamp step to prevent zero-step infinite loops
        step = max(step, 1e-6)
        t += step
        
    return False, t
```

**Edge Cases and Pitfalls:**
*   **Oscillation:** In regions where the SDF is flat or noisy, the step size may become very small, causing the ray to jitter. The oscillation check $|d_{bk} - d_{bk-1}| < 6\delta$ prevents infinite loops in these scenarios [S1].
*   **Far Plane:** Rays escaping the scene must be clipped to avoid unnecessary computation. The far plane depth $t_{far}$ is a fixed parameter in the reference implementation [S1].
*   **Precision:** When $f(\mathbf{p})$ is near zero, floating-point precision may cause step sizes to fluctuate; the oscillation guard and minimum step clamp mitigate this [G]. Unbounded scene functions may return `inf` or `nan`, requiring explicit validity checks before evaluation [G].

## Subtopics

### [Affine Arithmetic Early Skip Test](4313-affine-arithmetic-early-skip-test.md)
The Affine Arithmetic Early Skip Test is a constant-time heuristic used in distance-field ray marching to detect if a ray does not collide with an object within a specific working interval, thereby avoiding expensive root-finding operations. It distinguishes itself from sibling methods like Bracketed Newton Bisection (BNB) by providing immediate non-collision detection and a conservative starting point for subsequent searches, rather than searching for monotonic intervals of derivatives.

### [Dynamic Epsilon for Self-Intersection Prevention](4318-dynamic-epsilon-for-self-intersection-prevention.md)
Dynamic epsilon is a method for preventing self-intersection artifacts in secondary rays (such as refraction or reflection) within sphere tracing by computing a local offset dynamically at each intersection point, rather than using a global constant. It solves the problem where global epsilon values are inappropriate for sphere tracing because intersection distances from the surface exhibit large variations, particularly when screen-space termination metrics are used. Unlike siblings that may use fixed offsets or affine arithmetic, this method adapts the offset magnitude to the local signed distance bound, ensuring robustness against precision issues near the surface while maintaining performance.

### [Convex Object Optimization](4367-convex-object-optimization.md)
Convex Object Optimization accelerates sphere tracing through convex objects represented by a signed distance field (SDF) enclosed by a convex bounding volume. It solves the problem of inefficient ray marching when the ray origin lies inside the object, where standard sphere tracing requires many small steps to traverse the interior. It sets itself apart from standard sphere tracing by avoiding internal steps entirely for internal origins, and from gradient-based optimizations by relying only on the bounding volume geometry rather than per-step gradient computations. It builds on [Sphere Tracing Termination and Clipping](2635-sphere-tracing-termination-and-clipping.md).

### [Discontinuity Reduction via Fixed-Point Iteration](4368-discontinuity-reduction-via-fixed-point-iteration.md)
Discontinuity reduction via fixed-point iteration is a post-processing step applied to intersection points retrieved by sphere tracing to smooth out discontinuities in the signed distance function $f(p)$ and reduce artifacts in procedural texturing. It sets itself apart from its siblings by trading a slight increase in average geometric error for significantly reduced visual discontinuities across the screen-space domain, whereas [Affine Arithmetic Early Skip Test](4313-affine-arithmetic-early-skip-test.md) focuses on skipping empty space and [Dynamic Epsilon for Self-Intersection Prevention](4318-dynamic-epsilon-for-self-intersection-prevention.md) focuses on preventing self-intersection artifacts.

### [Ray Intersection with Grazing Point Detection](4463-ray-intersection-with-grazing-point-detection.md)
A ray intersection method that performs sphere tracing to find the primary intersection while simultaneously tracking the 'grazing point' (the point on the surface where the ray direction is tangent to the surface normal, indicated by a zero directional derivative). It returns the intersection time, validity, grazing point status, and the grazing point position. It sets itself apart from standard sphere tracing by explicitly identifying and refining grazing contacts, which are often missed or poorly resolved by standard termination rules.

### [Gradient Magnitude Windowing](8299-gradient-magnitude-windowing.md)
Gradient Magnitude Windowing is a binary windowing function used to determine if a ray sample's gradient magnitude satisfies requirements for further rendering, specifically for contour rendering where high gradient magnitude indicates an object surface. It solves the problem of isolating object surfaces by ensuring only samples exceeding a gradient magnitude threshold contribute to the rendering process.

### Cone Tracing Error Threshold
A method to determine the adaptive error threshold $\hat{\epsilon}$ based on the ray distance and pixel footprint, ensuring rays terminate when the pixel cone intersects the surface [S2]. It applies this same threshold $\hat{\epsilon}$ during adaptive integration to bound the error [S2]. The error threshold is calculated as $\hat{\epsilon}(\hat{x}) = \hat{x} \hat{r}_p$, where $\hat{x}$ is the distance along the ray in undeformed space and $\hat{r}_p$ is the radius of one pixel in undeformed space [S2]. The pixel radius in undeformed space is calculated as $\hat{r}_p = s r_p J_D^{-1}$, where $s$ is the distance in deformed space, $r_p$ is the pixel radius in deformed space, and $J_D^{-1}$ is the inverse Jacobian determinant [S2]. If the threshold is too high, artifacts manifest as the surface 'swimming', appearing in different places depending on view direction [S2].

### Blend Mode
A rendering mode that traverses voxels and sums their value until value accumulation results in enough content, either being opaque for early termination or containing greater than zero content for blending with a user-specified background [S3, unofficial]. It traverses voxels and sums their value, checking if value accumulation results in enough content: either opaque for early termination or greater than zero for blending with background [S3, unofficial]. The high cost of voxel access can shrink or invert performance gains of block walking and culling in this mode [S3, unofficial].

### Optimized Binary Search with Local Lipschitz Bounds
A binary search method that recursively subdivides an interval, using local Lipschitz bounds to exclude intervals earlier and shrink sub-intervals asymmetrically [S4]. It uses the local Lipschitz bound $\lambda(e)$ to exclude intervals earlier in the recursive bisection process [S4]. It shrinks the interval $e=[a,b]$ to $[e_a, e_b]$ using $e_a = a + |f(a)|/\lambda(e)$ and $e_b = b - |f(b)|/\lambda(e)$ to improve bisection efficiency [S4]. Given an interval $[a, b]$ with function values $f(a)$ and $f(b)$ and local Lipschitz bound $\lambda(e)$, it shrinks the interval to $[e_a, e_b]$ using the update rules: $e_a = a + |f(a)|/\lambda(e)$ and $e_b = b - |f(b)|/\lambda(e)$ [S4]. The optimized binary search achieved similar field function query reduction and timing speed-ups compared to standard binary search [S4]. Compared to standard binary search which cuts the segment in two equal parts, this method reduces the number of field function queries similarly to Segment Tracing and provides timing speed-ups [S4].

### Screen-Space Intersection Selection
A technique to eliminate 'aura' artifacts caused by rays grazing objects [S5, unofficial]. Instead of using the last step of a non-intersecting ray, it uses the point where the ray was closest to the object in screen space, and terminates the ray when this screen-space distance equals half the pixel distance [S5, unofficial]. During ray marching, it tracks the minimum distance between the ray position and the object surface in screen space (or the minimum $f(p)$ value relative to screen projection) [S5, unofficial]. It terminates the ray march if the screen-space distance from the ray to the object becomes less than or equal to half the distance between adjacent pixels [S5, unofficial]. If the ray does not intersect the object, it returns the position corresponding to the minimum screen-space distance found during the march as the intersection point [S5, unofficial].

### Pile-Top Ray Clipping
Clips upward-tracing rays to the top of a particle pile to prevent walking through empty cells up to the ceiling [S6, unofficial]. It runs a 64-thread compute pass (pile_top.wgsl) each frame to find the highest sorted particle center, then clips rays to the slab under this maximum height plus the largest particle radius [S6, unofficial]. The thread count is 64 [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(k)$ where $k$ is the number of iterations until termination. In practice, $k$ is bounded by $k_{max}$ [S1].
*   **Memory Complexity:** $O(1)$ for the core loop, storing only current and previous distance values for oscillation check [S1].
*   **Measured Performance:** Specific performance metrics are not given in the sources for the base termination criteria alone, but oscillation checks and far plane clipping are noted as necessary for robustness [S1].
*   **Scaling:** Performance scales with scene complexity and ray density. The fixed iteration limit $k_{max}$ provides a hard upper bound on computation time per ray [S1].
*   **Strengths:** Robust against infinite loops via oscillation detection; prevents wasted computation on distant rays via far plane clipping; simple to implement [S1].
*   **Limitations:** The fixed threshold $\delta$ and far plane $t_{far}$ are empirically chosen for specific experimental setups and may require tuning for different scales or scenes [S1].
*   **When to use:** Standard sphere tracing for SDFs where robustness against oscillation and escape is required [S1].
*   **When not to use:** When high-precision surface intersection is required without post-processing (consider [Dynamic Epsilon for Self-Intersection Prevention](4318-dynamic-epsilon-for-self-intersection-prevention.md)); when rendering volumes with opacity thresholds (consider [Early Ray Marching Termination (Threshold)](13009-early-ray-marching-termination-threshold.md)) [G].

## Background
The method originates from standard sphere tracing techniques, with specific termination criteria detailed in the "Neural Geometric Level of Detail" paper [S1]. The paper introduces oscillation detection and far plane clipping as essential components for stable real-time rendering with implicit 3D shapes [S1]. The parameters $\delta = 0.0003$, $k_{max} = 200$, and $t_{far} = 5.0$ are empirically chosen for the experiments in that work [S1].

## Sources
[S1] Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes, https://doi.org/10.1109/cvpr46437.2021.01120, fetched 2026-10-26
[S2] Non-linear sphere tracing for rendering deformed signed distance fields, https://doi.org/10.1145/3355089.3356502, fetched 2026-10-29
[S3] [PDF] Sparse Volume Rendering using Hardware Ray Tracing and Block ..., https://gpuopen.com/download/SA2021_BlockWalk.pdf, fetched 2026-10-26 (unofficial)
[S4] Segment Tracing Using Local Lipschitz Bounds, https://doi.org/10.1111/cgf.13951, fetched 2026-10-26
[S5] 要約EnhancedSphereTracing～より良いレイマーチングに向けて～, https://qiita.com/Hirai0827/items/eddcb73a1976c3088b88, fetched 2026-10-26 (unofficial)
[S6] voxel-gi-particles: ray-traced lightbox about twice as fast, same image, https://github.com/Siroko/kansei/pull/114, fetched 2026-10-26 (unofficial)
