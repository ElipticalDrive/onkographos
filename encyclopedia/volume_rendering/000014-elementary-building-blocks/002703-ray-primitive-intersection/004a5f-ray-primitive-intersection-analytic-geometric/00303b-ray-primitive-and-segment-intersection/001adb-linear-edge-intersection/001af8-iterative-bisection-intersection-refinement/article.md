# Iterative Bisection Intersection Refinement

Also called: Bisection Refinement, Intersection refined isosurface rendering, Iso Hit Bisection, Isosurface Rendering with Intersection Refinement, Isosurface shader, Linear Interpolation Refinement, Ray Intersection Refinement

## Overview
Iterative Bisection Intersection Refinement is a post-detection technique used to accurately locate the intersection point of a viewing ray with an isosurface within a volume dataset [S1, unofficial][S4]. It solves the problem of geometric inaccuracy inherent in coarse fixed-step ray marching or sphere tracing by iteratively narrowing the interval known to contain the root [S1, unofficial][S3, unofficial]. It sets itself apart from its siblings by relying on repeated linear interpolation to refine the position, offering a balance of speed and moderate accuracy at the cost of additional scalar field evaluations [S1, unofficial][S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), the interval $[t_{prev}, t_{curr}]$ where a sign change in the scalar field value has been detected, the scalar field values at the interval endpoints $d_{prev}$ and $d_{curr}$, and the target isovalue $\rho$ [S1, unofficial][S4].
*   **Outputs:** The refined intersection parameter $t_{hit}$ (or position $\mathbf{x}_{hit}$) [S1, unofficial][S4].

**Data Structures:**
The method operates on scalar values and 3D coordinates [G]. No complex data structures are required beyond the ray parameters and the scalar field access function [S1, unofficial][S4].

**Steps:**
1.  **Initialization:** Define the search interval. Let $t_{near}$ (or $\mathbf{x}_{near}$) be the point outside the isovalue (where $f(t_{near}) < \rho$) and $t_{far}$ (or $\mathbf{x}_{far}$) be the point inside or at the isovalue (where $f(t_{far}) \ge \rho$) [S4]. In ray marching contexts, these correspond to $t_{prev}$ and $t_{curr}$ respectively [S1, unofficial].
2.  **Iteration Loop:** Repeat for a fixed number of iterations $N$ (typically 4 to 10) [S2][S4]:
    a.  **Linear Interpolation:** Compute the new candidate parameter $t_{new}$ using linear interpolation between the current bounds [S2]. The position is calculated as:
        $$ \mathbf{x}_{new} = (\mathbf{x}_{far} - \mathbf{x}_{near}) \frac{\rho - f_{near}}{f_{far} - f_{near}} + \mathbf{x}_{near} $$
        In parameter space $t$:
        $$ t_{new} = t_{near} + (t_{far} - t_{near}) \frac{\rho - f_{near}}{f_{far} - f_{near}} $$
        [S2][S4]
    b.  **Sampling:** Evaluate the scalar field value $f_{new}$ at $\mathbf{x}_{new}$ (or $d_M$ at $t_{new}$) [S2][S3, unofficial][S4].
    c.  **Interval Update:** Compare $f_{new}$ with $\rho$:
        *   If $f_{new} < \rho$ (the new point is outside the isovalue), update the lower bound: set $t_{near} = t_{new}$ and $f_{near} = f_{new}$ [S4].
        *   If $f_{new} \ge \rho$ (the new point is inside or at the isovalue), update the upper bound: set $t_{far} = t_{new}$ and $f_{far} = f_{new}$ [S4].
        *   *Note:* Some implementations use strict inequality for the upper bound update ($d_M > 0$) and lower bound update ($d_M < 0$) assuming centered zero-level sets [S3, unofficial]. While the method is named "bisection", it primarily uses linear interpolation [S2][S4], though some variants use strict midpoint bisection ($M = (L+R)/2$) [S3, unofficial].
3.  **Termination:** After $N$ iterations, the refined intersection parameter is $t_{new}$ [S4]. If $N=0$, return the midpoint of the final interval $(t_{min} + t_{max}) / 2$ [S3, unofficial].
4.  **Shading:** The refined point is shaded using the appropriate lighting model [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_volume(pos):
    """Standard trilinear interpolation of the scalar field at pos [G]."""
    # Implementation depends on the specific volume data structure
    return ... # Returns scalar value at pos

def intersect_domain_box(origin, direction, domain_min, domain_max):
    """Standard ray-AABB intersection. Returns (t_min, t_max)."""
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(direction[i]) < 1e-9:
            if origin[i] < domain_min[i] or origin[i] > domain_max[i]:
                return (float('inf'), -float('inf'))
        else:
            t1 = (domain_min[i] - origin[i]) / direction[i]
            t2 = (domain_max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return (t_min, t_max)

def refine_iso_hit_bisection(origin, direction, t_prev, t_curr, d_prev, d_curr, isovalue, num_iterations=5):
    """
    Refines the intersection of a ray with an isosurface using bisection.
    """
    t_near = t_prev
    t_far = t_curr
    f_near = d_prev
    f_far = d_curr
    
    # Guard: ensure valid interval for bisection
    if f_near >= isovalue or f_far < isovalue:
        return (t_near + t_far) / 2.0

    for _ in range(num_iterations):
        denom = f_far - f_near
        if abs(denom) < 1e-9:
            t_new = (t_near + t_far) / 2.0
        else:
            t_new = t_near + (t_far - t_near) * (isovalue - f_near) / denom
            
        pos_new = origin + t_new * direction
        f_new = sample_volume(pos_new)
        
        # Update bounds based on S4
        if f_new < isovalue:
            t_near = t_new
            f_near = f_new
        else:
            t_far = t_new
            f_far = f_new
            
    return t_new

def ray_march_with_refinement(origin, direction, domain_min, domain_max, isovalue, step_size, num_refine_iters=5):
    """
    Fixed-step ray marching with iterative bisection refinement.
    """
    t_min, t_max = intersect_domain_box(origin, direction, domain_min, domain_max)
    if t_max <= t_min:
        return None
        
    t_prev = t_min
    d_prev = sample_volume(origin + t_prev * direction)
    
    t_curr = t_prev + step_size
    
    while t_curr <= t_max:
        d_curr = sample_volume(origin + t_curr * direction)
        
        # Check for sign change (outside to inside)
        if (d_prev < isovalue) and (d_curr >= isovalue):
            t_hit = refine_iso_hit_bisection(
                origin, direction, t_prev, t_curr, d_prev, d_curr, isovalue, num_refine_iters
            )
            p_hit = origin + t_hit * direction
            # Shading is application-specific; return hit point for shading pipeline
            return p_hit 
            
        t_prev = t_curr
        d_prev = d_curr
        t_curr += step_size
        
    return None
```

**Parameters:**
*   `num_iterations` (or `uRefinementIterations`): The number of bisection steps. Typical values range from 4 to 10, with 5 being common [S1, unofficial][S2][S4]. More iterations improve accuracy at the cost of additional scalar field evaluations [S1, unofficial].
*   `isovalue` ($\rho$): The scalar threshold defining the surface [S2][S4].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $f_{far} \approx f_{near}$, the linear interpolation formula divides by zero [G]. The pseudocode handles this by falling back to the midpoint.
*   **Sign Change Assumption:** The method assumes a single root within the interval [S4].
*   **Precision:** Floating-point precision errors in $f_{new}$ comparisons can cause infinite loops if not bounded by iteration count [G]. Using a fixed iteration count avoids this [S2][S4].

## Subtopics

### [Neubauer's Ray-Voxel Intersection Algorithm](975-neubauer-s-ray-voxel-intersection-algorithm.md)
Neubauer's algorithm is a fast, approximate method for finding the intersection of a viewing ray with an iso-surface defined by trilinearly interpolated scalar data within a voxel. It solves the root-finding problem for the implicit function $f(t) = \rho(R(t)) - \rho_{iso}$ by repeatedly applying linear interpolation to narrow down the segment containing the root. It is distinguished from sibling methods by relying solely on iterative linear approximation rather than closed-form algebraic solutions (like Schwarze's Analytic Inversion) or derivative-based root isolation (like Isolation and Iterative Root Finding), trading mathematical exactness for computational speed.

### [Fast Ray-Surface Intersection](994-fast-ray-surface-intersection.md)
Fast Ray-Surface Intersection is a method for approximating the intersection point between a ray and an implicit surface within a single voxel cell, prioritizing computational speed over geometric exactness. It solves the problem of determining the first-hit depth for volume rendering without the high cost of inverting trilinear interpolation. It is distinguished from [Hitpoint Refinement](2712-hitpoint-refinement.md) by its specific application as a primary intersection estimator rather than a post-traversal correction, and from [Bisection Method for Surface Depth Refinement](1033-bisection-method-for-surface-depth-refinement.md) by its fixed single-step or two-step subdivision logic rather than iterative convergence.

### [Secant Method for Surface Depth Refinement](996-secant-method-for-surface-depth-refinement.md)
The Secant Method for Surface Depth Refinement is an iterative root-finding algorithm used to locate the intersection depth $d$ where a scalar field (such as a signed distance function or neural occupancy logit) crosses a threshold along a ray. It uses linear interpolation between two bracketing points to estimate the next probe position.

### [Bisection Method for Surface Depth Refinement](1033-bisection-method-for-surface-depth-refinement.md)
The Bisection Method for Surface Depth Refinement is an iterative root-finding algorithm that determines the exact intersection point of a ray with an implicit surface within a segment known to contain an intersection. It serves as an alternative to the Secant method in ray marching pipelines. The method systematically halves the search interval at each step until the midpoint evaluates to zero.

### [Hitpoint Refinement](2712-hitpoint-refinement.md)
Hitpoint Refinement is an iterative technique to achieve higher quality in detecting surface intersections without reducing rendering speed. It allows for coarser initial sampling steps to increase rendering speed, refining the detected intersection point through a specific heuristic procedure. It sets itself apart from its siblings by using a "half-step back, then check direction" adjustment rather than standard bisection or secant methods, enabling significant speedups when paired with large initial sampling distances.

### Windowed Bisection for Isosurface Refinement
Windowed Bisection for Isosurface Refinement refines the isosurface position along a ray using 4 iterations of bisection with windowing, ensuring correctness across brick boundaries by using `sampleWithIndirection` [S5, unofficial]. It initializes `lo = tLow` and `hi = tHigh`, then loops 4 times to calculate the midpoint `mid = (lo + hi) * 0.5`, position `pos = rayOrigin + rayDir * mid`, and voxel coordinates `voxel = normalizedToVoxel(pos, ...)` [S5, unofficial]. It samples density, normalizes it to [0,1] using `uniforms.floatMin` and `uniforms.floatMax`, then applies windowing: `density = applyWindow(normalizedDensity, windowCenter, windowWidth);` [S5, unofficial]. It updates bounds: if `density >= isoValue`, set `hi = mid`; else `lo = mid`, and returns `(lo + hi) * 0.5` [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ scalar field evaluations per intersection, where $N$ is the number of refinement iterations [S4]. This is more expensive than a single-step detection but cheaper than exact algebraic inversion [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G].
*   **Measured Performance:** A fixed number of 4 iterations is empirically sufficient for high-quality positions in many datasets [S2]. Increasing iterations improves accuracy at the cost of additional evaluations [S1, unofficial].
*   **Strengths:** Provides a more accurate hit position than a single-step midpoint detection [S1, unofficial]. Empirically, a fixed number of iterations yields high-quality positions [S2].
*   **Limitations:** Potential artifacts in complex topologies if the initial step size is too large [S1, unofficial].
*   **When to Use:** When fixed-step ray marching is used and high precision is needed without the cost of analytic inversion [S1, unofficial][S4].
*   **When Not to Use:** When the scalar field is extremely noisy or discontinuous, or when exact geometric precision is required for subsequent physics simulations [G].

## Background
The method originates from real-time volume graphics research, specifically in the context of isosurface rendering [S2][S4]. It is commonly used in GPU-based volume raycasting pipelines where fixed-step ray marching is employed to balance performance and quality [S1, unofficial].

## Sources
[S1] shalu-007-git/isosurface-ray-casting, https://github.com/shalu-007-git/isosurface-ray-casting, fetched 2026-10-26 (unofficial)
[S2] PDF Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S3] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S4] Adding Refined Isosurface Rendering and Shadow Mapping to vtkGPUVolumeRayCastMapper, https://insight-journal.org/pdfs/880.pdf, fetched 2026-10-27
[S5] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
