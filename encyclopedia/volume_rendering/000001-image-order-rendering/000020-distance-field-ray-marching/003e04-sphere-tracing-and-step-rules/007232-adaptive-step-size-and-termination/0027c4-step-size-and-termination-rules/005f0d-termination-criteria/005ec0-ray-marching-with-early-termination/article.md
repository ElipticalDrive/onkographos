# Ray Marching with Early Termination

Also called: Early Termination in Ray Marching, Ray Marching Loop Termination, Ray Marching Termination, SDF Ray Marching Break Conditions, Standard Ray Marching Termination

## Overview
Ray marching with early termination is a control flow strategy applied to the iterative ray marching loop to halt computation once the ray has interacted with the target geometry or exceeded valid bounds [S1, S2, unofficial]. It prevents unnecessary oscillation and infinite loops by enforcing break conditions for surface intersection and maximum distance limits [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), scene function $f(\mathbf{p})$ returning signed distance or density, maximum march distance $t_{max}$, maximum iteration count $N_{max}$, and intersection epsilon $\epsilon$ [G].
*   **Outputs:** Boolean indicating hit status, accumulated color/transmission (if shading is integrated), and final ray parameter $t$ [G].

**Data Structures:**
*   Accumulator variables: `t` (current distance), `T` (transmission factor, initialized to 1.0 for volume rendering), `cumColor` (accumulated color, initialized to 0.0) [G].
*   Loop counter: `bounces` (initialized to 0) [S2, unofficial].

**Numbered Steps:**
1.  Initialize $t = 0.0$, `bounces` = 0, $T = 1.0$, `cumColor` = 0.0 [S2, unofficial][G].
2.  Enter loop while `bounces` < $N_{max}$ and $t < t_{max}$ [S1, S2, unofficial].
3.  Evaluate scene function at current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to get value $v = f(\mathbf{p})$ [G].
4.  **Surface Hit Check:** If $|v| < \epsilon$ (or $v \le 0$ for SDFs), the ray has intersected the surface [S1, unofficial].
5.  **Volume Shading (Optional):** If performing volume rendering, calculate hit opacity from $v$. Update `cumColor` += $T \cdot \text{hitOpacity} \cdot \text{hitColor}$ and $T \leftarrow T \cdot (1.0 - \text{hitOpacity})$ [S2, unofficial].
6.  **Step Advancement:** Calculate step size $\Delta t$. For SDFs, $\Delta t = v$ (often scaled by a relaxation factor). For volumes, $\Delta t$ may be fixed or adaptive [G].
7.  **Safety Clamp:** Ensure $\Delta t \ge \epsilon$ to prevent zero-step oscillation [G].
8.  Advance ray parameter: $t \leftarrow t + \Delta t$ [G].
9.  Increment `bounces` [S2, unofficial].
10. If loop completes without hitting surface, return final state [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_early_term(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon):
    """
    Ray marching loop with early termination for surface intersection and max distance.
    """
    t = 0.0
    bounces = 0
    transmission = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    while bounces < max_steps and t < max_dist:
        p = ray_origin + ray_direction * t
        val = scene_func(p)
        
        if abs(val) < epsilon:
            return True, t, accumulated_color
        
        # Volume shading step (if applicable)
        # Not given in the sources: opacity and color computation.
        # hit_opacity = compute_opacity(val)
        # hit_color = compute_color(p)
        # accumulated_color += transmission * hit_opacity * hit_color
        # transmission *= (1.0 - hit_opacity)
        
        step = val
        if step < epsilon:
            step = epsilon
            
        t += step
        bounces += 1
        
    return False, t, accumulated_color
```

**Parameters:**
*   $\epsilon$: Intersection tolerance, typically 0.0001 [S1, unofficial].
*   $t_{max}$: Maximum march distance, e.g., 2048.0 [S1, unofficial].
*   $N_{max}$: Maximum iteration count, e.g., 8 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Oscillation:** If the step size becomes smaller than $\epsilon$ near the surface, the ray may oscillate. A minimum step size or a stricter epsilon check is required [S1, unofficial].
*   **Infinite Loops:** Without a maximum distance or step count, the loop may run indefinitely if the ray never intersects or escapes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of iterations until termination [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Prevents wasted computation on missed rays or background; avoids infinite loops; simple to implement [G].
*   **Limitations:** Does not handle volumetric transparency accumulation (requires threshold-based termination); SDF-based steps may overshoot if the relaxation factor is not tuned [G].
*   **When to use:** When rendering opaque geometry via SDFs or when a hard bound on ray length is required [G].

## Background
The concept of adding break conditions to ray marching loops was discussed in community forums to address curvature artifacts and performance issues [S1, unofficial]. The technique is standard in sphere tracing and distance-field rendering to ensure convergence [S1, unofficial]. Implementation details, such as using a bounce counter and specific epsilon values, are found in open-source projects like spirulae-splat [S2, unofficial].

## Sources
[S1] How to avoid curvature artifact in raytracer?, https://computergraphics.stackexchange.com/questions/11072/how-to-avoid-curvature-artifact-in-raytracer, fetched 2026-10-27 (unofficial)
[S2] notlasandu/spirulae-splat, https://github.com/notlasandu/spirulae-splat, fetched 2026-10-27 (unofficial)
