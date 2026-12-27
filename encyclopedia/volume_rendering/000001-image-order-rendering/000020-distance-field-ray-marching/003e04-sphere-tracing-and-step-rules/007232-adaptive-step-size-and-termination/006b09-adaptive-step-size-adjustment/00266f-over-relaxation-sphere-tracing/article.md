# Over-relaxation Sphere Tracing

Also called: Over-relaxed sphere tracing, Over-Relaxation Raymarching, Sphere tracing with over-relaxation, Over-relaxation-based sphere tracing, Bálint and Valasek method

## Overview
Over-relaxation sphere tracing accelerates the convergence of standard sphere tracing by stepping further along the ray than the conservative signed distance bound allows, controlled by a relaxation parameter $\omega$ [S1][S4, unofficial]. It reduces the number of signed distance function (SDF) evaluations by 20–40% in typical 3D renders [S5, unofficial]. Unlike standard sphere tracing, which guarantees no surface intersection is missed by stepping exactly the distance value, over-relaxation risks overshooting the surface; it detects this via an overlap test between consecutive unbounding spheres and falls back to standard sphere tracing if an intersection is likely missed [S1][S4, unofficial]. It also incorporates screen-space error metrics to select the best shading point when the ray grazes an object or exceeds iteration limits, preventing artifacts like "aura" or mid-air termination [S1][S4, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, normalized ray direction $\mathbf{d}$, minimum distance $t_{min}$, maximum distance $t_{max}$, SDF function $f(\mathbf{p})$, relaxation parameter $\omega \in [1, 2)$, maximum iterations $MAX\_ITERATIONS$, pixel radius $pixelRadius$ (radius of a pixel at $t=1$), and boolean $forceHit$ [S1][S4, unofficial].
**Outputs:** Intersection distance $t$ along the ray, or $INFINITY$ if no valid intersection is found [S1][S4, unofficial].

**Data Structures:**
The algorithm maintains scalar state variables per ray:
- $t$: Current distance along the ray.
- $previousRadius$: The absolute SDF value from the previous iteration ($|f(\mathbf{p}_{i-1})|$).
- $stepLength$: The distance advanced in the previous iteration (used for overlap testing and fallback backing up).
- $candidate\_t$: The best intersection distance found so far.
- $candidate\_error$: The screen-space error of $candidate\_t$.
- $functionSign$: $+1$ if the ray origin is outside the object ($f(\mathbf{o}) \ge 0$), $-1$ if inside [S1][S4, unofficial].

**Algorithm Steps:**
1. Initialize $t = t_{min}$, $candidate\_t = t_{min}$, $candidate\_error = \infty$, $previousRadius = 0$, $stepLength = 0$ [S1][S4, unofficial].
2. Determine $functionSign$: if $f(\mathbf{o}) < 0$ then $-1$ else $+1$ [S1][S4, unofficial].
3. Loop for $i$ from $0$ to $MAX\_ITERATIONS - 1$:
    a. Evaluate current signed distance: $signedRadius = functionSign \cdot f(\mathbf{o} + t \cdot \mathbf{d})$ [S1][S4, unofficial].
    b. Compute absolute radius: $radius = |signedRadius|$ [S1][S4, unofficial].
    c. Check for Over-Relaxation Failure (SOR Fail): If $\omega > 1$ AND $(radius + previousRadius) < stepLength$, then an intersection may have been missed [S1][S4, unofficial].
        i. If SOR Fail:
            - Back up by the over-relaxed amount: $stepLength = stepLength \cdot (1 - \omega)$ [S1][S4, unofficial].
            - Disable over-relaxation: $\omega = 1$ [S1][S4, unofficial].
        ii. If No SOR Fail:
            - Calculate step: $stepLength = signedRadius \cdot \omega$ [S1][S4, unofficial].
            - Update previous radius: $previousRadius = radius$ [S1][S4, unofficial].
            - Calculate screen-space error: $error = radius / t$ [S1][S4, unofficial].
            - Update best candidate: If $!SORFail$ AND $error < candidate\_error$, set $candidate\_t = t$ and $candidate\_error = error$ [S1][S4, unofficial].
            - Check termination: If $error < pixelRadius$ OR $t > t_{max}$, break loop [S1][S4, unofficial].
    d. Advance ray: $t = t + stepLength$ [S1][S4, unofficial].
4. Post-loop check: If $(t > t_{max}$ OR $candidate\_error > pixelRadius)$ AND $forceHit$ is false, return $INFINITY$ [S1][S4, unofficial].
5. Return $candidate\_t$ [S1][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def over_relaxation_sphere_tracing(o, d, t_min, t_max, f, omega, max_iterations, pixel_radius, force_hit):
    t = t_min
    candidate_error = float('inf')
    candidate_t = t_min
    previous_radius = 0.0
    step_length = 0.0
    
    # Determine if ray starts inside or outside
    function_sign = -1.0 if f(o) < 0 else 1.0
        
    for i in range(max_iterations):
        # Evaluate SDF at current position
        current_pos = o + t * d
        signed_radius = function_sign * f(current_pos)
        radius = abs(signed_radius)
        
        # Check for overshoot (SOR failure)
        # Condition: sum of current and previous radii is less than the step just taken
        sor_fail = (omega > 1.0) and ((radius + previous_radius) < step_length)
        
        if sor_fail:
            # Back up by the over-relaxed amount to avoid missing the surface
            step_length = step_length * (1.0 - omega)
            omega = 1.0
        else:
            # Standard over-relaxed step
            step_length = signed_radius * omega
            previous_radius = radius
            
            # Screen-space error metric
            error = radius / t if t > 0.0 else float('inf')
            
            # Track best candidate only if no failure occurred
            if error < candidate_error:
                candidate_t = t
                candidate_error = error
                
                # Early termination if sub-pixel accuracy reached or max distance exceeded
                if error < pixel_radius or t > t_max:
                    break
        
        # Advance ray (or back up if sor_fail was true)
        t = t + step_length
        
    # Final validation
    if (t > t_max or candidate_error > pixel_radius) and not force_hit:
        return float('inf')
        
    return candidate_t
```

**Parameters:**
- $\omega$: Relaxation parameter. Range $[1, 2)$ [S1][S3, S4, unofficial]. Typical value $\approx 1.2$ provides best performance/quality balance; values up to $1.6$ are used in some implementations [S1][S5, unofficial]. Larger $\omega$ causes earlier premature fallback to standard sphere tracing [S1][S4, unofficial].
- $MAX\_ITERATIONS$: Typical value 80 in test scenes [S1][S4, unofficial].
- $pixelRadius$: Radius of a pixel at $t=1$. Used as threshold for sub-pixel accuracy [S1][S4, unofficial].

**Edge Cases and Pitfalls:**
- **Overshooting:** If $\omega > 1$, the step exceeds the Lipschitz bound. The overlap test $(radius + previousRadius) < stepLength$ detects if the unbounding spheres of consecutive steps are disjoint, indicating a potential missed intersection [S1][S4, unofficial].
- **Non-Lipschitz SDFs:** Numeric or user-defined distance estimators (e.g., User Bulb) may violate the Lipschitz condition, making the overlap test unreliable [S5, unofficial].
- **Grazing Rays:** When a ray grazes an object, standard sphere tracing may terminate in mid-air [S1][S4, unofficial]. The screen-space error metric selects the point with the smallest unbounding sphere radius, avoiding "aura" artifacts [S1][S4, unofficial].
- **Branching Divergence:** Implementing a check to verify if the fallback position's unbounding sphere overlaps with the current position's sphere (to guarantee no surface was passed) requires additional branching and state handling, which can diminish GPU performance due to thread divergence [S1][S4, unofficial].

## Subtopics

### [Binary Sphere Tracing](10174-binary-sphere-tracing.md)
A variant for conformally transformed Kernel-Reflection Sequences (KRSs) that uses binary intersection tests with spheres instead of distance functions. It acts as a numerical root-finding method, advancing by the full diameter of confirmed unbounding spheres or reducing probe radius.

### [Accelerating Sphere Tracing](13706-accelerating-sphere-tracing.md)
Predicts the next step distance by assuming the surface is locally planar, using historical SDF values to infer the next radius. It allows larger steps than over-relaxation and reduces overshoot corrections.

## Operating characteristics
**Time and Memory Complexity:**
- Reduces the number of SDF evaluations (DE calls) by 20–40% compared to standard sphere tracing [S5, unofficial].
- Memory overhead is minimal, requiring only a few scalar variables per ray ($t$, $previousRadius$, $stepLength$, $candidate\_t$, $candidate\_error$) [S1][S4, unofficial].

**Measured Performance:**
- City scene (1280x720, NVIDIA GTX Titan): 16.829 ms (59.421 Hz) with over-relaxation vs 20.409 ms (48.998 Hz) without [S1][S4, unofficial].
- Jewel scene (1280x720, NVIDIA GTX Titan): 2.978 ms (335.744 Hz) with over-relaxation vs 3.472 ms (288.018 Hz) without [S1][S4, unofficial].
- Path tracing integration (10 bounces): 101.934 ms (9.8 Hz) vs 118.302 ms (8.453 Hz) [S4, unofficial].

**Strengths and Limitations:**
- **Strengths:** Significant speedup on smooth surfaces; reduces iteration count; screen-space error handling improves visual quality on grazing rays [S1][S4, S5, unofficial].
- **Limitations:** Requires careful tuning of $\omega$; non-Lipschitz SDFs may break the overlap test; additional branching for safety checks can hurt GPU performance [S1][S4, S5, unofficial].
- **When to use:** Use when accelerating convergence on smooth surfaces is desired and $\omega$ can be tuned safely [S1][S4, unofficial].
- **When not to use:** With non-smooth or numeric SDFs where the overlap test is unreliable, or when strict geometric correctness without fallback is required [S5, unofficial].

## Background
The method was introduced by Keinert et al. in 2014 in the paper "Enhanced Sphere Tracing" [S1][S5, unofficial]. It builds on the principle of over-relaxation from numerical analysis, applying it to the sphere tracing algorithm to accelerate convergence [S1]. The technique was integrated into the authors' own ray marching toolkit implementation [S4, unofficial].

## Sources
[S1] Enhanced Sphere Tracing, https://doi.org/10.2312/stag.20141233, fetched 2026-10-26
[S2] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S3] 要約EnhancedSphereTracing～より良いレイマーチングに向けて～, https://qiita.com/Hirai0827/items/eddcb73a1976c3088b88, fetched 2026-10-26 (unofficial)
[S4] Enhanced Sphere Tracing, https://kev.town/raymarching-toolkit/media/enhanced_sphere_tracing.pdf, fetched 2026-10-27 (unofficial)
[S5] Over-relaxed sphere tracing for the DE raymarchers (3D: ~20–40% fewer steps), https://github.com/AloneButUnsober/FracturingFog/issues/1335, fetched 2026-10-27 (unofficial)
[S6] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S7] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
