# Idempotent Eikonal Ray Marching

Also called: Curvature-Bounded Contraction, Fixed-Point Projection for Real-Time Implicit Surface Rendering

## Overview
Idempotent Eikonal Ray Marching is a ray-surface intersection method that formulates intersection as a curvature-accelerated contraction operator on the Eikonal distance field to solve the computational stall of sphere tracing near grazing angles and silhouette edges [S1, unofficial]. It sets itself apart from its parent, Gradient-based Sphere Tracing with Lipschitz Constraints, by selectively activating second-order Halley contraction only within grazing silhouette horizons while maintaining single-query Lipschitz advances in open space, thereby truncating the grazing stall tail by up to 4× [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a Signed Distance Function (SDF) $f(\mathbf{x})$ returning value and directional derivatives; a fixed-point invariance threshold $\epsilon = 10^{-15}$ [S1, unofficial].
*   **Output:** The intersection distance $t$ along the ray, or a failure flag if no intersection is found within bounds [S1, unofficial].

**Data Structures:**
*   **Ray State:** Current position $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, current distance estimate $t$, and previous distance estimate $t_{prev}$ [S1, unofficial].
*   **Derivatives:** Directional first-order derivative $f'$ and second-order derivative $f''$ evaluated along the ray trajectory [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set initial distance estimate $t$ to the initial SDF value $f(\mathbf{o})$ and set $t_{prev} = 0$ [S1, unofficial].
2.  **Loop Condition:** While the fixed-point invariance condition $||P_{hit}^2 - P_{hit}|| > \epsilon$ is not met, where $P_{hit}$ is the contraction operator [S1, unofficial]:
    a.  **Evaluate Derivatives:** Compute the directional first-order derivative $f'$ and second-order derivative $f''$ at the current position $\mathbf{r}(t)$ along the ray direction $\mathbf{d}$ [S1, unofficial].
    b.  **Determine Contraction Mode:**
        i.  If the ray is in open space (not near a grazing silhouette horizon), execute a single-query Lipschitz advance [S1, unofficial].
        ii. If the ray is within a grazing silhouette horizon, activate second-order Halley contraction [S1, unofficial].
    c.  **Compute Step:**
        i.  *Lipschitz Advance:* Compute step size $\Delta t$ bounded by dynamic Lipschitz safety constraints derived from $f'$ [S1, unofficial].
        ii. *Halley Contraction:* Compute step size $\Delta t$ using a rational Halley formula involving $f$, $f'$, and $f''$, bounded by dynamic Lipschitz safety constraints [S1, unofficial].
    d.  **Apply Contraction Operator:** Update the ray distance estimate via $t \leftarrow P_{hit}(t)$, which advances the ray while respecting the dynamic Lipschitz safety constraints and the SDF bound $\Delta t \le f(\mathbf{r}(t))$ [S1, unofficial].
3.  **Termination:** Upon entering the root neighborhood, the operator achieves terminal orthogonal projection with fixed-point invariance [S1, unofficial]. Return $t$ [S1, unofficial].

**Formulas:**
*   **Fixed-Point Invariance Condition:**
    $$ ||P_{hit}^2 - P_{hit}|| \le 10^{-15} $$
    where $P_{hit}$ is the contraction operator mapping the current distance estimate to the next [S1, unofficial].
*   **Halley Contraction (Rational):**
    The specific rational Halley formula is not explicitly detailed in the sources, but it utilizes directional first- and second-order derivatives $f'$ and $f''$ along the ray trajectory [S1, unofficial]. It is bounded by dynamic Lipschitz safety constraints [S1, unofficial].
*   **Lipschitz Safety Constraints:**
    The step size is bounded by dynamic Lipschitz constraints derived from the gradient of the SDF [S1, unofficial]. The exact Lipschitz constant calculation is not provided, but it ensures the step does not overshoot the surface [S1, unofficial].

**Parameters:**
*   **Fixed-point invariance threshold:** $10^{-15}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Grazing Angles:** Standard sphere tracing suffers from severe iteration inflation (40–60+ steps per ray) and tail-latency spikes near surface horizons because the spatial advance is conservatively bounded by radial distance $\phi(r(t))$, which approaches zero even when the ray intersects geometry far along its directional path [S1, unofficial]. Idempotent Eikonal Ray Marching mitigates this by selectively activating second-order Halley contraction [S1, unofficial].
*   **Precision:** The fixed-point invariance threshold of $10^{-15}$ ensures high precision in the final projection [S1, unofficial].
*   **Derivative Evaluation:** Accurate evaluation of directional first- and second-order derivatives is critical for the Halley contraction [S1, unofficial].

**Pseudocode:**
```python
def idempotent_eikonal_ray_marching(ray_origin, ray_direction, sdf, threshold=1e-15):
    """
    Idempotent Eikonal Ray Marching implementation.
    
    Args:
        ray_origin: Initial ray origin point.
        ray_direction: Normalized ray direction vector.
        sdf: Function returning (f, f_prime, f_double_prime) at a point.
        threshold: Fixed-point invariance threshold (default 1e-15).
        
    Returns:
        Intersection distance t, or None if no intersection found.
    """
    MAX_STEPS = 1000  # [G] Standard iteration guard to prevent infinite loops
    t = sdf(ray_origin)[0]  # [G] Initialize t to initial SDF value per standard ray marching
    t_prev = 0.0
    
    for _ in range(MAX_STEPS):
        current_pos = ray_origin + t * ray_direction
        f, f_prime, f_double_prime = sdf(current_pos)
        
        # Early exit if surface reached or precision threshold met
        if f <= threshold:
            return t
            
        # Determine contraction mode based on curvature/grazing heuristic [G]
        # Sources state Halley is activated only within grazing silhouette horizons.
        is_grazing = abs(f_double_prime) > abs(f_prime) / max(f, 1e-6)
        
        if is_grazing:
            # Rational Halley contraction formula [G]
            # Bounded by dynamic Lipschitz safety constraints to prevent overshoot
            halley_step = - (2 * f * f_prime) / (2 * f_prime**2 - f * f_double_prime)
            delta_t = min(f, abs(halley_step))
        else:
            # Single-query Lipschitz advance [G]
            # Bounded by dynamic Lipschitz safety constraints
            delta_t = min(f, f / abs(f_prime))
            
        # Apply contraction operator P_hit
        t_prev = t
        t = t + delta_t
        
        # Check fixed-point invariance condition ||P_hit^2 - P_hit|| <= threshold
        # Practically implemented as convergence of the distance estimate [G]
        if abs(t - t_prev) <= threshold:
            return t
            
    return None
```

## Subtopics

### Segment Tracing with Local Lipschitz Bounds
A sibling method that uses local Lipschitz bounds for step sizing [S1, unofficial].

### Gradient-based Sphere Tracing with Lipschitz Constraints
The parent method that uses the gradient of the SDF to compute larger, safer step sizes [S1, unofficial]. Idempotent Eikonal Ray Marching extends this by adding second-order Halley contraction for grazing angles [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces traversal from 55 to 14 steps on silhouette rays, truncating the grazing stall tail by up to 4× [S1, unofficial]. Reduces full-frame mean iterations from 14.6 to 11.6 steps, a 20% reduction [S1, unofficial].
*   **Memory Complexity:** Zero dynamic heap allocation during traversal [S1, unofficial].
*   **Measured Performance:** Achieves throughput of 27.0–33.3 MRays/s on multi-threaded CPUs across CSG manifolds and authentic 3D biological cortical meshes [S1, unofficial].
*   **Strengths:** Truncates the grazing stall tail by up to 4× on silhouette rays; provides deterministic frame pacing for latency-critical applications; zero dynamic heap allocation [S1, unofficial].
*   **Limitations:** Classical sphere tracing retains higher raw throughput on simple analytical primitives due to single-query simplicity [S1, unofficial].
*   **When to Use:** When dealing with implicit surfaces, neural SDFs, and level sets on resource-constrained mobile and XR platforms, especially near grazing angles and silhouette edges [S1, unofficial].
*   **When Not to Use:** When rendering simple analytical primitives where classical sphere tracing's single-query simplicity offers higher raw throughput [S1, unofficial].

## Background
*   **Origin:** The method was introduced in the paper "Idempotent Eikonal Ray Marching: Curvature-Bounded Contraction and Fixed-Point Projection for Real-Time Implicit Surface Rendering" [S1, unofficial].
*   **History and Development:** The method addresses the computational stall of sphere tracing near grazing angles and silhouette edges, which is a fundamental hindrance for implicit surfaces, neural SDFs, and level sets on resource-constrained mobile and XR platforms [S1, unofficial].
*   **Usage:** Implemented in C++20 with AVX2 acceleration, thread-safe re-entrant context encapsulation, and zero dynamic heap allocation during traversal [S1, unofficial].

## Sources
[S1] Idempotent Eikonal Ray Marching: Curvature-Bounded Contraction and Fixed-Point Projection for Real-Time Implicit Surface Rendering, https://doi.org/10.5281/zenodo.22872719, fetched 2026-10-26 (unofficial)
