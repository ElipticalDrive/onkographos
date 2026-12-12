# Step Size and Termination Rules

Also called: Ray Marching Parameters and Compositing

## Overview
Step Size and Termination Rules define the control logic for the ray marching loop, determining how far a ray advances ($\Delta t$) at each iteration and under what conditions the traversal halts [G]. This family solves the problem of balancing computational efficiency against visual fidelity by preventing infinite loops, skipping empty space, and avoiding artifacts like surface penetration or missed thin features [G]. It is distinct from [Sphere Tracing](1674-sphere-tracing.md) in that it encompasses broader strategies beyond strict SDF lower-bounding, and from [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by allowing dynamic adjustment of $\Delta t$ based on local scene properties [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1.  **Surface Hit:** The ray has intersected the target geometry. For SDFs, this is typically $f(\mathbf{p}) \le \epsilon$ or $|f(\mathbf{p})| < \epsilon$ [G].
2.  **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3.  **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold, or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on the local scene properties [G].
*   **SDF-based:** $\Delta t$ is derived from the SDF value $f(\mathbf{p})$, scaled by a relaxation factor or Lipschitz constant $\lambda$ [G]. For conservative stepping outside the surface ($f(\mathbf{p}) > 0$), $\Delta t$ is clamped to $f(\mathbf{p})$ to prevent overshooting: $\Delta t = \min(\Delta t, f(\mathbf{p}))$ [G].
*   **Volume-based:** $\Delta t$ may be fixed, adaptive based on density gradients, or constrained by minimum/maximum bounds to prevent aliasing or excessive computation [G].
*   **Safety:** Steps must be chosen to ensure the ray does not penetrate the surface or skip over significant volumetric features, often requiring conservative clamping [G].

**Pseudocode Structure:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_loop(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon, min_step=1e-6, max_step=1.0):
    """
    Generic ray marching loop with adaptive step size and termination.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        scene_func (function): A function evaluating the scene (SDF or density) at point p.
        max_dist (float): The maximum distance the ray can travel.
        max_steps (int): The maximum number of iterations allowed.
        epsilon (float): The convergence threshold for hit detection.
        min_step (float): Minimum allowed step size to prevent infinite loops.
        max_step (float): Maximum allowed step size to prevent overshooting.
        
    Returns:
        tuple: (hit: bool, distance: float)
    """
    t = 0.0
    for _ in range(max_steps):
        # Check for escape
        if t > max_dist:
            return False, t
        
        # Calculate current position
        p = ray_origin + ray_direction * t
        
        # Evaluate scene function
        val = scene_func(p)
        
        # Termination: Surface Hit (SDF)
        if val <= epsilon:
            return True, t
        
        # Termination: Early Exit (Volumes) - Method-specific accumulation logic [G]
        # if accumulated_opacity >= threshold: return False, t
            
        # Step Size Calculation
        # Use absolute value for sign-agnostic stepping, but clamp conservatively for SDFs
        step = abs(val)
        step = max(min_step, min(max_step, step))
        
        # Conservative bound: ensure step does not exceed distance to surface when outside
        if val > 0:
            step = min(step, val)
        
        t += step
        
    # Max steps reached
    return False, t
```

## Subtopics

### [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md)
Uses a fixed $\Delta t$ for all steps. Choose when simplicity is prioritized over performance or when the scene features are uniformly larger than the step size.

### [Sphere Tracing](1674-sphere-tracing.md)
Uses the SDF value as a safe lower bound for $\Delta t$. Choose for implicit surface rendering where guaranteed no-overshoot is required.

### [Step Size Optimization](2054-step-size-optimization.md)
Dynamically adjusts $\Delta t$ based on error estimates or gradients. Choose when balancing cost and fidelity in complex volumes or non-Lipschitz fields.

### [Adaptive Minimum Step Size](4553-adaptive-minimum-step-size.md)
Increases the minimum sampling interval based on distance and accumulated density. Choose for large scenes with dense volumes to reduce background sampling cost.

### [Termination Criteria](17794-termination-criteria.md)
Defines specific logic for early exit based on opacity or geometric proximity. Choose when optimizing volume rendering performance.

### Cone Step Mapping
Cone step mapping and relaxed cone step mapping are space-leaping acceleration techniques used in ray marching [S2, unofficial]. They use preprocessing to provide a safety distance that allows the ray to move along the path without intersecting geometry, or without intersecting and then leaving geometry (which could cause misses) [S2, unofficial].

### Conservative Sphere Tracing Step Sizing
A fix for volumetric cloud rendering where sphere tracing takes overly aggressive step sizes, skipping cloud boundaries and leaving circular/scalloped density artifacts [S3, unofficial].
*   **Step:** Clamp the pre-computed 2D organic cell SDF to a conservative maximum of `30000.0 * uWorldScale` [S3, unofficial]. Reduce the sphere tracing step size multiplier from `0.8` to `0.4` [S3, unofficial]. Clamp the empty space skipping step size to a maximum of `2000.0 * worldScale` [S3, unofficial].
*   **Parameter:** SDF Max Clamp: `30000.0 * uWorldScale` [S3, unofficial]. Step Size Multiplier: `0.4` [S3, unofficial]. Step Size Max Clamp: `2000.0 * worldScale` [S3, unofficial].
*   **Pitfall:** In empty regions, uncapped SDF values (up to 1e14) caused bilinear filtering to interpolate extremely large values near cloud edges [S3, unofficial]. An aggressive step multiplier of 0.8 with no upper bound resulted in rays jumping past the actual cloud surface [S3, unofficial].

## Background
Ray marching is a fundamental technique in volume rendering and implicit surface rendering [G]. The specific concepts of "sphere tracing" were popularized by John Hart and used by William Donnelly in the context of per-pixel displacement mapping with distance functions [S2, unofficial]. The need for conservative step sizing in volumetric clouds, particularly regarding SDF clamping and multiplier adjustments, has been addressed in practical implementations to prevent visual artifacts like scalloping [S3, unofficial]. Standard parameters such as step counts (e.g., 256) and alpha termination thresholds (e.g., 0.995) are common in modern volume rendering engines [S1, unofficial].

## Sources
[S1] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
[S2] What is Ray Marching? Is Sphere Tracing the same thing?, https://computergraphics.stackexchange.com/questions/161, fetched 2026-10-29 (unofficial)
[S3] Fix volumetric cloud SDF sphere march step sizing, https://github.com/ricecake/boidsish/pull/659, fetched 2026-10-26 (unofficial)
