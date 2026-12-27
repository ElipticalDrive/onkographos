# Termination Criteria


## Overview
Termination criteria define the conditions under which a ray marching loop halts, ensuring the ray either intersects the target geometry, escapes the scene bounds, or stops due to computational limits [G]. This family distinguishes itself from sibling methods like [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by introducing logic to break the loop early based on geometric proximity or accumulated volumetric opacity, rather than relying solely on fixed iteration counts [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1. **Surface Hit:** The ray has intersected the target geometry [G]. For SDFs, this is typically $|f(\mathbf{p})| < \epsilon$ or $f(\mathbf{p}) \le 0$ [G]. For volumes, early termination often relies on an accumulated opacity threshold (e.g., $\alpha_{acc} \ge 0.995$) .
2. **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3. **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold, or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on the local scene properties [G].
* **SDF-based:** $\Delta t$ is often derived from the SDF value $f(\mathbf{p})$, potentially scaled by a relaxation factor or Lipschitz constant $\lambda$ [G].
* **Volume-based:** $\Delta t$ may be fixed, adaptive based on density gradients, or constrained by minimum/maximum bounds to prevent aliasing or excessive computation [G].
* **Safety:** Steps must be chosen to ensure the ray does not penetrate the surface or skip over significant volumetric features, often requiring conservative clamping [G].

**Pseudocode Structure:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_loop(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon, min_step=1e-6, max_step=1.0):
    """
    Generic ray marching loop with adaptive step size and termination.
    """
    t = 0.0
    for i in range(max_steps):
        if t > max_dist:
            return False, t
        
        p = ray_origin + ray_direction * t
        val = scene_func(p)
        
        # Termination: Surface Hit (SDF)
        if abs(val) < epsilon:
            return True, t
            
        # Termination: Early Exit (Volume specific) - Not given in the sources.
        # if is_early_exit(val, t):
        #     return False, t
            
        # Step Size Calculation
        step = abs(val)
        # Safety Clamp
        step = max(min_step, min(max_step, step))
        
        t += step
        
    return False, t
```

## Subtopics

### [Sphere Tracing Termination and Clipping](2635-sphere-tracing-termination-and-clipping.md)
Sphere Tracing Termination and Clipping defines the conditions under which a ray-marching loop evaluating a Signed Distance Field (SDF) or similar scene function must halt, ensuring the ray either hits a surface, escapes the scene, or stops due to computational limits. It distinguishes itself from sibling methods like [Early Ray Marching Termination (Threshold)](13009-early-ray-marching-termination-threshold.md) by focusing on geometric proximity ($d < \delta$) and oscillation detection rather than accumulated opacity or density thresholds. It builds on [Termination Criteria](17794-termination-criteria.md) by providing specific, robust stopping rules for distance-field traversal [G].

### [Early Ray Marching Termination (Threshold)](13009-early-ray-marching-termination-threshold.md)
Early Ray Marching Termination (Threshold) is an optimization for volume rendering that stops ray traversal when the accumulated transmission falls below a predefined small value, as subsequent samples contribute negligibly to the final pixel color. It differs from [Sphere Tracing Termination and Clipping](2635-sphere-tracing-termination-and-clipping.md) by targeting volumetric opacity rather than geometric surface proximity, and from [Ray Marching with Early Termination](17724-ray-marching-with-early-termination.md) by relying strictly on a scalar transmission threshold rather than complex statistical methods like Russian Roulette.

### [Ray Marching with Early Termination](17724-ray-marching-with-early-termination.md)
Ray marching with early termination is a control flow strategy applied to the iterative ray marching loop to halt computation once the ray has interacted with the target geometry or exceeded valid bounds. It prevents unnecessary oscillation and infinite loops by enforcing break conditions for surface intersection and maximum distance limits.

## Background
The concept of early termination in ray marching originated with the need to optimize rendering performance for complex scenes [G]. Sphere tracing, introduced by John C. Hart in 1996, established the foundation for distance-field based termination using the SDF value as a safe lower bound for step size [G]. Early volume rendering techniques adopted similar logic, using opacity thresholds to skip empty space [G]. The specific oscillation detection mechanisms and far-plane clipping strategies detailed in modern implementations are refinements of these early principles to handle noisy SDFs and bounded scenes [G].

