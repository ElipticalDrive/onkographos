# Step Size Optimization
## Overview
Step Size Optimization encompasses techniques that dynamically determine the distance $\Delta t$ to advance a ray during volume rendering or implicit surface marching, replacing fixed-step methods to balance computational cost and visual fidelity [G]. It solves the inefficiency of uniform sampling in empty space and the aliasing/penetration artifacts of steps that are too large for local geometry [G]. Unlike [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md), which uses a uniform $\Delta t$, this family adapts the step length based on local scene properties such as Signed Distance Field (SDF) values, density gradients, or geometric gaps [G]. It differs from [Sphere Tracing](1674-sphere-tracing.md) in that while sphere tracing strictly uses the SDF value as a lower bound for the step (often with a relaxation factor), step size optimization includes broader strategies like error estimation, gap limiting, and integration-based adaptive stepping that may not rely solely on the geometric distance bound [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1. **Surface Hit:** The ray has intersected the target geometry [G]. For SDFs, this is typically $|f(\mathbf{p})| < \epsilon$ or $f(\mathbf{p}) \le 0$ [G]. For volumes, this may be a density threshold or opacity accumulation [G].
2. **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3. **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold (e.g., $1 - \epsilon$), or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on the local scene properties:
* **SDF-based:** $\Delta t$ is derived from the SDF value $f(\mathbf{p})$, scaled by a relaxation factor or Lipschitz constant $\lambda$ [G].
* **Volume-based:** $\Delta t$ may be fixed or adaptive based on distance or time parameter $t$, e.g., `float dt = max(0.05, 0.02 * t)` [S2].
* **Safety:** Steps must be chosen to ensure the ray does not penetrate the surface or skip over significant volumetric features, often requiring conservative clamping [G].

**Pseudocode Structure:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march_loop(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon, min_step=1e-6, max_step=1.0, step_ratio=1.0):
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
        step_ratio (float): Multiplier for the raw step value.
        
    Returns:
        tuple: (hit: bool, distance: float, alpha_acc: float)
    """
    t = 0.0
    alpha_acc = 0.0
    for _ in range(max_steps):
        # Check for escape
        if t >= max_dist:
            return False, t, alpha_acc
        
        # Calculate current position
        p = ray_origin + ray_direction * t
        
        # Evaluate scene function
        val = scene_func(p)
        
        # Termination: Surface Hit (SDF)
        if abs(val) <= epsilon:
            return True, t, alpha_acc
        
        # Termination: Early Exit (Volumes)
        if alpha_acc >= 1.0 - epsilon:
            return False, t, alpha_acc
            
        # Step Size Calculation
        step = abs(val) * step_ratio
        step = max(min_step, min(max_step, step))
        
        # Conservative bound: ensure step does not exceed distance to surface when outside
        if val > 0:
            step = min(step, val)
        
        t += step
        
    # Max steps reached
    return False, t, alpha_acc
```

## Subtopics

### [Safe Raymarching Step Size](1462-safe-raymarching-step-size.md)
Uses the local SDF value as an upper bound for the step size, scaled by a ratio, to prevent surface penetration. It is distinguished from other adaptive methods by relying on the geometric distance field value itself as the primary driver of step size, rather than error estimates or density gradients alone. Chosen when geometric safety is paramount and a valid SDF is available.

### [Compute Minimal Sample Distance Per Pixel](2684-compute-minimal-sample-distance-per-pixel.md)
Calculates the minimal sample distance by projecting each dataset cell axis onto the viewport, accounting for camera and volume transforms. It differs from standard distance-field ray marching by explicitly evaluating the angular span of a voxel's extent from the camera center to determine sampling density. Chosen for volume rendering to ensure consistent voxel coverage and prevent gaps or overlaps in oblique views.

### [Error Estimate](2768-error-estimate.md)
Calculates a relative error metric for adaptive stepping by normalizing a derivative or error vector against the local field magnitude. It contrasts with methods that rely on absolute field values or fixed Lipschitz constants. Chosen when high precision is required in regions of high field variation, avoiding unnecessarily small steps in high-magnitude regions.

### [Gap-Limited Ray Marching](4412-gap-limited-ray-marching.md)
Bounds the step size by half the vertical gap to the surface for heightfield terrain rendering. Unlike standard sphere tracing which relies on a global Lipschitz constant, this method prevents ray stalling and surface overshooting on non-distance fields. Chosen for terrain rendering to ensure the ray never penetrates ridgelines while allowing larger steps in open space.

### [Adaptive Volume Rendering Integration](9817-adaptive-volume-rendering-integration.md)
An iterative numerical method that evaluates the Volume Rendering Integral using adaptive step sizes for both the inner (transparency) and outer (color) integrals. It solves the recursion depth and re-computation issues inherent in standard recursive adaptive methods, making it suitable for GPU implementation. Chosen for high-fidelity volume rendering where accuracy of the integrated color/opacity is critical.

### [Adaptive Step Size Control](9843-adaptive-step-size-control.md)
Dynamically adjusts the ray marching interval $\Delta t$ during volume rendering or ray tracing to balance computational cost against visual fidelity. This family is distinct from its siblings, which focus on specific constraints like geometric safety, resolution limits, or integration accuracy. Chosen as a general-purpose adaptive strategy for complex volumetric data.

### Convexity Enhancement
Convexity Enhancement leverages the geometric property of convex sets to increase step size and accelerate convergence in sphere tracing [S1]. For a convex set $A$ defined by a signed distance function $d(\mathbf{p})$, the line segment from the current point $\mathbf{p}$ to the intersection of the ray with the tangent plane at $\mathbf{p}$ does not intersect the surface except possibly at the endpoint [S1]. The step is calculated as:
$$ \mathbf{p}_{next} = \text{lerp}(\mathbf{p}, \mathbf{p} + d(\mathbf{p}) \frac{\mathbf{n}(\mathbf{p})}{\|\mathbf{n}(\mathbf{p})\|}) = \mathbf{p} + d(\mathbf{p}) \mathbf{v} $$
where $\mathbf{n}(\mathbf{p})$ is the gradient (normal) and $\mathbf{v}$ is the normalized direction towards the tangent plane intersection [S1]. If $d(\mathbf{p}) < 0$, the ray has passed the object and does not intersect it, allowing for early termination (Corollary 4.1) [S1]. This method causes sphere tracing to converge quadratically, similar to Newton's method, rather than linearly [S1]. In benchmarks, it reduced execution time for a single sphere from 100% to 69% and for the Zeno logo from 100% to 73% [S1]. A pitfall is that rays parallel to a horizon line (e.g., a ground plane) would otherwise step indefinitely; Corollary 4.1 avoids this by detecting when the ray has stepped beyond the object [S1].

### FBM Performance Optimization
Fractal Brownian Motion (FBM) performance optimization involves reducing the computational cost of noise evaluation during ray marching [S2]. Key techniques include:
1. **Reducing Octave Count:** Use fewer octaves for distant objects based on distance $t$ or time, e.g., `int oct = 5 - int(log2(1.0 + t * 0.5))` [S2].
2. **Multi-level LOD:** Assign different octave counts to different resolutions (e.g., 3, 9, 16 octaves) [S2].
3. **Texture Sampling:** Use texture sampling instead of mathematical hash functions for noise generation to leverage hardware acceleration [S2].
4. **Loop Unrolling:** Manually unroll small loops and slightly vary lacunarity to improve instruction pipelining [S2].
5. **Adaptive Step Size:** Use distance-based adaptive stepping, e.g., `float dt = max(0.05, 0.02 * t)` [S2].
6. **Directional Derivative:** Compute normals using a directional derivative instead of a full gradient, reducing sample count from 3 to 1 [S2].
7. **Early Termination:** Break the FBM summation loop if the accumulated amplitude exceeds a threshold (e.g., 0.99) [S2].

## Background
Step size optimization evolved from the limitations of fixed-step ray marching, which either wasted samples in empty space or missed details with large steps [G]. Convexity enhancements were introduced to accelerate convergence for convex primitives, providing quadratic convergence rates [S1]. FBM optimizations address the high cost of procedural noise in ray marching, particularly for terrain and ocean rendering [S2]. Adaptive integration methods for volume rendering further refined step control by treating the rendering equation as a numerical integration problem [G].

## Sources
[S1] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S2] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
