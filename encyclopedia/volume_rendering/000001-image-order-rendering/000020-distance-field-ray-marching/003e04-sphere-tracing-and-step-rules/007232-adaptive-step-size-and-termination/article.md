# Adaptive Step Size and Termination

Also called: Adaptive Ray Marching, Adaptive Step Rules

## Overview
This family defines the control flow logic for ray-marching loops, determining how far a ray advances per iteration ($\Delta t$) and when the loop halts [G]. It sets itself apart from specific implementations like [Sphere Tracing](9643-sphere-tracing-and-step-rules.md) or [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by providing a general framework for adaptive stepping, early termination, and safety constraints applicable to both Signed Distance Fields (SDFs) and volumetric density fields [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1.  **Surface Hit:** The ray has intersected the target geometry. For SDFs, this is typically $|f(\mathbf{p})| < \epsilon$ or $f(\mathbf{p}) \le 0$ [G].
2.  **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3.  **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold, or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on the local scene properties [G].
*   **SDF-based:** $\Delta t$ is often derived from the SDF value $f(\mathbf{p})$, potentially scaled by a relaxation factor or Lipschitz constant $\lambda$ [G].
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
        
        # Termination: Surface Hit
        if abs(val) < epsilon:
            return True, t
        
        # Termination: Early Exit (Volumes) - Method-specific accumulation logic [G]
        # if accumulated_opacity >= threshold: return False, t
            
        # Step Size Calculation
        step = abs(val)
        
        # Safety Clamp
        step = max(min_step, min(max_step, step))
        
        t += step
        
    # Max steps reached
    return False, t
```

## Subtopics

### [Step Size and Termination Rules](4132-step-size-and-termination-rules.md)
Defines the control flow logic for ray-marching loops, determining step advancement and termination conditions. It sets itself apart by providing the general framework for adaptive stepping and safety constraints applicable to both SDFs and volumetric density fields. Choose it when implementing a generic marching loop without specific geometric or adaptive adjustments.

### [Adaptive Step Size Adjustment](20769-adaptive-step-size-adjustment.md)
Dynamically modifies the step length during traversal based on local geometry or screen-space error metrics. It sets itself apart by focusing on dynamic adjustment logic and overshoot detection rather than static thresholds. Choose it when rendering complex implicit surfaces where step size variance is high.

### [Step Size and Tracing Geometry](20976-step-size-and-tracing-geometry.md)
Defines how a ray advances through a volume or implicit field based on geometric interpretation. It sets itself apart by focusing on geometric bounding and aperture expansion (e.g., Cone Tracing) or ODE integration. Choose it when rendering requires geometric occlusion culling or non-Euclidean space traversal.

### Edge-based Speed Function
#### definition
- [S1] A speed function $F$ for the Fast Marching method that varies between [0, 1] and depends on image gradient magnitude and intensity.
#### step
- [S1] Pre-process datasets with edge-preserving denoising using curvature flow method with time-step $t_{cf} = 0.1$ and iterations $n_{cf} = 10$.
- [S1] Suppress artificial boundaries caused by contrast agent structures using a global intensity threshold $t_c \approx 125$.
- [S1] In cases with thin pericardium and pleura, reinsert the sternum using an intensity-based region growing operation seeded anywhere in the sternum to prevent contour leakage.
#### formula
- [S1] $F(I(\mathbf{x})) = \begin{cases} SIG(\operatorname{RGM}(I(\mathbf{x}))); & I(\mathbf{x}) > t_l \\ 0; & \text{otherwise} \end{cases}$ where $t_l$ is a global threshold.
- [S1] $RGM(I(\mathbf{x})) = \left\| \nabla (G(\mathbf{x}, \sigma_g) * I(\mathbf{x})) \right\|$ where RGM is the gradient magnitude computed using recursive filters approximating convolution with the first derivative of a Gaussian.
- [S1] $SIG(I(\mathbf{x})) = \left[ 1 + \exp\left( \frac{-I(\mathbf{x}) - \beta}{\alpha} \right) \right]^{-1}$ where SIG is the non-linear monotonic sigmoid mapping function.

## Background
Adaptive stepping in ray marching optimizes the computational cost of evaluating implicit surfaces and volumetric data by adjusting step lengths to local geometry [G]. While standard sphere tracing uses a fixed conservative step based on the SDF value, adaptive methods allow larger steps in empty space or smoother regions, and smaller steps near complex geometry [G]. The specific "Edge-based Speed Function" described in the minor variants originates from medical imaging applications, specifically for tagged volume rendering of the heart, where accurate contour propagation is critical [S1].

## Sources
[S1] Tagged Volume Rendering of the Heart, https://doi.org/10.1007/978-3-540-75757-3_24, fetched 2026-10-26
