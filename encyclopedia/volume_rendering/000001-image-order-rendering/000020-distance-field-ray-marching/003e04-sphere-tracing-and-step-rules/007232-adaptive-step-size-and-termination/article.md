# Adaptive Step Size and Termination


## Overview
Adaptive Step Size and Termination defines the control logic for the ray marching loop, determining how far a ray advances ($\Delta t$) at each iteration and under what conditions the traversal halts [G]. This family solves the problem of balancing computational efficiency against visual fidelity by preventing infinite loops, skipping empty space, and avoiding artifacts like surface penetration or missed thin features [G]. It is distinct from [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md) in that it encompasses broader strategies beyond strict SDF lower-bounding, and from [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by allowing dynamic adjustment of $\Delta t$ based on local scene properties [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1. **Surface Hit:** The ray has intersected the target geometry [G]. For SDFs, this is typically $f(\mathbf{p}) \le \epsilon$ or $|f(\mathbf{p})| < \epsilon$ [G].
2. **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3. **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold, or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on the local scene properties [G].
* **SDF-based:** $\Delta t$ is derived from the SDF value $f(\mathbf{p})$, scaled by a relaxation factor or Lipschitz constant $\lambda$ [G]. For conservative stepping outside the surface ($f(\mathbf{p}) > 0$), $\Delta t$ is clamped to $f(\mathbf{p})$ to prevent overshooting: $\Delta t = \min(\Delta t, f(\mathbf{p}))$ [G].
* **Volume-based:** $\Delta t$ may be fixed, adaptive based on density gradients, or constrained by minimum/maximum bounds to prevent aliasing or excessive computation [G].
* **Safety:** Steps must be chosen to ensure the ray does not penetrate the surface or skip over significant volumetric features, often requiring conservative clamping [G].

**Pseudocode Structure:**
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
        if t > max_dist:
            return False, t
        p = ray_origin + ray_direction * t
        val = scene_func(p)
        if abs(val) < epsilon:
            return True, t
        step = abs(val)
        step = max(min_step, min(max_step, step))
        if val > 0:
            step = min(step, val)
        t += step
    return False, t
```

## Subtopics

### [Step Size and Termination Rules](4132-step-size-and-termination-rules.md)
Step Size and Termination Rules defines the control logic for the ray marching loop, determining step advancement ($\Delta t$) and halt conditions [G]. It is distinct from [Sphere Tracing and Step Rules](9643-sphere-tracing-and-step-rules.md) by encompassing broader strategies beyond strict SDF lower-bounding, and from [Standard Constant Step Ray Marching](1080-standard-constant-step-ray-marching.md) by allowing dynamic adjustment of $\Delta t$ based on local scene properties [G]. Choose it when balancing computational efficiency against visual fidelity is required to prevent infinite loops, skip empty space, and avoid surface penetration or missed thin features [G].

### [Adaptive Step Size Adjustment](20769-adaptive-step-size-adjustment.md)
Adaptive Step Size Adjustment refers to techniques that dynamically modify step length during traversal based on local geometry or screen-space error metrics [G]. It is distinct from siblings by incorporating mechanisms to handle non-conservative stepping risks like overshooting, and addressing banding artifacts using jittered step sizes [G]. Choose it when relaxation parameters ($\omega > 1$) are used for speed, requiring overlap tests or screen-space error fallbacks to maintain accuracy [G].

### [Step Size and Tracing Geometry](20976-step-size-and-tracing-geometry.md)
Step Size and Tracing Geometry defines the geometric rules for determining $\Delta t$ and integration paths [G]. It is distinct from siblings [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md), [Cone Tracing](5679-cone-tracing.md), and [Occlusion-Aware Raycasting with Clip Frustum](21748-occlusion-aware-raycasting-with-clip-frustum.md) by focusing on specific geometric constraints—non-linear deformation, cone approximation, or depth-buffer clipping—that dictate trajectory and step magnitude in complex scenes [G]. Choose it when scene topology requires non-linear trajectories or frustum-based depth clipping [G].

### Edge-based Speed Function
#### definition
- [S1] A speed function $F$ for the Fast Marching method that varies between [0, 1] and depends on image gradient magnitude and intensity.
#### step
- [S1] Pre-process datasets with edge-preserving denoising using curvature flow method with time-step $t_{cf} = 0.1$ and iterations $n_{cf} = 10$.
- [S1] Suppress artificial boundaries caused by contrast agent structures using a global intensity threshold $t_c \approx 125$.
- [S1] In cases with thin pericardium and pleura, reinsert the sternum using an intensity-based region growing operation seeded anywhere in the sternum to prevent contour leakage.
#### formula
- [S1] $F(I(\mathbf{x})) = \begin{cases} SIG(\operatorname{RGM}(I(\mathbf{x}))); & I(\mathbf{x}) > t_i \\ 0; & \text{otherwise} \end{cases}$ where $t_i$ is a global threshold.
- [S1] $RGM(I(\mathbf{x})) = \left\| \nabla (G(\mathbf{x}, \sigma_g) * I(\mathbf{x})) \right\|$ where RGM is the gradient magnitude computed using recursive filters approximating convolution with the first derivative of a Gaussian.
- [S1] $SIG(I(\mathbf{x})) = \left[ 1 + \exp\left( \frac{-I(\mathbf{x}) - \beta}{\alpha} \right) \right]^{-1}$ where SIG is the non-linear monotonic sigmoid mapping function.

## Background
The concept of adaptive stepping in ray marching evolved from the need to optimize the trade-off between rendering speed and geometric accuracy [G]. While early sphere tracing methods relied on fixed, conservative steps derived directly from the SDF value to guarantee no surface penetration, this approach often resulted in excessive sampling in empty space or near flat surfaces [G]. The introduction of adaptive step sizes allowed for larger steps in regions of high confidence (large distance to surface) and smaller steps near complex geometry or boundaries [G]. The specific "Edge-based Speed Function" described in the minor variants originates from medical imaging applications, specifically for tagged volume rendering of the heart [S1]. In this context, the "ray" is conceptualized as the propagation front of a contour (Fast Marching method), where the "step size" is inversely proportional to the speed function $F$ [G]. The speed function is designed to slow down the propagation at edges (high gradient magnitude) to accurately capture anatomical boundaries like the pericardium, while allowing faster propagation through homogeneous regions [S1].

## Sources
[S1] Tagged Volume Rendering of the Heart, https://doi.org/10.1007/978-3-540-75757-3_24, fetched 2026-10-26
