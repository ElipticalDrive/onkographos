# Step Size and Tracing Geometry
## Overview
This family defines the geometric rules for determining the step size $\Delta t$ and integration path during ray marching [G]. It distinguishes itself from siblings [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md), [Cone Tracing](5679-cone-tracing.md), and [Occlusion-Aware Raycasting with Clip Frustum](21748-occlusion-aware-raycasting-with-clip-frustum.md) by focusing on specific geometric constraints—non-linear deformation, cone approximation, or depth-buffer clipping—that dictate trajectory and step magnitude in complex scenes [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1.  **Surface Hit:** The ray intersects the target geometry, typically when $|f(\mathbf{p})| < \epsilon$ or $f(\mathbf{p}) \le 0$ [G].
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

### [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md)
Handles non-linear deformations (LBS, FFD) by integrating rays in object space using the deformation Jacobian, avoiding global inverse deformation. Choose when rendering animated implicit surfaces where meshing would lose sharp features.

### [Cone Tracing](5679-cone-tracing.md)
Approximates a thick ray with a linearly expanding cone to accelerate sampling in voxel grids for soft shadows and indirect lighting. Choose for voxel-based volume rendering or soft shadow approximation.

### [Occlusion-Aware Raycasting with Clip Frustum](21748-occlusion-aware-raycasting-with-clip-frustum.md)
Uses 2D depth and occlusion buffers to clip ray start/end points and cull fully occluded rays, relying on pre-computed buffers rather than local geometry. Choose when foreground geometry occludes the volume, allowing early culling.

### Medial Sphere Tracing
A ray-marching algorithm for rendering implicit surfaces that uses the medial field to determine larger, safer step sizes than standard sphere tracing, avoiding pathological cases where rays graze surfaces [S1, unofficial]. It calculates the discriminant $\alpha = \beta^2 - (\|\text{proj}_M(\mathbf{x}) - \mathbf{x}\|^2 - M(\mathbf{x})^2)$, where $\beta = (\text{proj}_M(\mathbf{x}) - \mathbf{x}) \cdot \mathbf{d}$, and advances by $s = \sqrt{\alpha} + \beta$ [S1, unofficial].

## Background
Originating from the limitations of standard sphere tracing in handling non-linear deformations and grazing rays, this family evolved to support complex animated meshes and efficient volume rendering [G]. It is widely used in real-time rendering of implicit surfaces, voxel-based global illumination, and GPU-accelerated volume visualization [G].

## Sources
[S1] Deep Medial Fields, https://arxiv.org/abs/2106.03804v1, fetched 2026-10-26 (unofficial)
