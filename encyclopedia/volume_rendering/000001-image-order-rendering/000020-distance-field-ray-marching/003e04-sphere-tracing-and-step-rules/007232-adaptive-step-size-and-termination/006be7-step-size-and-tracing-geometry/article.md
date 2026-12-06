# Step Size and Tracing Geometry


## Overview
This family defines how a ray advances through a volume or implicit field, determining the distance to the next sampling point and the conditions for termination [G]. It solves the problem of balancing rendering accuracy with computational performance by adapting step sizes to local geometric properties [G]. It sets apart from its siblings by focusing on the geometric interpretation of the step: [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md) handles deformed spaces via ODE integration, [Cone Tracing](5679-cone-tracing.md) uses expanding apertures for lighting approximation, and [Occlusion-Aware Raycasting with Clip Frustum](21748-occlusion-aware-raycasting-with-clip-frustum.md) clips rays against foreground geometry to reduce overdraw [G].

## Shared principles
Builds on [Adaptive Step Size and Termination](22464-adaptive-step-size-and-termination.md). All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by accumulated distance $t$ [G]. The core loop evaluates a scene function at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G]. Termination occurs when a hit condition is met, a maximum distance is exceeded, or the ray is occluded [G]. Step sizes are derived from local geometric properties to ensure conservative advancement [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_loop(ray_origin, ray_direction, scene_func, max_dist, max_steps, epsilon):
    """
    Generic ray marching loop with adaptive step size and termination.
    
    Args:
        ray_origin (vec3): The starting point of the ray.
        ray_direction (vec3): The normalized direction of the ray.
        scene_func (function): A function evaluating the scene (SDF or density) at point p.
        max_dist (float): The maximum distance the ray can travel.
        max_steps (int): The maximum number of iterations allowed.
        epsilon (float): The convergence threshold for hit detection.
        
    Returns:
        tuple: (hit: bool, distance: float)
    """
    t = 0.0
    for i in range(max_steps):
        if t > max_dist:
            return False, t
        p = ray_origin + ray_direction * t
        val = scene_func(p)
        if abs(val) < epsilon:
            return True, t
        # Step size calculation depends on specific method (SDF, volume, or cone) [G]
        step = abs(val)
        step = max(step, 1e-6)
        step = min(step, 1.0)
        t += step
    return False, t
```

## Subtopics

### [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md)
A method for rendering Signed Distance Fields (SDFs) subjected to non-linear deformations. It differs from standard sphere tracing by tracing in undeformed space using an ODE that accounts for the deformation's Jacobian, avoiding the need for analytic inverse deformations. Choose this for animated meshes with complex skinning or FFDs where standard sphere tracing fails due to invalid Euclidean metrics.

### [Cone Tracing](5679-cone-tracing.md)
A technique that approximates indirect lighting and soft shadows by casting expanding cones into a voxel grid. It distinguishes itself by aggregating light from a volume of space rather than a single ray, providing visually plausible soft shadows. Choose this for real-time global illumination approximations in voxel-based environments.

### [Occlusion-Aware Raycasting with Clip Frustum](21748-occlusion-aware-raycasting-with-clip-frustum.md)
An optimization that reduces overdraw by culling rays fully occluded by foreground geometry and clipping ray segments to the nearest occluding surface. It extends standard raycasting by incorporating occlusion and depth maps. Choose this when rendering volumes behind complex foreground geometry to save sampling costs.

### Medial Sphere Tracing
#### definition
- [S1, unofficial] A ray-marching algorithm for rendering implicit surfaces that uses the medial field to determine larger, safer step sizes than standard sphere tracing, avoiding pathological cases where rays graze surfaces.
#### step
- [S1, unofficial] Calculate the discriminant $\alpha = \beta^2 - (\|\text{proj}_M(\mathbf{x}) - \mathbf{x}\|^2 - M(\mathbf{x})^2)$.

## Background
Medial sphere tracing addresses the "grazing ray" problem by leveraging medial field information to determine larger step sizes [S1, unofficial]. Cone tracing was introduced to approximate indirect lighting and soft shadows in voxel grids [G]. Occlusion-aware raycasting extends standard raycasting by incorporating depth maps to clip rays against foreground geometry [G]. Non-linear sphere tracing handles deformed spaces by tracing in undeformed space via ODE integration [G].

## Sources
[S1] Deep Medial Fields, https://arxiv.org/abs/2106.03804v1, fetched 2026-10-26 (unofficial)
