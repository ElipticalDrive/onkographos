# Ray-Centric Adaptive Step and Termination


## Overview
Ray-Centric Adaptive Step and Termination is a volume rendering optimization technique that dynamically adjusts the sampling interval $\Delta t$ along a ray based on local data characteristics, such as opacity, gradient magnitude, or variance, to allocate computational resources efficiently [G]. It solves the problem of uniform sampling inefficiency, where homogeneous or empty regions are over-sampled and thin structures are under-sampled, by coarsening steps in smooth areas and refining them in high-detail regions [G]. It sets itself apart from its siblings by providing the foundational loop mechanism for varying step sizes, upon which specific implementations like brick-level adaptation, early termination, and interaction-aware sampling are built [G].

## Shared principles
The family shares the core mechanism of modifying the ray marching loop defined in [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) [G]. The algorithm evaluates a metric $M$ at or between samples to determine the next step size $\Delta t$ or whether to terminate the ray [G].

**Inputs and Outputs**
*   **Inputs:** Scalar field $V$, transfer function $T(s, \Delta t)$, ray origin $O$, ray direction $D$, volume bounds, and adaptive parameters (min/max step sizes, thresholds) [G].
*   **Outputs:** Final pixel color $C$ and accumulated opacity $A$ [G].

**Data Structures**
*   **Ray State:** Current position $t$, accumulated color $C$, accumulated opacity $A$, current step size $\Delta t$ [G].
*   **Metrics:** Local gradient magnitude $|\nabla s|$, local opacity $\alpha$, or variance $\sigma^2$ [G].

**Algorithm Steps**
1.  **Initialize:** Set $C = (0,0,0)$, $A = 0$, $t = t_{start}$ [G].
2.  **Sample:** Evaluate scalar value $s = V(O + tD)$ [G].
3.  **Transfer:** Compute opacity $\alpha$ and color contribution $c$ using $T(s, \Delta t)$ [G].
4.  **Composite:** Update $C$ and $A$:
    $$ C_{new} = C_{old} + (1 - A_{old}) c $$
    $$ A_{new} = A_{old} + (1 - A_{old}) \alpha $$
    [G]
5.  **Adapt:** Calculate metric $M$ (e.g., $|\nabla s|$ or accumulated opacity change) [G]. Update $\Delta t$:
    *   If $M$ indicates low detail/opacity (e.g., $|\nabla s| < \epsilon_{grad}$ or $\alpha < \epsilon_{op}$), increase $\Delta t$ (coarsen) [G].
    *   If $M$ indicates high detail (e.g., $|\nabla s| > \epsilon_{grad}$), decrease $\Delta t$ (refine) [G].
    *   Bound $\Delta t$ such that $\Delta t_{min} \le \Delta t \le \Delta t_{max}$ [G].
6.  **Terminate:** If $A \ge 1 - \epsilon$ (Early Ray Termination) or $t > t_{exit}$, stop [G].
7.  **Advance:** $t \leftarrow t + \Delta t$ [G]. Repeat from Step 2.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling(ray_origin, ray_direction, volume, transfer_function, params):
    # Initialization
    t = 0.0
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    step_size = params.base_step_size
    
    # Compute ray-volume intersection bounds
    def ray_box_intersection(origin, direction, bounds):
        t_min = -float('inf')
        t_max = float('inf')
        for i in range(3):
            if direction[i] == 0.0:
                if origin[i] < bounds.min[i] or origin[i] > bounds.max[i]:
                    return None, None
            else:
                t1 = (bounds.min[i] - origin[i]) / direction[i]
                t2 = (bounds.max[i] - origin[i]) / direction[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        if t_min > t_max:
            return None, None
        return max(0.0, t_min), t_max

    t_min, t_max = ray_box_intersection(ray_origin, ray_direction, volume.bounds)
    if t_min is None:
        return accumulated_color
    
    while t < t_max and accumulated_opacity < 1.0 - params.epsilon_ert:
        # 1. Sample
        scalar_value = volume.sample(t)
        
        # 2. Transfer
        alpha, color_contrib = transfer_function(scalar_value, step_size)
        
        # 3. Composite
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color = [accumulated_color[i] + weight * color_contrib[i] for i in range(3)]
        accumulated_opacity += weight
        
        # 4. Adapt Step Size
        # Not given in the sources: volume.compute_gradient_magnitude is assumed to be provided by the volume data structure.
        grad_mag = volume.compute_gradient_magnitude(t)
        
        if grad_mag > params.gradient_threshold:
            step_size = max(params.min_step_size, step_size * params.refine_factor)
        else:
            step_size = min(params.max_step_size, step_size * params.coarsen_factor)
            
        # 5. Advance
        t += step_size
        
    return accumulated_color
```

**Parameters**
*   **Base Step Size ($\Delta t_0$):** Initial sampling interval, often related to voxel size [G].
*   **Min/Max Step Size ($\Delta t_{min}, \Delta t_{max}$):** Bounds to prevent aliasing or excessive skipping [G].
*   **Gradient Threshold:** Value distinguishing high-detail from low-detail regions [G].
*   **Epsilon ($\epsilon$):** Threshold for Early Ray Termination, typically $0.01$ to $0.05$ [G].

**Edge Cases and Pitfalls**
*   **Brightness Consistency:** Variable step sizes change the integration interval, requiring transfer functions or pre-integration tables to maintain brightness consistency [G].
*   **GPU Divergence:** Fully continuous adaptive step sizes cause thread divergence in SIMD architectures. Mitigation strategies include using discrete step sizes (e.g., two rates) or varying the sampling rate on a per-macrocell basis [G].
*   **Missed Intersections:** Large steps may skip thin structures. Guaranteed intersections for thin sheets require bounding the gradient length $L$, with step size $h = |f - \rho|/L$ [G].

## Subtopics

### [Adaptive Sampling](1385-adaptive-sampling.md)
The foundational strategy for varying sampling rates based on local metrics like gradient magnitude or opacity, serving as the base for specific implementations like sparse grids and error-based stopping.

### [Adaptive Sampling Step with Early Ray Termination](4573-adaptive-sampling-step-with-early-ray-termination.md)
Adapts brick-level step sizes based on distance to the viewpoint and implements early exit checks at brick boundaries rather than per-sample.

### [Adaptive Sampling with Uniform Fallback](4816-adaptive-sampling-with-uniform-fallback.md)
Combines adaptive ray sampling with a deterministic uniform sampling fallback for rays that receive insufficient samples, guaranteeing minimum sample density.

### [Adaptive Sampling for Interaction](5643-adaptive-sampling-for-interaction.md)
Maintains interactive frame rates by dynamically lowering the sampling rate during camera manipulation and restoring high-quality resolution after interaction ceases.

### [Loss-based Adaptive Sampling](6928-loss-based-adaptive-sampling.md)
Allocates more samples to image regions exhibiting higher rendering loss during training, operating on a static grid partition of the image.

### [Adaptive Sampling Rate Control](8896-adaptive-sampling-rate-control.md)
Manages sampling density by adjusting the step size or slice count to balance performance and quality, primarily addressing undersampling artifacts when zooming.

### [Adaptive Preintegration Termination Criteria](9804-adaptive-preintegration-termination-criteria.md)
A recursive subdivision method that determines when a ray segment is sufficiently sampled by comparing color contributions against their halves, adapting density based on accumulated color error.

### [Ray-Adaptive Supersegment Generation](22985-ray-adaptive-supersegment-generation.md)
Automatically determines the sensitivity parameter for homogeneity-based supersegment termination, optimizing resolution without violating a supersegment budget.

## Background
The concept of adaptive sampling in volume rendering emerged to address the high computational cost of uniform ray marching, particularly on older hardware where frame updates at high sampling rates could take nearly two seconds [G]. Early implementations focused on reducing aliasing and improving performance in non-homogeneous regions by varying step sizes based on local data significance [G]. The family has evolved to include specialized strategies for interactive visualization, neural radiance field training, and efficient preintegration [G].

## Sources
Not given in the sources.
