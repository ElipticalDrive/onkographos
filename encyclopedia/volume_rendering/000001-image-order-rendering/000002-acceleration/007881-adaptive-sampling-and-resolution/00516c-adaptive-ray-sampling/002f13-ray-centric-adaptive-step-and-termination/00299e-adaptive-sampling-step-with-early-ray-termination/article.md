# Adaptive Sampling Step with Early Ray Termination

Also called: Pas d'échantillonnage volumique et arrêt précoce

## Overview
This method optimizes volume rendering performance by reducing sampling frequency for distant data and terminating rays that have reached full opacity [S1, unofficial]. It builds on [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) by specifically adapting brick-level step sizes based on the distance to the viewpoint and implementing early exit checks at brick boundaries rather than per-sample [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scalar field $V$, 3D pre-integrated transfer function $T_{pre}(s, \Delta t)$, ray origin $O$, ray direction $D$, volume bounds, brick structure, and adaptive parameters (distance thresholds, opacity threshold) [G].
*   **Outputs:** Final pixel color $C$ and accumulated opacity $A$ [G].

**Data Structures:**
*   **Ray State:** Current position $t$, accumulated color $C$, accumulated opacity $A$, current step size $\Delta t$ [G].
*   **Brick Data:** Pre-integrated transfer function texture and average scalar value stored per brick [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize:** Set $C = (0,0,0)$, $A = 0$, $t = t_{start}$ [G].
2.  **Brick Traversal:** Determine the next brick intersection along the ray [S1, unofficial]. Calculate the distance $d$ from the viewpoint to the current sample position [S1, unofficial].
3.  **Adapt Step Size:** Adjust $\Delta t$ based on $d$ [S1, unofficial]. Distant bricks use larger steps (sparse sampling), while close bricks use smaller steps (dense sampling) [S1, unofficial].
4.  **Sample and Pre-integrate:** Evaluate the scalar field within the brick [S1, unofficial]. Use the 3D pre-integrated transfer function $T_{pre}(s, \Delta t)$ to compute opacity $\alpha$ and color contribution $c$ [S1, unofficial].
5.  **Composite:** Update $C$ and $A$:
    $$ C_{new} = C_{old} + (1 - A_{old}) c $$
    $$ A_{new} = A_{old} + (1 - A_{old}) \alpha $$
    [G]
6.  **Terminate Check:** After accumulating each brick (not every sample), check if $A \ge 1 - \epsilon$ [S1, unofficial]. If true, terminate the ray early [S1, unofficial].
7.  **Advance:** $t \leftarrow t + \Delta t$ [G]. Repeat from Step 2 until the ray exits the volume or termination occurs [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling_early_exit(ray_origin, ray_direction, volume, preint_tf, params):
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
        # 1. Calculate distance to viewpoint for step adaptation
        current_pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        distance_to_viewpoint = sum((current_pos[i] - ray_origin[i])**2 for i in range(3)) ** 0.5
        
        # 2. Adapt Step Size based on distance
        # Not given in the sources: a simple linear mapping is used to scale step_size
        step_size = max(params.min_step_size, min(params.max_step_size, params.base_step_size * (1.0 + distance_to_viewpoint / params.scale_factor)))
        
        # 3. Sample and Pre-integrate
        scalar_value = volume.sample(t)
        alpha, color_contrib = preint_tf(scalar_value, step_size)
        
        # 4. Composite
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color[0] += weight * color_contrib[0]
        accumulated_color[1] += weight * color_contrib[1]
        accumulated_color[2] += weight * color_contrib[2]
        accumulated_opacity += weight
        
        # 5. Early termination check after brick accumulation (not per sample)
        if accumulated_opacity >= 1.0 - params.epsilon_ert:
            break
            
        # 6. Advance
        t += step_size
        
    return accumulated_color
```

**Parameters:**
*   **Base Step Size ($\Delta t_0$):** Initial sampling interval, often related to voxel size [G].
*   **Min/Max Step Size ($\Delta t_{min}, \Delta t_{max}$):** Bounds to prevent aliasing or excessive skipping [G].
*   **Epsilon ($\epsilon$):** Threshold for Early Ray Termination, typically $0.01$ to $0.05$ [G].

**Edge Cases and Pitfalls:**
*   **Brightness Inconsistency:** Adaptive step sizes cause opacity accumulation inconsistency if the transfer function assumes a constant step size [S1, unofficial].
*   **GPU Divergence:** Fully continuous adaptive step sizes cause thread divergence in SIMD architectures. Mitigation strategies include using discrete step sizes or varying the sampling rate on a per-macrocell basis [G].
*   **Missed Intersections:** Large steps may skip thin structures. Guaranteed intersections for thin sheets require bounding the gradient length $L$, with step size $h = |f - \rho|/L$ [G].

## Subtopics

### [Adaptive Sampling with Monotonically Decreasing Density Function](5388-adaptive-sampling-with-monotonically-decreasing-density-func.md)
Uses a monotonically decreasing function of distance to determine sampling density, improving upon Weghorst et al. by preventing aliasing and achieving higher SSIM with reduced execution time.

## Operating characteristics
*   **Performance:** Provides good performance on GPUs like G80 due to reduced shader execution time from early termination [S1, unofficial].
*   **Limitations:** Requires 3D pre-integrated transfer functions to handle varying sampling frequencies and maintain constant brightness [S1, unofficial]. Dynamic termination checks must be carefully placed to avoid performance degradation [S1, unofficial].

## Background
This method originates from research on interactive exploration of procedural volumes, specifically addressing the optimization of rendering distant data [S1, unofficial]. It was developed to handle large-scale volumetric datasets efficiently by combining adaptive sampling with early ray termination [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
