# Adaptive Sampling Step with Early Ray Termination

Also called: Pas d'échantillonnage volumique et arrêt précoce

## Overview
This method optimizes volume rendering performance by reducing sampling frequency for distant data and terminating rays that have reached full opacity [S1, unofficial]. It builds on [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) by specifically adapting brick-level step sizes based on the distance to the viewpoint and implementing early exit checks at brick boundaries rather than per-sample [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scalar field $V$, 3D pre-integrated transfer function $T_{pre}(s, \Delta t)$, ray origin $O$, ray direction $D$, volume bounds, brick structure, and adaptive parameters (distance thresholds, opacity threshold) [S1, unofficial].
*   **Outputs:** Final pixel color $C$ and accumulated opacity $A$ [S1, unofficial].

**Data Structures:**
*   **Ray State:** Current position $t$, accumulated color $C$, accumulated opacity $A$, current step size $\Delta t$ (aligned to brick boundaries) [S1, unofficial].
*   **Brick Data:** Pre-integrated transfer function texture, average scalar value, and opacity contribution per brick [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize:** Set $C = (0,0,0)$, $A = 0$, $t = t_{start}$ [G]. Initialize $\Delta t$ based on the distance to the first brick [S1, unofficial].
2.  **Brick Traversal:** Determine the next brick intersection along the ray [S1, unofficial]. Calculate the distance $d$ from the viewpoint to the current sample position [S1, unofficial].
3.  **Adapt Step Size:** Adjust $\Delta t$ based on $d$ [S1, unofficial]. Distant bricks use larger steps (sparse sampling), while close bricks use smaller steps (dense sampling) [S1, unofficial].
4.  **Sample and Pre-integrate:** Evaluate the scalar field within the brick [S1, unofficial]. Use the 3D pre-integrated transfer function $T_{pre}(s, \Delta t)$ to compute opacity $\alpha$ and color contribution $c$ [S1, unofficial].
5.  **Composite:** Update $C$ and $A$:
    $$ C_{new} = C_{old} + (1 - A_{old}) c $$
    $$ A_{new} = A_{old} + (1 - A_{old}) \alpha $$
    [G]
6.  **Terminate Check:** After accumulating each brick (not every sample), check if $A \ge 1 - \epsilon$ [S1, unofficial]. If true, terminate the ray early [S1, unofficial].
7.  **Advance:** $t \leftarrow t + \Delta t$ [G]. Repeat from Step 2 until $t > t_{exit}$ or termination occurs [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_sampling_early_exit(ray_origin, ray_direction, bricks, preint_tf, params):
    # Initialization
    t = 0.0
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    
    # Find initial brick intersection
    current_brick = find_brick_intersection(ray_origin, ray_direction, bricks)
    
    while current_brick is not None:
        # Calculate distance to viewpoint for step adaptation
        current_pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        distance_to_viewpoint = math.sqrt(sum((current_pos[i] - ray_origin[i])**2 for i in range(3)))
        
        # Adapt step size based on distance (sparse for far, dense for near)
        # Not given in the sources. Standard inverse distance or linear mapping is used.
        step_size = max(params.min_step_size, min(params.max_step_size, params.base_step_size * (1.0 + distance_to_viewpoint / params.scale_factor)))
        
        # Sample within the brick using pre-integrated transfer function
        # This handles varying sampling frequencies and maintains brightness
        scalar_value = current_brick.sample_average()
        alpha, color_contrib = preint_tf(scalar_value, step_size)
        
        # Composite
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color[0] += weight * color_contrib[0]
        accumulated_color[1] += weight * color_contrib[1]
        accumulated_color[2] += weight * color_contrib[2]
        accumulated_opacity += weight
        
        # Early termination check after each brick (not per sample)
        if accumulated_opacity >= 1.0 - params.epsilon_ert:
            break
            
        # Advance to next brick
        t += step_size
        current_brick = find_next_brick_intersection(t, ray_direction, bricks)
        
    return accumulated_color

def find_brick_intersection(origin, direction, bricks):
    t_min = float('inf')
    best_brick = None
    for brick in bricks:
        t1, t2 = ray_box_intersection(origin, direction, brick.aabb)
        if t1 is not None and t1 > 0 and t1 < t_min:
            t_min = t1
            best_brick = brick
    return best_brick

def find_next_brick_intersection(current_t, direction, bricks):
    t_min = float('inf')
    best_brick = None
    for brick in bricks:
        t1, t2 = ray_box_intersection(current_t, direction, brick.aabb)
        if t1 is not None and t1 > current_t and t1 < t_min:
            t_min = t1
            best_brick = brick
    return best_brick

def ray_box_intersection(origin, direction, aabb):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < aabb.min[i] or origin[i] > aabb.max[i]:
                return None, None
        else:
            t1 = (aabb.min[i] - origin[i]) / direction[i]
            t2 = (aabb.max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return None, None
    return t_min, t_max
```

**Parameters:**
*   **Base Step Size ($\Delta t_0$):** Initial sampling interval [G].
*   **Min/Max Step Size ($\Delta t_{min}, \Delta t_{max}$):** Bounds to prevent aliasing or excessive skipping [G].
*   **Epsilon ($\epsilon$):** Threshold for Early Ray Termination [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Brightness Inconsistency:** Adaptive step sizes cause opacity accumulation inconsistency if the transfer function assumes a constant step size [S1, unofficial].
*   **Performance Impact of Dynamic Tests:** Early exit checks must be performed after brick accumulation, not per sample, to avoid performance penalties on SIMD architectures like the G80 GPU [S1, unofficial].
*   **Aliasing:** Simple inverse distance functions can cause under-sampling and aliasing [G].

## Subtopics

### [Adaptive Sampling with Monotonically Decreasing Density Function](5388-adaptive-sampling-with-monotonically-decreasing-density-func.md)
Uses a monotonically decreasing function of distance to determine sampling density, improving upon Weghorst et al. by preventing aliasing and achieving higher SSIM with reduced execution time.

## Operating characteristics
*   **Performance:** Provides good performance on GPUs like G80 due to reduced shader execution time from early termination [S1, unofficial].
*   **Limitations:** Requires 3D pre-integrated transfer functions, increasing memory usage [S1, unofficial]. Dynamic termination checks must be carefully placed to avoid performance degradation [S1, unofficial].

## Background
This method originates from research on interactive exploration of procedural volumes, specifically addressing the optimization of rendering distant data [S1, unofficial]. It was developed to handle large-scale volumetric datasets efficiently by combining adaptive sampling with early ray termination [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
