# Adaptive Termination

Also called: Color-difference termination, Epsilon-based termination

## Overview
Adaptive termination is a ray-casting optimization that stops sampling a ray when the incremental color change between consecutive samples falls below a user-defined threshold $\epsilon$ [S1, S2, S3, unofficial]. It differs from [Early Stop](1790-early-stop.md) by using color delta rather than accumulated opacity [S1, S2, S3, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Volume dataset $V$ [G].
- Transfer functions for color $C(\cdot)$ and opacity $\alpha(\cdot)$ [G].
- Threshold $\epsilon > 0$ [S1, S2, S3, unofficial].
- Step size $\Delta t$ [G].

**Outputs:**
- Final pixel color $C_{final}$ and accumulated opacity $\alpha_{acc}$ [G].

**Data Structures:**
- `C_acc`: Accumulated color (RGB vector) [G].
- `alpha_acc`: Accumulated opacity (scalar) [G].
- `C_prev`: Color from previous step (RGB vector) [G].
- `step_size`: Distance between samples (scalar) [G].

**Steps:**
1. Initialize $C_{acc} = \mathbf{0}$, $\alpha_{acc} = 0$, $C_{prev} = \mathbf{0}$ [G].
2. For each sample point $t$ along the ray within volume bounds:
   a. Sample volume value $v = V(\mathbf{o} + t\mathbf{d})$ [G].
   b. Compute sample color $C_{sample} = C(v)$ and opacity $\alpha_{sample} = \alpha(v)$ [G].
   c. Compute contribution using front-to-back compositing:
      $$ C_{contrib} = C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
      $$ \alpha_{contrib} = \alpha_{sample} \cdot (1 - \alpha_{acc}) $$ [G]
   d. Update accumulators:
      $$ C_{acc} \leftarrow C_{acc} + C_{contrib} $$
      $$ \alpha_{acc} \leftarrow \alpha_{acc} + \alpha_{contrib} $$ [G]
   e. Calculate color difference:
      $$ \Delta C = \| C_{acc} - C_{prev} \|_1 $$
      (Sources define significant change as $C_{out} - C_{in} > \epsilon$ [S1, S3, unofficial]. We use the L1 norm of the accumulated color difference.)
   f. If $\Delta C \le \epsilon$, terminate loop [S1, S2, S3, unofficial].
   g. Set $C_{prev} = C_{acc}$ [G].

**Parameters:**
- $\epsilon$: Small positive value. Typical values not given in sources. Higher $\epsilon$ reduces time but increases artifacts; lower $\epsilon$ improves quality [S1, S2, S3, unofficial].

**Edge Cases:**
- If $\epsilon$ is too high, visible artifacts may appear in smooth gradients [S1, S2, S3, unofficial].
- If the volume is fully transparent, the loop may run to the end if $\epsilon$ is not handled correctly with zero contributions [G].
- Precision issues with very small $\epsilon$ may cause premature termination or infinite loops if $\Delta C$ oscillates near $\epsilon$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_ray_cast(ray_origin, ray_direction, volume, color_tf, opacity_tf, epsilon, step_size):
    """
    Renders a single ray using adaptive termination.
    
    Args:
        ray_origin: (x, y, z)
        ray_direction: (dx, dy, dz)
        volume: function sample(x, y, z) -> float
        color_tf: function sample_value -> (r, g, b)
        opacity_tf: function sample_value -> alpha
        epsilon: float, termination threshold
        step_size: float, distance between samples
        
    Returns:
        (r, g, b, alpha)
    """
    # Normalize direction to ensure step_size represents actual distance
    length = (ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)**0.5
    if length > 0:
        ray_direction = (ray_direction[0]/length, ray_direction[1]/length, ray_direction[2]/length)
    
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    prev_color = [0.0, 0.0, 0.0]
    
    max_steps = 1000
    for i in range(max_steps):
        t = i * step_size
        pos = (ray_origin[0] + t * ray_direction[0],
               ray_origin[1] + t * ray_direction[1],
               ray_origin[2] + t * ray_direction[2])
        
        val = volume.sample(pos[0], pos[1], pos[2])
        c_sample = color_tf(val)
        a_sample = opacity_tf(val)
        
        weight = a_sample * (1.0 - acc_alpha)
        new_color = [
            acc_color[0] + c_sample[0] * weight,
            acc_color[1] + c_sample[1] * weight,
            acc_color[2] + c_sample[2] * weight
        ]
        acc_alpha += weight
        
        delta = abs(new_color[0] - prev_color[0]) + \
                abs(new_color[1] - prev_color[1]) + \
                abs(new_color[2] - prev_color[2])
        
        if delta <= epsilon:
            acc_color = new_color
            break
            
        prev_color = new_color
        acc_color = new_color
        
    return acc_color + [acc_alpha]
```

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of samples, but often much less due to early termination [G].
- **Memory Complexity:** $O(1)$ per ray [G].
- **Performance:** Reduces rendering time by terminating rays early [S1, S2, S3, unofficial].
- **Limitations:** Artifacts if $\epsilon$ is poorly chosen [S1, S2, S3, unofficial].
- **When to use:** When rendering speed is prioritized over strict unbiased accuracy [G].

## Background
Adaptive termination was described in educational materials on direct volume rendering techniques [S1, S2, S3, unofficial]. It is used in ray-casting algorithms to optimize rendering time by identifying the last sample that significantly changes the ray color [S1, S2, S3, unofficial].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/presentation/380929057/10-raycasting, fetched 2026-10-25 (unofficial)
[S2] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S3] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
