# Adaptive Termination

Also called: unofficial][S2, unofficial][S3, unofficial]

## Overview
Adaptive termination is a ray-casting optimization that halts integration when the accumulated color change between consecutive samples falls below a defined threshold, identifying the last sample that significantly alters the ray's appearance [S1, unofficial][S2, unofficial][S3, unofficial]. It differs from opacity-based early termination by using the magnitude of the color update rather than the accumulated opacity value as the primary stopping condition, though the two are mathematically linked via the compositing equation [S1, unofficial][S3, unofficial].

## How it works
**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, unofficial][S2, unofficial][S3, unofficial].
*   Volume dataset and transfer functions [S1, unofficial][S2, unofficial][S3, unofficial].
*   Threshold parameter $\epsilon$ (Epsilon) [S2, unofficial].

**Outputs:**
*   Final pixel color $C_{final}$ [S1, unofficial][S2, unofficial][S3, unofficial].
*   Boolean flag indicating whether the ray was terminated early [G].

**Data Structures:**
*   Accumulated color $C_{acc}$ (initialized to background color, typically black $\mathbf{0}$) [G].
*   Accumulated opacity $\alpha_{acc}$ (initialized to $0$) [G].
*   Previous accumulated color $C_{prev}$ (initialized to $C_{acc}$) [G].

**Numbered Steps:**
1.  Initialize $C_{acc} = \mathbf{0}$, $\alpha_{acc} = 0$, and $C_{prev} = \mathbf{0}$ [G].
2.  For each sample $i$ along the ray within the volume bounds:
    a. Evaluate sample color $C_{sample}$ and opacity $\alpha_{sample}$ at the current position [S1, unofficial][S2, unofficial][S3, unofficial].
    b. Compute the contribution to the accumulated color:
       $$ \Delta C = C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
    c. Update accumulated color:
       $$ C_{acc} = C_{acc} + \Delta C $$
    d. Update accumulated opacity:
       $$ \alpha_{acc} = \alpha_{acc} + \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
    e. Calculate the color difference between the current output color and the previous input color [S2, unofficial]. Let $C_{in} = C_{prev}$ and $C_{out} = C_{acc}$ [S1, unofficial][S3, unofficial]. The condition for significant change is:
       $$ |C_{out} - C_{in}| > \epsilon $$
       [S1, unofficial][S3, unofficial].
    f. If the condition is **not** met (i.e., $|C_{out} - C_{in}| \le \epsilon$), terminate the ray [S2, unofficial].
    g. Update $C_{prev} = C_{acc}$ for the next iteration [G].
3.  Return $C_{acc}$ as the final pixel color [S1, unofficial][S2, unofficial][S3, unofficial].

**Formulas:**
*   **Significant Color Change:** A change is significant if $C_{out} - C_{in} > \epsilon$ for some small $\epsilon > 0$ [S1, unofficial][S3, unofficial].
*   **Opacity Link:** Once opacity $\alpha_{acc}$ exceeds $1 - \epsilon$, the term $(1 - \alpha_{acc})$ becomes smaller than $\epsilon$, ensuring that further color changes $\Delta C$ will be insignificant regardless of $C_{sample}$ [S1, unofficial][S3, unofficial]. Thus, the color-difference criterion effectively triggers when opacity approaches 1 [S1, unofficial][S3, unofficial].

**Parameters:**
*   $\epsilon$ (Epsilon): A small positive value defining the threshold for significant color change [S2, unofficial].
    *   **Typical Values:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
    *   **Trade-offs:** Higher values of $\epsilon$ reduce rendering time but may introduce image artifacts; lower values reduce artifacts and produce higher quality images but take longer [S1, unofficial][S2, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Artifacts:** Setting $\epsilon$ too high causes premature termination, resulting in image artifacts [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Background Color:** The initialization of $C_{acc}$ and $C_{prev}$ must match the background color to ensure the first sample's contribution is correctly measured against the threshold [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(origin, direction, bounds):
    """Standard ray-AABB intersection. bounds: (min_x, max_x, min_y, max_y, min_z, max_z)."""
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        o = origin[i]
        d = direction[i]
        b_min = bounds[2 * i]
        b_max = bounds[2 * i + 1]
        if d == 0:
            if o < b_min or o > b_max:
                return 0.0, 0.0
        else:
            t1 = (b_min - o) / d
            t2 = (b_max - o) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min:
        return 0.0, 0.0
    return t_min, t_max

def adaptive_ray_cast(ray_origin, ray_direction, volume_bounds, volume_sample_func, epsilon, step_size=0.5):
    """
    Renders a single ray using adaptive termination.
    
    Args:
        ray_origin: (x, y, z) tuple
        ray_direction: (dx, dy, dz) tuple (normalized)
        volume_bounds: (min_x, max_x, min_y, max_y, min_z, max_z) tuple
        volume_sample_func: callable(pos) -> (color, opacity)
        epsilon: Float threshold for significant color change
        step_size: Float distance between samples
        
    Returns:
        final_color: (r, g, b) tuple
    """
    t_min, t_max = ray_aabb_intersect(ray_origin, ray_direction, volume_bounds)
    if t_min >= t_max:
        return [0.0, 0.0, 0.0]

    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    prev_color = [0.0, 0.0, 0.0]

    t = t_min
    while t < t_max:
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        sample_color, sample_opacity = volume_sample_func(pos)

        weight = sample_opacity * (1.0 - acc_opacity)
        new_color = [acc_color[i] + sample_color[i] * weight for i in range(3)]
        acc_opacity = acc_opacity + sample_opacity * (1.0 - acc_opacity)

        color_diff = max(abs(new_color[i] - prev_color[i]) for i in range(3))

        if color_diff <= epsilon:
            acc_color = new_color
            break

        prev_color = new_color
        acc_color = new_color
        t += step_size

    return acc_color
```

## Subtopics

### Opacity-based Early Termination
Terminates when accumulated opacity exceeds a threshold (e.g., 0.99). It is simpler to implement but may terminate slightly later than color-difference termination in transparent regions. Choose when opacity is the primary visual cue. [Opacity-based Early Termination](7920-opacity-based-early-termination.md)

### Early Stop
A generic term for any loop break condition. Adaptive termination is a specific implementation of early stop based on color delta. [Early Stop](1790-early-stop.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Strengths:** Reduces rendering time by skipping samples that contribute negligibly to the final color [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Limitations:** May introduce artifacts if $\epsilon$ is poorly chosen [S1, unofficial][S2, unofficial][S3, unofficial].
*   **When to use:** When rendering time is critical and some loss of fidelity in transparent regions is acceptable [S1, unofficial][S2, unofficial][S3, unofficial].
*   **When not to use:** When high visual fidelity in transparent or thin structures is required [S1, unofficial][S2, unofficial][S3, unofficial].

## Background
Adaptive termination was described in the context of Direct Volume Rendering (DVR) techniques, specifically within ray-casting algorithms [S1, unofficial][S2, unofficial][S3, unofficial]. It is presented as a method to optimize the "Four Steps Summary" of volume ray casting (Ray casting, Sampling, Shading, Compositing) by adding a termination criterion based on color difference [S1, unofficial][S2, unofficial][S3, unofficial]. The technique relies on the observation that once opacity is sufficiently high, further samples contribute minimally to the final color [S1, unofficial][S3, unofficial].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/presentation/380929057/10-raycasting, fetched 2026-10-25 (unofficial)
[S2] Direct Volume Rendering (DVR): Ray-casting | PPT, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S3] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
