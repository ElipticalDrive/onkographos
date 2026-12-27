# Adaptive Sampling Rate Control

Also called: Sampling Rate Control, Viewport Adaptive Resolution, dt_scale control

## Overview
Adaptive Sampling Rate Control adjusts the sampling density along a ray or the number of slices for polygonization to balance rendering performance and image quality [S1, unofficial][S2]. It solves undersampling artifacts that occur when zooming into volume data or rendering anisotropic datasets [S2]. The method applies a sampling rate multiplier to control the number of slices per voxel or the ray step size $\Delta t$ [S1, unofficial][S2].

## How it works
**Inputs:** Volume data $V$, transfer function $T(s, \Delta t)$, ray origin $O$, ray direction $D$, volume bounds, and adaptive parameters (min/max step sizes, thresholds) [G].
**Outputs:** Final pixel color $C$ and accumulated opacity $A$ [G].
**Data Structures:** Ray state tracks current distance $t$, accumulated color $C$, accumulated opacity $A$, and current step size $\Delta t$ [G]. Metrics track local gradient magnitude $|\nabla s|$, local opacity $\alpha$, or variance $\sigma^2$ [G].

**Algorithm Steps:**
1. **Initialize:** Set $C = (0,0,0)$, $A = 0$, and $t = t_{\text{start}}$ [G].
2. **Sample:** Evaluate scalar value $s = V(O + tD)$ [G].
3. **Transfer:** Compute opacity $\alpha$ and color contribution $c$ using $T(s, \Delta t)$ [G].
4. **Composite:** Update $C$ and $A$ using the front-to-back blending equations [G]:
   $$ C_{\text{new}} = C_{\text{old}} + (1 - A_{\text{old}}) c $$
   $$ A_{\text{new}} = A_{\text{old}} + (1 - A_{\text{old}}) \alpha $$
5. **Adapt:** Calculate metric $M$ (e.g., $|\nabla s|$ or accumulated opacity change) [G]. Update $\Delta t$: if $M$ indicates low detail/opacity, increase $\Delta t$; if $M$ indicates high detail, decrease $\Delta t$; bound $\Delta t$ such that $\Delta t_{\min} \le \Delta t \le \Delta t_{\max}$ [G].
6. **Terminate:** If $A \ge 1 - \epsilon$ (Early Ray Termination) or $t > t_{\text{exit}}$, stop [G].
7. **Advance:** $t \leftarrow t + \Delta t$ and repeat from Step 2 [G].

**Formulas:**
* **Minimum Slices (Polygonization):** $N_{\min} = 2 \times f_{\max}$, where $f_{\max}$ is the highest frequency component of texel values along the longest view ray [S2].
* **dt_scale (Ray Marching):** $dt\_scale = 1 / \text{sampling\_rate}$ [S1, unofficial].
* **Slider Mapping:** Indices $i \in [0, 5]$ map to rates $\{0.25, 0.5, 1.0, 2.0, 4.0, 8.0\}$, passed as $1.0/\text{rate}$ to the shader [S1, unofficial].

**Parameters:**
* **Sampling Rate ($\mathbf{r}$):** Default $(1, 1, 1)$, implying one sample per voxel along each axis [S2].
* **dt_scale:** Uniform float controlling ray step size [S1, unofficial].
* **Min/Max Step Size ($\Delta t_{\min}, \Delta t_{\max}$):** Bounds to prevent aliasing or excessive skipping [G].
* **Gradient Threshold:** Value distinguishing high-detail from low-detail regions [G].
* **Epsilon ($\epsilon$):** Early Ray Termination threshold, typically $0.01$ to $0.05$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling(ray_origin, ray_direction, volume, transfer_function, params):
    # 1. Compute ray-volume intersection bounds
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
        return [0.0, 0.0, 0.0]

    # 2. Initialize ray state
    t = t_min
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    step_size = params.base_step_size

    # 3. Ray marching loop
    while t < t_max and accumulated_opacity < 1.0 - params.epsilon_ert:
        # Sample
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        scalar_value = volume.sample(pos)
        
        # Transfer
        alpha, color_contrib = transfer_function(scalar_value, step_size)
        
        # Composite
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color = [accumulated_color[i] + weight * color_contrib[i] for i in range(3)]
        accumulated_opacity += weight
        
        # Adapt Step Size
        # The sources do not specify the gradient computation method; a standard central difference is used here [G].
        eps = 1e-6
        grad_x = (volume.sample([pos[0] + eps, pos[1], pos[2]]) - volume.sample([pos[0] - eps, pos[1], pos[2]])) / (2 * eps)
        grad_y = (volume.sample([pos[0], pos[1] + eps, pos[2]]) - volume.sample([pos[0], pos[1] - eps, pos[2]])) / (2 * eps)
        grad_z = (volume.sample([pos[0], pos[1], pos[2] + eps]) - volume.sample([pos[0], pos[1], pos[2] - eps])) / (2 * eps)
        grad_mag = (grad_x**2 + grad_y**2 + grad_z**2)**0.5
        
        if grad_mag > params.gradient_threshold:
            step_size = max(params.min_step_size, step_size * params.refine_factor)
        else:
            step_size = min(params.max_step_size, step_size * params.coarsen_factor)
            
        # Advance
        t += step_size
        
    return accumulated_color
```

**Edge Cases and Pitfalls:**
* **Brightness Consistency:** Variable step sizes change the integration interval, requiring transfer functions or pre-integration tables to maintain brightness consistency [G].
* **GPU Divergence:** Fully continuous adaptive step sizes cause thread divergence in SIMD architectures. Mitigation strategies include using discrete step sizes or varying the sampling rate on a per-macrocell basis [G].
* **Missed Intersections:** Large steps may skip thin structures. Guaranteed intersections for thin sheets require bounding the gradient length $L$, with step size $h = |f - \rho|/L$ [G].

## Subtopics

### Dense Sampling for Multidimensional Transfer Functions
A strategy requiring dense sampling (3–6 samples per voxel) to ensure smooth boundaries when using multidimensional transfer functions, as neighboring voxels may differ in additional dimensions [S3]. It is chosen when high-quality frozen renderings are needed with complex transfer functions [S3]. During interaction, the rate is lowered for performance and rerendered at high rates after actions [S3].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Performance:** High sampling rates (e.g., 3–6 samples per voxel) can result in frame times of nearly 1 second for a moderately sized $256 \times 256 \times 128$ shaded and shadowed volume [S3].
* **Strengths:** Simple to implement via global multipliers; effective for anisotropic data and multidimensional transfer functions [S2, S3].
* **Limitations:** Global adjustment requires manual tuning for anisotropic data [S2].
* **When to Use:** When rendering anisotropic data, using multidimensional transfer functions, or when explicit performance tuning during interaction is acceptable [S2, S3].
* **When Not to Use:** Not given in the sources.

## Background
The concept of controlling sampling rate for volume polygonization and ray marching has been part of volume rendering toolkits since at least the early 2000s, with specific implementations in SGI's OpenGL Volume Rendering toolkit (`TMRenderAction`) [S2]. The need for dense sampling in the context of multidimensional transfer functions was highlighted in research by Kindlmann et al., emphasizing that higher-dimensional transfer functions require finer sampling to avoid boundary artifacts [S3].

## Sources
[S1] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S2] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
