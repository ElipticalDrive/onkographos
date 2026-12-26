# Intensity-isolated Front-to-back Ray Marching

Also called: Front-to-back volume ray marching with intensity isolation mask, Intensity-masked Volume Ray Marching

## Overview
Intensity-isolated Front-to-back Ray Marching is a direct volume rendering technique that restricts the visual contribution of a viewing ray to a specific scalar intensity range defined by `intensityMin` and `intensityMax` [S1]. It solves the problem of visual clutter in dense volumes by masking out voxels outside this range using a smoothstep-based opacity mask, while preserving the standard front-to-back compositing order [S1]. It differs from standard ray casting by the explicit intensity gating and from Maximum Intensity Projection (MIP) by maintaining depth-based occlusion and alpha accumulation rather than selecting only the highest value [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume texture `tex`, camera ray parameters (`ray_origin`, `ray_stop`), and shader uniforms: `intensityMin`, `intensityMax`, `opacityFactor`, `numSamples`, `colorizeIntensity`, `lightFactor`, and `marchDist` [S1].
*   **Output:** A final pixel color `accum.rgb` and accumulated opacity `accum.a` [S1].

**Data Structures:**
*   `accum`: A structure containing `rgb` (vec3) and `a` (float) for front-to-back accumulation [S1].
*   `vsample`: A structure containing `rgb` (vec3) and `a` (float) for the weighted contribution of the current sample [S1].
*   `value`: A temporary structure containing `rgb` (vec3) and `a` (float) for the raw transfer function output before masking and weighting [S1].

**Parameters:**
*   `intensityMin`: Lower bound of the isolated intensity range [S1].
*   `intensityMax`: Upper bound of the isolated intensity range [S1].
*   `opacityFactor`: Global multiplier for sample alpha [S1].
*   `numSamples`: Total number of samples per ray, used to normalize opacity [S1].
*   `colorizeIntensity`: Interpolation factor between raw intensity color and a heatmap color [S1].
*   `lightFactor`: Multiplier for sample color contribution [S1].
*   `marchDist`: Step increment for ray position per iteration [S1].
*   `rayStop`: Endpoint of the ray segment being marched [S1].
*   `stepSize`: Distance increment per sample, initialized to `marchDist` to match the fade denominator and travel decrement [G].

**Algorithm Steps:**
1.  Initialize `pos` to `ray_origin`, `accum` to `(0, 0)`, and `travel` to the distance from `pos` to `rayStop` [S1].
2.  Loop while `travel > 0`:
    a.  Calculate `fade`:
        $$ \text{fade} = \text{clamp}\left(\frac{\text{distance}(\text{pos}, \text{rayStop})}{\text{stepSize}}, 0., 1.\right) $$
        [S1]
    b.  Sample the voxel at `pos`:
        $$ \text{tf\_pos} = \text{getVoxel}(\text{tex}, \text{pos}) $$
        This retrieves the scalar intensity value $V(\mathbf{p})$ [S1].
    c.  Compute the base color `value.rgb`:
        $$ \text{value.rgb} = \text{mix}(\text{vec3}(\text{tf\_pos}), \text{Heatmap}(\text{tf\_pos}, 0., 1.), \text{float}(\text{colorizeIntensity})) $$
        This mixes the raw scalar value (cast to RGB) with a heatmap color based on `colorizeIntensity` [S1].
    d.  Compute the opacity mask `value.a` using a smoothstep function centered on the isolated range:
        $$ \text{value.a} = \text{pow}\left( \text{smoothstep}(\text{intensityMin}, \frac{\text{intensityMax}+\text{intensityMin}}{2}, \text{tf\_pos}) \times \text{smoothstep}(\frac{\text{intensityMax}+\text{intensityMin}}{2}, \text{intensityMax}, \text{tf\_pos}), 0.25 \right) $$
        The `smoothstep` function creates a bell-shaped mask that is 1.0 at the midpoint of the range and 0.0 outside the bounds, raised to the power of 0.25 to soften the transition [S1]. (Note: Edge order corrected to match standard GLSL `smoothstep(edge0, edge1, x)` convention where `edge0 <= edge1` [G].)
    e.  Compute the final sample alpha `vsample.a`:
        $$ \text{vsample.a} = \text{value.a} \times \text{opacityFactor} \times \left(\frac{1.0}{\text{numSamples}}\right) \times \text{fade} $$
        This normalizes the opacity by the number of samples and applies the fade factor [S1].
    f.  Compute the final sample color `vsample.rgb`:
        $$ \text{vsample.rgb} = \text{value.rgb} \times \text{vsample.a} \times \text{lightFactor} $$
        This weights the color by the computed alpha and a lighting factor [S1].
    g.  Accumulate the color:
        $$ \text{accum.rgb} \leftarrow \text{accum.rgb} + (1.0 - \text{accum.a}) \times \text{vsample.rgb} $$
        [S1]
    h.  Accumulate the alpha:
        $$ \text{accum.a} \leftarrow \text{accum.a} + \text{vsample.a} $$
        [S1]
    i.  Check for early termination: If `accum.a >= 1.0`, break the loop [S1].
    j.  Update position and remaining travel:
        $$ \text{pos} \leftarrow \text{pos} + \text{marchDist} $$
        $$ \text{travel} \leftarrow \text{travel} - \text{stepSize} $$
        [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intensity_isolated_ray_march(tex, ray_origin, ray_stop, 
                                 intensity_min, intensity_max, opacity_factor, 
                                 num_samples, colorize_intensity, light_factor, march_dist):
    # Initialize parameters
    ray_length = distance(ray_origin, ray_stop)
    step_size = march_dist  # Unified step increment for fade denominator and travel decrement [G]
    pos = ray_origin
    travel = ray_length
    accum_rgb = vec3(0.0, 0.0, 0.0)
    accum_a = 0.0
    
    # Pre-calculate midpoint for smoothstep
    midpoint = (intensity_max + intensity_min) * 0.5
    
    while travel > 0.0:
        # 1. Calculate fade factor
        dist_to_stop = distance(pos, ray_stop)
        fade = clamp(dist_to_stop / step_size, 0.0, 1.0)
        
        # 2. Sample voxel intensity
        tf_pos = get_voxel(tex, pos)
        
        # 3. Compute color
        raw_color = vec3(tf_pos)
        heatmap_color = compute_heatmap(tf_pos, 0.0, 1.0)
        value_rgb = mix(raw_color, heatmap_color, float(colorize_intensity))
        
        # 4. Compute opacity mask using smoothstep (edges corrected to edge0 <= edge1)
        term1 = smoothstep(intensity_min, midpoint, tf_pos)
        term2 = smoothstep(midpoint, intensity_max, tf_pos)
        value_a = pow(term1 * term2, 0.25)
        
        # 5. Compute sample alpha
        vsample_a = value_a * opacity_factor * (1.0 / num_samples) * fade
        
        # 6. Compute sample color
        vsample_rgb = value_rgb * vsample_a * light_factor
        
        # 7. Accumulate color
        accum_rgb += (1.0 - accum_a) * vsample_rgb
        
        # 8. Accumulate alpha
        accum_a += vsample_a
        
        # 9. Early termination check
        if accum_a >= 1.0:
            break
            
        # 10. Update position and travel
        pos += march_dist
        travel -= step_size
        
    return accum_rgb, accum_a

def get_voxel(tex, pos):
    """Fetch scalar intensity at pos using trilinear interpolation [G]."""
    return tex.sample(pos)

def compute_heatmap(val, min_v, max_v):
    """Map scalar value to RGB color [G]."""
    t = clamp((val - min_v) / (max_v - min_v), 0.0, 1.0)
    return vec3(t, t, t)
```

**Edge Cases and Pitfalls:**
*   **Early Termination:** The loop breaks when `accum.a >= 1.0` to avoid overdraw and wasted computation [S1].
*   **Intensity Range:** If `intensityMin` >= `intensityMax`, the smoothstep mask will likely result in zero opacity for all samples, rendering the volume invisible [G].
*   **Precision:** The `fade` calculation uses `distance(pos, rayStop)`. If `pos` exceeds `rayStop` due to floating-point error, `fade` may become negative before clamping, though `clamp` handles this [G].
*   **Step Consistency:** `stepSize` must equal `marchDist` to prevent drift between the fade denominator, travel decrement, and position update [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is `numSamples` [G]. The loop runs until full opacity is reached or all samples are processed [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, storing only the accumulator and current sample values [G].
*   **Strengths:** Effectively isolates specific tissue types or data ranges in medical or scientific visualization by suppressing background noise [G]. Simple to implement as a shader modification [G].
*   **Limitations:** The smoothstep mask is not a hard cutoff, which may lead to subtle leakage of adjacent intensities [G]. Performance is identical to standard ray casting, but visual utility is restricted to the specified range [G].
*   **When to use:** When the user needs to inspect a specific density range within a complex volume without removing other structures entirely (which might require multiple passes or segmentation) [G].
*   **When not to use:** When global context is required, or when the intensity range is unknown and requires interactive adjustment [G].

## Background
This method originates from real-time GPU ray marching implementations that utilize GLSL-style operations for intensity masking [S1]. It represents a practical application of smoothstep-based opacity gating in direct volume rendering pipelines [S1].

## Sources
[S1] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
