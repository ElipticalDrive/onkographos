# Mip-Mapping for Style Functions
Also called: Mip-mapped Style Transfer Function
## Overview
Mip-mapping for Style Functions avoids aliasing in style lookups while preventing mixing between styles at higher mip-map levels [S1, unofficial]. It replaces undefined hardware screen-space derivatives with manual projected voxel size calculations and curvature-based biasing to handle raycasting loops and conditionals [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Raycasting sample point, surface normal, data value, style function texture (2D or array), index function texture [S1, unofficial].
- Output: Mip-map level index for the style function texture lookup [S1, unofficial].

**Data Structures:**
- Style Function Texture (SFT): Implemented as a 2D texture with arranged styles, or a texture array (EXT_texture_array) where mipmapping is performed separately per layer [S1, unofficial]. If implemented as a 3D texture, mipmapping must be disabled to prevent undesired mixing between styles at higher levels [S1, unofficial].
- Index Function Texture: Small, unfiltered texture for style indexing [S1, unofficial].

**Steps:**
1. **Determine Base Mip-map Level:** Manually compute the projected voxel size at each sample point to determine the appropriate mip-map level [S1, unofficial]. Standard hardware determination using screen-space derivatives is undefined in conditionals or loops (e.g., raycasting) and thus cannot be used [S1, unofficial].
2. **Calculate Curvature Bias:** Compute the curvature and gradient magnitude at the sample point [S1, unofficial]. High curvature areas cause rapid gradient direction variation, leading to artifacts [S1, unofficial].
3. **Bias Mip-map Level:** Adjust the base mip-map level using a function of the calculated curvature and gradient magnitude [S1, unofficial].
4. **Handle Degenerate Gradients:** If the gradient magnitude approaches zero, the gradient vector becomes an unreliable predictor for the normal direction [S1, unofficial].
5. **Lookup:** Perform the texture lookup using the biased mip-map level [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mip_level(sample_point, normal, data_value, sft_texture, index_texture, ray_step, texture_scale):
    # Step 1: Manual projected voxel size calculation
    # Replaces hardware screen-space derivatives which are undefined in loops/conditionals [S1, unofficial].
    step_size = length(ray_step)
    base_mip_level = log2(step_size / texture_scale) [G]
    
    # Step 2: Calculate curvature and gradient magnitude
    gradient = compute_gradient(data_volume, sample_point) [G]
    gradient_magnitude = length(gradient)
    curvature = compute_curvature(normal, gradient) [G]
    
    # Step 3: Bias mip-map level
    # Bias function f(curvature, gradient_magnitude) [S1, unofficial].
    # High curvature increases bias to smooth out artifacts.
    # Low gradient magnitude may require bias adjustment as normal prediction is unreliable [S1, unofficial].
    bias = curvature_bias(curvature, gradient_magnitude) [G]
    final_mip_level = base_mip_level + bias
    
    # Clamp mip level to valid range [0, max_mip_level]
    max_mip_level = floor(log2(max(sft_texture.width, sft_texture.height)))
    final_mip_level = clamp(final_mip_level, 0, max_mip_level)
    
    # Step 4: Lookup
    # If using 3D texture, mipmapping is disabled, so final_mip_level is ignored or set to 0 [S1, unofficial].
    # If using 2D texture or texture array, use final_mip_level.
    style = texture_lookup(sft_texture, data_value, final_mip_level)
    index = texture_lookup(index_texture, data_value, 0)
    
    return style, index

# Standard helper operations [G]
def compute_gradient(volume, point):
    return volume[point + (1,0,0)] - volume[point - (1,0,0)]
def compute_curvature(normal, gradient):
    return divergence(normalize(gradient)) [G]
def curvature_bias(curv, grad_mag):
    return curv * 0.5 - grad_mag * 0.1 [G]
def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))
def divergence(vec_field, point):
    return (vec_field[point + (1,0,0)] - vec_field[point - (1,0,0)]).x + \
           (vec_field[point + (0,1,0)] - vec_field[point - (0,1,0)]).y + \
           (vec_field[point + (0,0,1)] - vec_field[point - (0,0,1)]).z
```

**Parameters:**
- Reference voxel size: Not given in the sources [S1, unofficial].
- Curvature function: Not given in the sources [S1, unofficial].
- Gradient magnitude threshold: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **3D Texture Mixing:** If the style function is stored in a 3D texture, mipmapping causes undesired mixing between styles at higher levels. Solution: Disable mipmapping for 3D SFT [S1, unofficial].
- **Undefined Derivatives:** Standard hardware mip-map level determination using screen-space derivatives is undefined in conditionals or loops (e.g., raycasting) [S1, unofficial].
- **High Curvature Artifacts:** High curvature areas cause rapid gradient direction variation, leading to artifacts [S1, unofficial].
- **Zero Gradient:** Zero-magnitude gradient vectors are unreliable for normal prediction [S1, unofficial].

## Subtopics

### [Mipmapped Smooth Transitions](2973-mipmapped-smooth-transitions.md)
Mipmapped Smooth Transitions introduces smooth transitions based on mipmapping to allow temporal coherence and anti-aliasing in volume rendering. It addresses visual artifacts caused by rapid gradient direction variation in high curvature areas.

## Operating characteristics
**Time and Memory Complexity:**
- Time: Requires up to four additional texture fetches (two for index function, two for style function) compared to a regular 1D transfer function [S1, unofficial].
- Memory: Depends on texture implementation. 2D texture or texture array [S1, unofficial].

**Measured Performance:**
- On GeForce 8 series hardware, performance was measured with data dimensions 256x256x230, viewport 512x512, object sample distance 0.5 [S1, unofficial].
- Table 1: Performance comparison of style transfer functions and regular transfer functions measured on GeForce 8 series hardware [S1, unofficial].
  - Figure 7(a): 11.7 fps (Regular TF), 11.9 fps (Style TF) [S1, unofficial].
  - Figure 7(b): 10.5 fps (Regular TF), 9.6 fps (Style TF) [S1, unofficial].
  - Figure 7(c): 10.1 fps (Regular TF), 8.1 fps (Style TF) [S1, unofficial].
  - Figure 7(d): 12.5 fps (Regular TF), 12.8 fps (Style TF) [S1, unofficial].

**Scaling:**
- The index function texture benefits from texture caching due to its small size and lack of filtering requirements [S1, unofficial].
- On GeForce 8 series, the index function texture could be implemented as a buffer texture using EXT_texture_buffer_object for additional performance gains [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Avoids aliasing, prevents style mixing, supports temporal coherence [S1, unofficial].
- Limitations: Requires manual mip-level calculation, 3D textures cannot use mipmapping, high curvature areas may still cause artifacts [S1, unofficial].

**When to Use:**
- Use when aliasing in style lookups is a concern and temporal coherence is needed [S1, unofficial].
- Use when hardware supports EXT_texture_array or when styles can be arranged in a 2D texture [S1, unofficial].

**When Not to Use:**
- Do not use if the style function is implemented as a 3D texture and mipmapping is desired (disable mipmapping instead) [S1, unofficial].
- Do not use if hardware does not support the required extensions or if manual mip-level calculation is too costly [S1, unofficial].

## Background
Origin: The technique was introduced in "Style Transfer Functions for Illustrative Volume Rendering" [S1, unofficial].
History: It was developed to address aliasing issues in style lookups during raycasting, where standard hardware mip-mapping mechanisms are insufficient due to undefined screen-space derivatives in loops and conditionals [S1, unofficial].
Usage: Developed for illustrative volume rendering to handle aliasing in style lookups during raycasting [S1, unofficial].

## Sources
[S1] Style Transfer Functions for Illustrative Volume Rendering, https://www.researchgate.net/publication/227615609_Style_Transfer_Functions_for_Illustrative_Volume_Rendering, fetched 2026-10-27 (unofficial)
