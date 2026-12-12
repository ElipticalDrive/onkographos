# Volumetric Soft Shadowing

Also called: Soft Shadows (Volumetric), Volumetric Shadowing

## Overview
Volumetric Soft Shadowing is a local illumination technique that estimates soft shadows within participating media by sampling along random directions towards the light, weighting samples by density and distance [S1, unofficial]. It differs from hard shadow methods by approximating the penumbra through statistical sampling of the volume's extinction along stochastic paths, rather than binary occlusion tests [S1, unofficial]. It builds on [Volumetric Shadow Sampling and Ray Casting](14241-volumetric-shadow-sampling-and-ray-casting.md) by replacing deterministic ray marching with randomized directional sampling to achieve smoother shadow transitions [S1, unofficial].

## How it works
**Inputs:**
- Volume density field $V(\mathbf{x})$ or extinction coefficient $\sigma_t(\mathbf{x})$ [G].
- Light direction vector $\mathbf{l}$ (normalized) [G].
- Light radius parameter $R$ (controls softness) [S1, unofficial].
- Number of shadow samples $N$ (default 10) [S1, unofficial].
- Current shading point $\mathbf{p}$ [G].

**Outputs:**
- Shadow contribution factor $S \in [0, 1]$ [S1, unofficial].

**Data Structures:**
- Accumulator: scalar initialized to 0.0 [S1, unofficial].
- Random number generator state for uniform distribution [G].

**Parameters:**
- `uNumShadowSamples` ($N$): Default 10 [S1, unofficial].
- `uShadowsWeight`: Mixing weight for final color, default 0.54 [S1, unofficial].
- `uLightRadious` ($R$): Light radius, implementation-dependent [S1, unofficial].

**Steps:**
1. Initialize `accumulatedShadowContribution` to 0.0 [S1, unofficial].
2. Loop $i$ from 0 to $N-1$:
   a. Generate a random direction $\mathbf{d}_{rand}$ using the source heuristic:
      $$ \mathbf{d}_{rand} = \text{normalize}\left( \begin{bmatrix} -1.0 + l_x \cdot r_1 \\ l_y + r_2 \cdot l_z \\ -1.0 + 2.0 \cdot r_3 \end{bmatrix} \right) \cdot r_4 $$
      where $r_1, r_2, r_3, r_4$ are independent uniform random numbers in $[0, 1]$ derived from a seed [S1, unofficial].
   b. Sample the volume at position $\mathbf{p} + \mathbf{d}_{rand} \cdot R$. Let this sample value be $v_{sample}$ [S1, unofficial].
   c. Calculate `volumeShadowSample` as $v_{sample} \cdot 0.2$ [S1, unofficial].
   d. Update accumulator:
      $$ \text{accumulatedShadowContribution} += v_{sample} \cdot \text{volumeShadowSample} \cdot \|\mathbf{d}_{rand}\| $$
      Since $\mathbf{d}_{rand}$ is a normalized vector scaled by $r_4$, $\|\mathbf{d}_{rand}\|$ equals $r_4$ [G].
   e. Accumulate the result [S1, unofficial].
3. Post-processing:
   a. Power the accumulator to 1.0 (identity operation, kept as per source) [S1, unofficial].
   b. Divide by $N$.
   c. Multiply by 20.0.
   d. Clamp to $[0, 1]$. Let this be $S_{raw}$ [S1, unofficial].
4. Compute final shadow contribution $S_{final}$:
   $$ S_{final} = \text{clamp}\left( \frac{\text{mix}(1.0 - S_{raw}, S_{raw}, 1.2)}{1.3} \right) $$
   where $\text{mix}(a, b, t) = a + t(b-a)$ is a standard linear interpolation function [G].
5. Use $S_{final}$ in the shading equation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def volumetric_soft_shadowing(p, light_dir, volume_sampler, light_radius, num_samples=10):
    """Estimates soft shadows in volume by sampling random directions towards the light [S1, unofficial]."""
    accumulated = 0.0
    
    for _ in range(num_samples):
        r1 = random.random()
        r2 = random.random()
        r3 = random.random()
        r4 = random.random()
        
        # Generate random direction as per source heuristic
        x = -1.0 + light_dir.x * r1
        y = light_dir.y + r2 * light_dir.z
        z = -1.0 + 2.0 * r3
        
        length = math.sqrt(x*x + y*y + z*z)
        if length > 1e-6:
            norm_x, norm_y, norm_z = x/length, y/length, z/length
        else:
            norm_x, norm_y, norm_z = 0.0, 0.0, 1.0
            
        # Scale by random radius factor
        dir_x, dir_y, dir_z = norm_x * r4, norm_y * r4, norm_z * r4
        
        # Sample volume at position + randomDirection * uLightRadious
        sample_pos = (p[0] + dir_x * light_radius, p[1] + dir_y * light_radius, p[2] + dir_z * light_radius)
        volume_val = volume_sampler.sample_density(sample_pos)
        
        # Calculate volumeShadowSample as sample * 0.2
        volume_shadow_sample = volume_val * 0.2
        
        # Accumulate: sample * volumeShadowSample * pow(length(randomDirection), 1.0)
        # length(randomDirection) is r4
        accumulated += volume_val * volume_shadow_sample * r4
        
    # Post-processing
    if num_samples > 0:
        accumulated = math.pow(accumulated, 1.0)
        accumulated /= num_samples
        accumulated *= 20.0
        accumulated = max(0.0, min(1.0, accumulated))
        
        # mix(1.0 - accumulated, accumulated, 1.2)
        mix_val = (1.0 - accumulated) + 1.2 * (accumulated - (1.0 - accumulated))
        final_shadow = max(0.0, min(1.0, mix_val / 1.3))
    else:
        final_shadow = 1.0
        
    return final_shadow
```

**Edge Cases:**
- If `num_samples` is 0, return 1.0 (no shadow) [G].
- If `light_radius` is 0, shadows become hard (all samples at $\mathbf{p}$) [G].
- Precision issues may arise if `volume_val` is very small, leading to underflow in accumulation [G].

## Subtopics

### [Improved Global Illumination for Volume Rendering](8468-improved-global-illumination-for-volume-rendering.md)
Modifies the base method to generate soft shadows instead of hard shadows, preserving local details and incorporating global light visibility information. Choose when realistic global illumination with soft shadows is needed.

### [Projected Volumetric Shadows on Surfaces](16323-projected-volumetric-shadows-on-surfaces.md)
Projects the medium's density onto opaque geometry using a pre-computed volumetric shadow map, building on occlusion data from Volumetric Soft Shadowing. Choose when casting shadows from volume to surface is required.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths and Limitations:** Not given in the sources. [G]
- **When to use / not use:** Not given in the sources. [G]

## Background
The method originates from the `terier/vpt` project, an unofficial implementation of volume rendering techniques [S1, unofficial]. It is part of a family of local illumination methods for participating media, evolving from basic shadow ray casting to stochastic sampling for soft shadows [S1, unofficial]. Not given in the sources. [G]

## Sources
[S1] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
