# Volumetric Soft Shadowing

Also called: Soft Shadows (Volumetric), Volumetric Shadowing

## Overview
Volumetric Soft Shadowing estimates soft shadows in participating media by sampling along random directions towards the light, weighting samples by local density and distance [S1, unofficial].

## How it works
**Inputs:**
- Volume density field $V(\mathbf{x})$ [S1, unofficial].
- Light direction vector $\mathbf{l}$ (normalized) [S1, unofficial].
- Light radius parameter $R$ (scales random offsets) [S1, unofficial].
- Number of shadow samples $N$ (default 10) [S1, unofficial].
- Shadow weight parameter $W$ (default 0.54) [S1, unofficial].

**Outputs:**
- Soft shadow contribution factor $S \in [0, 1]$ for the current shading point [S1, unofficial].

**Data Structures:**
- Accumulator: A scalar value initialized to $0.0$ [S1, unofficial].

**Steps:**
1. **Initialize Accumulator:** Set $\text{acc} \leftarrow 0.0$ [S1, unofficial].
2. **Sample Loop:** Repeat $N$ times:
   a. **Generate Random Direction:** Compute a perturbed direction vector $\mathbf{d}$ using four independent uniform random numbers $r_1, r_2, r_3, r_4 \in [0, 1]$:
      $$ \mathbf{d} = \text{normalize}\left( \begin{bmatrix} -1.0 + l_x r_1 \\ l_y + r_2 l_z \\ -1.0 + 2.0 r_3 \end{bmatrix} \right) \cdot r_4 $$
      [S1, unofficial].
   b. **Sample Volume:** Evaluate the density at the offset position $\mathbf{p}_{\text{sample}} = \mathbf{p} + \mathbf{d} R$ [S1, unofficial]. Let $\rho = V(\mathbf{p}_{\text{sample}})$ [S1, unofficial].
   c. **Weight Contribution:** Compute the intermediate sample value $\text{volumeShadowSample} = \rho \cdot 0.2$ [S1, unofficial].
   d. **Accumulate:** Add to the accumulator: $\text{acc} \leftarrow \text{acc} + \rho \cdot \text{volumeShadowSample} \cdot \|\mathbf{d}\|$ [S1, unofficial].
3. **Normalize Accumulator:** Apply post-loop scaling: $\text{acc} \leftarrow \text{clamp}(\text{acc}^1 / N \cdot 20.0, 0.0, 1.0)$ [S1, unofficial].
4. **Mix with Base Shadow:** Combine the normalized accumulator with the previous shadow state $S_{\text{old}}$: $S_{\text{mixed}} = \text{mix}(1.0 - S_{\text{old}}, \text{acc}, 1.2)$ [S1, unofficial].
5. **Final Normalization:** Compute the output: $S = \text{clamp}(S_{\text{mixed}} / 1.3, 0.0, 1.0)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def mix(a, b, t):
    return a + t * (b - a)

def compute_volumetric_soft_shadow(p_current, volume_sampler, light_dir, light_radius, num_samples=10, old_shadow=0.0):
    """
    Computes soft shadow contribution for a point in a volume.
    
    Args:
        p_current: Current 3D position in volume.
        volume_sampler: Function V(x) returning density at x.
        light_dir: Normalized light direction vector (tuple/list of 3 floats).
        light_radius: Radius parameter for sampling spread.
        num_samples: Number of random samples (default 10).
        old_shadow: Previous shadow contribution state (default 0.0).
        
    Returns:
        float: Soft shadow contribution in [0, 1].
    """
    accumulator = 0.0
    
    for _ in range(num_samples):
        r1 = random.random()
        r2 = random.random()
        r3 = random.random()
        r4 = random.random()
        
        raw_x = -1.0 + light_dir[0] * r1
        raw_y = light_dir[1] + r2 * light_dir[2]
        raw_z = -1.0 + 2.0 * r3
        
        length_raw = math.sqrt(raw_x**2 + raw_y**2 + raw_z**2)
        norm_x, norm_y, norm_z = raw_x / length_raw, raw_y / length_raw, raw_z / length_raw
        
        dir_x, dir_y, dir_z = norm_x * r4, norm_y * r4, norm_z * r4
        dir_length = r4
        
        sample_pos = (p_current[0] + dir_x * light_radius,
                      p_current[1] + dir_y * light_radius,
                      p_current[2] + dir_z * light_radius)
        density = volume_sampler(sample_pos)
        
        volume_shadow_sample = density * 0.2
        accumulator += density * volume_shadow_sample * dir_length
        
    accumulator = accumulator ** 1.0
    accumulator = accumulator / num_samples * 20.0
    accumulator = max(0.0, min(1.0, accumulator))
    
    mixed = mix(1.0 - old_shadow, accumulator, 1.2)
    final_shadow = mixed / 1.3
    final_shadow = max(0.0, min(1.0, final_shadow))
    
    return final_shadow
```

**Parameters:**
- `uNumShadowSamples`: Number of shadow samples per pixel. Default: 10 [S1, unofficial].
- `uShadowsWeight`: Weight applied to the shadow contribution when mixing into the final color. Default: 0.54 [S1, unofficial]. (Note: This parameter is defined in the source notes but is not used in the provided accumulation steps.)

**Edge Cases and Pitfalls:**
- **Zero Density:** If the volume is empty, the accumulator remains $0.0$, resulting in no shadow contribution [S1, unofficial].
- **Large Light Radius:** If $R$ is very large, samples may fall outside the volume bounds, requiring boundary checks or clamping in the volume sampler [G].
- **Precision:** The mixing factor $1.2$ and divisor $1.3$ are empirical constants that may cause clipping if the accumulator exceeds expected ranges [S1, unofficial].

## Subtopics

### [Improved Global Illumination for Volume Rendering](8468-improved-global-illumination-for-volume-rendering.md)
Modifies the base method to generate soft shadows instead of hard shadows, preserving local details and incorporating global light visibility information. Choose when realism and depth perception are prioritized over raw speed.

### [Projected Volumetric Shadows on Surfaces](16323-projected-volumetric-shadows-on-surfaces.md)
Projects volumetric shadows onto opaque geometry using pre-computed shadow maps. Choose when casting shadows from volumes onto external surfaces is required.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
