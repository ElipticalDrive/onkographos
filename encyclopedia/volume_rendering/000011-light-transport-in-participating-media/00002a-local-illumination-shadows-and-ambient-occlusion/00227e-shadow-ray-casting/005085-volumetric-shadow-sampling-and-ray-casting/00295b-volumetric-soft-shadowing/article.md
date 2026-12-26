# Volumetric Soft Shadowing

Also called: Soft Shadows (Volumetric), Volumetric Shadowing

## Overview
Volumetric Soft Shadowing estimates soft shadows in participating media by sampling along random directions towards the light, weighting samples by local density and distance [S1, unofficial].

## How it works
**Inputs:**
- `position`: Current 3D point in the volume [S1, unofficial].
- `vLight`: Light direction components (x, y, z) [S1, unofficial].
- `uLightRadious`: Radius parameter scaling random offsets [S1, unofficial].
- `uNumShadowSamples`: Number of shadow samples per pixel [S1, unofficial].
- `uSoftShadowsContribution`: Previous shadow contribution state [S1, unofficial].
- `volume_sampler`: Function returning density at a given 3D coordinate [S1, unofficial].

**Outputs:**
- Updated `uSoftShadowsContribution` in the range [0, 1] [S1, unofficial].

**Data Structures:**
- `accumulatedShadowContribution`: A scalar accumulator initialized to 0.0 [S1, unofficial].

**Steps:**
1. **Initialize Accumulator:** Set `accumulatedShadowContribution` to 0.0 [S1, unofficial].
2. **Sample Loop:** Repeat `uNumShadowSamples` times:
   a. **Generate Random Direction:** Compute a perturbed direction vector using four independent uniform random numbers $r_1, r_2, r_3, r_4 \in [0, 1]$:
      `randomDirection = normalize(vec3(-1.0 + vLight.x * r1, vLight.y + r2 * vLight.z, -1.0 + 2.0 * r3)) * r4` [S1, unofficial].
   b. **Sample Volume:** Evaluate the density at the offset position `position + randomDirection * uLightRadious` [S1, unofficial].
   c. **Weight Contribution:** Calculate `volumeShadowSample` as `sample * 0.2` [S1, unofficial].
   d. **Accumulate:** Add to the accumulator: `accumulatedShadowContribution += sample * volumeShadowSample * pow(length(randomDirection), 1.0)` [S1, unofficial].
3. **Normalize Accumulator:** Apply post-loop scaling: power the accumulator to 1.0, divide by `uNumShadowSamples`, multiply by 20.0, and clamp to [0, 1] [S1, unofficial].
4. **Mix with Base Shadow:** Combine the normalized accumulator with the previous shadow state: `uSoftShadowsContribution = mix(1.0 - uSoftShadowsContribution, accumulatedShadowContribution, 1.2)` [S1, unofficial].
5. **Final Normalization:** Divide `uSoftShadowsContribution` by 1.3 and clamp to [0, 1] [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def mix(x, y, a):
    return x * (1.0 - a) + y * a

def clamp(v, mn, mx):
    return max(mn, min(mx, v))

def compute_volumetric_soft_shadow(position, vLight, uLightRadious, uNumShadowSamples, uSoftShadowsContribution, volume_sampler):
    accumulatedShadowContribution = 0.0
    for _ in range(uNumShadowSamples):
        r1 = random.random()
        r2 = random.random()
        r3 = random.random()
        r4 = random.random()
        raw_x = -1.0 + vLight[0] * r1
        raw_y = vLight[1] + r2 * vLight[2]
        raw_z = -1.0 + 2.0 * r3
        length_raw = math.sqrt(raw_x**2 + raw_y**2 + raw_z**2)
        dir_x = (raw_x / length_raw) * r4
        dir_y = (raw_y / length_raw) * r4
        dir_z = (raw_z / length_raw) * r4
        sample_pos = (position[0] + dir_x * uLightRadious,
                      position[1] + dir_y * uLightRadious,
                      position[2] + dir_z * uLightRadious)
        sample = volume_sampler(sample_pos)
        volumeShadowSample = sample * 0.2
        dir_length = r4
        accumulatedShadowContribution += sample * volumeShadowSample * dir_length
    accumulatedShadowContribution = accumulatedShadowContribution ** 1.0
    accumulatedShadowContribution = accumulatedShadowContribution / uNumShadowSamples * 20.0
    accumulatedShadowContribution = clamp(accumulatedShadowContribution, 0.0, 1.0)
    uSoftShadowsContribution = mix(1.0 - uSoftShadowsContribution, accumulatedShadowContribution, 1.2)
    uSoftShadowsContribution /= 1.3
    uSoftShadowsContribution = clamp(uSoftShadowsContribution, 0.0, 1.0)
    return uSoftShadowsContribution
```

**Parameters:**
- `uNumShadowSamples`: Number of shadow samples per pixel. Default: 10 [S1, unofficial].
- `uShadowsWeight`: Weight applied to the shadow contribution when mixing into the final color. Default: 0.54 [S1, unofficial]. (Note: This parameter is defined in the source notes but is not used in the provided accumulation steps.) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Volume Bounds:** If `uLightRadious` is large, sampled positions may fall outside the volume bounds, requiring boundary checks or clamping in the volume sampler [G].
- **Precision:** The mixing factor 1.2 and divisor 1.3 are empirical constants that may cause clipping if the accumulator exceeds expected ranges [S1, unofficial].
- **Zero Density:** If the volume is empty, the accumulator remains 0.0, resulting in no shadow contribution [S1, unofficial].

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
