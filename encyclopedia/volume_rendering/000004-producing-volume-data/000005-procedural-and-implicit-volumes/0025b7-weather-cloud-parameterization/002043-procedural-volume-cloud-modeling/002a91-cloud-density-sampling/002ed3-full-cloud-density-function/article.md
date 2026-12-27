# Full Cloud Density Function

## Overview
The Full Cloud Density Function is a procedural volume sampling method that synthesizes cloud density by combining a vertical atmospheric profile, a global horizontal coverage mask, and multi-scale noise functions [S1, unofficial]. It differs from sibling methods by explicitly blending a low-frequency coverage cubemap with high-frequency Worley noise and a vertical stratification profile [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point in world space (`point`), a Level of Detail parameter (`lod`), and scalar parameters `radius`, `cloud_scale`, `gradient`, `multiplier`, `threshold`, `detail_scale`, and `cap` [S1, unofficial].
*   **Output:** A single float representing the cloud density at the given point [S1, unofficial].

**Data Structures:**
*   `cover`: A 6×512×512 cubemap texture storing global cloud coverage [S1, unofficial].
*   `cloud_profile`: A 1D array of 10 vertical profile values [S1, unofficial].
*   `perlin_octaves`: A function generating 3 octaves of 64×64×64 Perlin-Worley noise for horizontal shapes [S1, unofficial].
*   `cloud_octaves`: A function generating 5 octaves of 64×64×64 Worley noise for high-frequency detail [S1, unofficial].

**Formulas and Steps:**
1.  **Horizontal Noise Generation:** Compute base horizontal noise using Perlin-Worley octaves [S1, unofficial]. The input is normalized and scaled:
    $$ \text{clouds} = \text{perlin\_octaves}\left(\frac{\text{normalize}(\text{point}) \times \text{radius}}{\text{cloud\_scale}}\right) $$
    [S1, unofficial]
2.  **Vertical Profile Sampling:** Sample the vertical atmospheric profile based on the point's position:
    $$ \text{profile} = \text{cloud\_profile}(\text{point}) $$
    [S1, unofficial]
3.  **Coverage Masking:** Sample the global coverage cubemap and combine it with the horizontal noise:
    $$ \text{cover\_sample} = \text{texture}(\text{cover}, \text{point}).r \times \text{gradient} + \text{clouds} \times \text{multiplier} - \text{threshold} $$
    [S1, unofficial]
4.  **Base Density Calculation:** Multiply the coverage sample by the vertical profile:
    $$ \text{base} = \text{cover\_sample} \times \text{profile} $$
    [S1, unofficial]
5.  **High-Frequency Detail:** Generate high-frequency noise using Worley octaves:
    $$ \text{noise} = \text{cloud\_octaves}\left(\frac{\text{point}}{\text{detail\_scale}}, \text{lod}\right) $$
    [S1, unofficial]
6.  **Remapping and Clamping:** Remap the high-frequency noise based on the base density and clamp the result:
    $$ \text{density} = \text{clamp}\left(\text{remap}(\text{noise}, 1 - \text{base}, 1.0, 0.0, \text{cap}), 0.0, \text{cap}\right) $$
    [S1, unofficial]
    The `remap` function performs linear interpolation:
    $$ \text{remap}(v, \text{orig\_min}, \text{orig\_max}, \text{new\_min}, \text{new\_max}) = \text{new\_min} + \frac{v - \text{orig\_min}}{\text{orig\_max} - \text{orig\_min}} \times (\text{new\_max} - \text{new\_min}) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remap(value, orig_min, orig_max, new_min, new_max):
    if orig_max == orig_min:
        return new_min
    return new_min + (value - orig_min) / (orig_max - orig_min) * (new_max - new_min)

def cloud_density(point, lod, radius, cloud_scale, gradient, multiplier, threshold, detail_scale, cap, cover, cloud_profile_func, perlin_octaves_func, cloud_octaves_func):
    clouds = perlin_octaves_func(normalize(point) * radius / cloud_scale)
    profile = cloud_profile_func(point)
    cover_r = cubemap_sample(cover, point).r  # Standard cubemap lookup [G]
    cover_sample = cover_r * gradient + clouds * multiplier - threshold
    base = cover_sample * profile
    noise = cloud_octaves_func(point / detail_scale, lod)
    density = clamp(remap(noise, 1.0 - base, 1.0, 0.0, cap), 0.0, cap)
    return density
```

**Parameters:**
*   `radius`: Scaling factor for horizontal noise normalization. Not given in the sources.
*   `cloud_scale`: Scales the horizontal noise frequency. Not given in the sources.
*   `gradient`: Multiplier for the coverage mask. Not given in the sources.
*   `multiplier`: Multiplier for the horizontal noise. Not given in the sources.
*   `threshold`: Offset subtracted from the coverage sample. Not given in the sources.
*   `detail_scale`: Scales the high-frequency noise. Not given in the sources.
*   `cap`: Maximum density value. Not given in the sources.
*   `powder_decay`: Used in the powder effect for scattered light. Not given in the sources.

**Edge Cases and Pitfalls:**
*   Division by zero in `remap` if `orig_max == orig_min` (i.e., `base == 0.0`) [G]. The pseudocode handles this by returning `new_min` [G].
*   The source notes that clamping for the cover sample noise was removed in an update, implying that raw `cover_sample` values might be negative or exceed expected ranges before the final clamp [S1, unofficial].

## Subtopics

### [Realistic Cloud Density Slicing](8288-realistic-cloud-density-slicing.md)
Realistic Cloud Density Slicing computes cloud density by combining vertical atmospheric profiles with horizontal footprints and noise-based structural variations. It generates visually distinct cloud layers for specific types (Cirrus through Cumulonimbus) within a unified procedural framework. The method separates vertical stratification using Gaussian profiles from horizontal structure modulated by type-specific noise functions.

### [Sabella's Density Emitter](10374-sabella-s-density-emitter.md)
Sabella's Density Emitter is a volume rendering technique that models the density of particles as a continuous function rather than discrete entities, allowing for varying light intensity along a ray. It distinguishes itself from Blinn’s fixed-intensity method by introducing a density-dependent emission term, where the brightness contribution of each sample is modulated by the local density value.

### Density Union for Cloud Patterns
Interesting cloud patterns are obtained by taking the union of density parcels in the overlapping regions [S2]. This approach is part of a Lagrangian-based technique that can easily deal with the effects of wind and parcel-obstacle collision [S2].

## Operating characteristics
*   **Time Complexity:** The method involves multiple noise evaluations and texture lookups [S1, unofficial]. The source reports 28.5 frames per second at 640×480 resolution on an AMD Ryzen 7 4700U [S1, unofficial].
*   **Memory Complexity:** Uses a 6×512×512 cubemap for cover, 10 values for vertical profile, and noise volumes of 64×64×64 [S1, unofficial].
*   **Strengths:** Produces realistic and distributed cloud cover with few parcels (e.g., 14 parcels in experiments) [S2]. Easily handles wind and obstacle effects [S2].
*   **Limitations:** Rendering without finite difference normals is significantly faster, but normals may improve quality [S2]. The physics computation (area exposed to implicit environment) is expensive [S2].

## Background
The technique is detailed in a blog post on procedural volumetric cloud rendering [S1, unofficial]. The method combines techniques from procedural noise generation and atmospheric profiling [S1, unofficial]. The concept of using density parcels and their union for cloud patterns originates from research on real-time landscape-size convective clouds simulation [S2].

## Sources
[S1] Procedural Volumetric Clouds · Jan Wedekind, https://www.wedesoft.de/software/2023/05/03/volumetric-clouds/, fetched 2026-10-28 (unofficial)
[S2] Real-time Landscape-size Convective Clouds Simulation and Rendering, https://doi.org/10.2312/vriphys.20171078, fetched 2026-10-26
