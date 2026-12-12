# Light Ray Sampling

Also called: Light Ray Marching, Ray Marching with Light Sampling

## Overview
Light Ray Sampling is an iterative technique for computing direct illumination in participating media by marching along a ray segment to accurately capture light transmission and scattering, rather than evaluating density only at intersection points [S1, unofficial]. It calculates the amount of light reaching a sample point by stepping along the light direction to the source, accumulating density, and applying phase functions [S2, unofficial]. It sets itself apart from standard shadow ray casting by discretizing the volume path into segments to account for internal scattering and attenuation variations [S1, unofficial].

## How it works
**Inputs:**
- Volume density field accessed via `getDensity` [S2, unofficial].
- Light source direction `sunDirection` and position (for distance calculation) [S2, unofficial].
- Shading point `p` [S2, unofficial].
- View direction (for powder effect/phase function) [G].
- Number of light steps `STEPS_LIGHT` [S2, unofficial].
- Extinction coefficient $\sigma_T$ [S2, unofficial].
- Light source color `lightColor` [G].

**Outputs:**
- Accumulated inscatter color contribution (RGBA vector) [S1, unofficial].

**Data Structures:**
- `lightRayDensity`: Floating-point accumulator for integrated density [S2, unofficial].
- `stepL`: Floating-point step size along the light ray [S2, unofficial].
- `distToStart`: Floating-point distance from shading point to light source start, initialized to `0.0` [S2, unofficial].

**Steps:**
1. **Calculate Light Ray Distance:** Determine the distance from the shading point `p` to the light source (e.g., sun) using AABB intersection [S2, unofficial]. Initialize `distToStart = 0.0` [S2, unofficial].
2. **Calculate Step Size:** Compute the step size for the light ray march:
   $$ stepL = \frac{lightRayDistance}{STEPS\_LIGHT} $$
3. **March and Accumulate Density:** Loop `STEPS_LIGHT` times [S2, unofficial]. For each step `j` from `0` to `STEPS_LIGHT - 1`:
   - Sample the position: $pos = p + sunDirection \times j \times stepL$ [S2, unofficial].
   - Get density: $\rho = getDensity(pos)$.
   - Accumulate density: $lightRayDensity += \rho$ [S2, unofficial].
4. **Scale Density:** Scale the accumulated density by the step size to approximate the path integral:
   $$ lightRayDensity *= stepL $$
   *(Note: Source [S1, unofficial] suggests sampling a random position along the segment for variance reduction, while [S2, unofficial] uses deterministic stepping. Both aim to accumulate density along the path.)* [S1, unofficial][S2, unofficial].
5. **Calculate Inscatter Color:** Compute the inscatter contribution using the accumulated density and the scattering angle $\theta$ (cosine of the angle between light direction and view direction):
   $$ inscatter = multipleOctaves(lightRayDensity, \cos\theta) $$
   *(Note: `multipleOctaves` is a standard procedural noise or phase function evaluation dependent on optical depth and angle [G].)* [S2, unofficial].
6. **Apply Powder Effect:** Modulate the result with a view-dependent attenuation:
   $$ result = mix(beersLaw \times 2.0 \times (1.0 - e^{-lightRayDensity \times 2.0 \times \sigma_T}), beersLaw, 0.5 + 0.5 \times \cos\theta) $$
   Where $beersLaw = e^{-lightRayDensity \times \sigma_T}$ [G].
7. **Accumulate:** Add the result to the final color buffer [S1, unofficial].

**Parameters:**
- `STEPS_LIGHT`: Number of steps along the light ray. Typical values depend on volume density; higher values reduce noise but increase cost [S2, unofficial].
- `sigma_T`: Extinction coefficient [S2, unofficial].
- `lightRayDistance`: Distance to the light source [S2, unofficial].

**Edge Cases:**
- **Zero Density:** If density is zero everywhere, transmission is `1.0`, and inscatter is `0` [G].
- **High Density:** Exponential terms may underflow to `0` [G].
- **Boundary Conditions:** Ensure `getDensity` handles out-of-bounds queries gracefully (e.g., returning `0`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_ray_sampling(p, sun_direction, view_direction, sigma_T, steps_light, light_color, density_field):
    # 1. Calculate distance to light source via AABB intersection [S2, unofficial]
    dist_to_start = 0.0
    light_ray_distance = ray_aabb_intersection(p, sun_direction)
    
    # 2. Calculate step size
    step_l = light_ray_distance / steps_light
    
    light_ray_density = 0.0
    
    # 3. March along the light ray and accumulate density
    for j in range(steps_light):
        pos = p + sun_direction * (j * step_l)
        light_ray_density += density_field(pos)
        
    # 4. Scale accumulated density by step size
    light_ray_density *= step_l
    
    # 5. Calculate inscatter color
    cos_theta = dot(sun_direction, view_direction)
    inscatter = multiple_octaves(light_ray_density, cos_theta)
    
    # 6. Apply powder effect
    beers_law = exp(-light_ray_density * sigma_T)
    term1 = beers_law * 2.0 * (1.0 - exp(-light_ray_density * 2.0 * sigma_T))
    w = 0.5 + 0.5 * cos_theta
    result_color = mix(term1, beers_law, w)
    
    # 7. Return accumulated color contribution
    return vec4(result_color * light_color, 1.0)

def ray_aabb_intersection(origin, direction):
    # Standard ray-AABB intersection returning distance to far plane [G]
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < 0.0 or origin[i] > 1.0:
                return 0.0
        else:
            t1 = (0.0 - origin[i]) / direction[i]
            t2 = (1.0 - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_max if t_max > t_min else 0.0

def multiple_octaves(optical_depth, cos_theta):
    # Standard procedural phase function approximation [G]
    return max(0.0, optical_depth * (1.0 + cos_theta))

def mix(a, b, w):
    return a * w + b * (1.0 - w)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def vec4(r, g, b, a):
    return (r, g, b, a)
```

## Subtopics

### [Light Color Transmission](10965-light-color-transmission.md)
Light Color Transmission is a technique for computing direct illumination in participating media by attenuating the light source's color as it travels through the volume to the shading point, and then modulating the material's appearance with that transmitted light color. It modifies the standard ray marching procedure to account for lights by multiplying material color by light color and attenuating light color by the volume material between the light and the ray march point. Choose this when the visual goal is to preserve the light source's color tint through the volume rather than just scattering intensity [G].

### [World-Lattice Sun Sampling](19311-world-lattice-sun-sampling.md)
World-Lattice Sun Sampling computes ambient room lighting by sampling a fixed world lattice of columns, ensuring that the lighting pattern does not resample or shift as the player walks, unlike viewer-centric sampling. It builds on Light Ray Sampling to handle direct sunlight contributions. Choose this for static or slowly moving scenes where consistent lighting patterns are required regardless of camera position [G].

### Sun Direction Sampling
Sun Direction Sampling is a method for handling distant light sources with a small angular diameter, modeled by irradiance and sampled uniformly within its cone [S3, unofficial]. It samples the sun direction uniformly within its defined angular cone and adds the sun's contribution to the camera's escaped radiance in addition to any environment sky contribution [S3, unofficial]. Choose this when simulating realistic sun shadows and highlights in a voxel-based renderer [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
- **Performance:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
- **Strengths:** Accurately captures internal scattering and transmission effects that simple shadow rays miss [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].

## Background
Not given in the sources [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] Volume Rendering Final Project (Longer), https://www.youtube.com/watch?v=j4tECzsy0CE, fetched 2026-10-27 (unofficial)
[S2] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
[S3] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
