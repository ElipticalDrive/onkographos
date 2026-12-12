# Refracted Ray Directions

Also called: Vector Snell's Law Refraction, refract

## Overview
Calculates the direction of a ray after it passes through a discrete interface between two media with different refractive indices, handling both entry and exit scenarios [S1, unofficial]. It differs from [Nested Raymarching for Refraction](1957-nested-raymarching-for-refraction.md) and [Piecewise evaluation of Snell's law](16699-piecewise-evaluation-of-snell-s-law.md) by treating the medium as homogeneous within the object and applying refraction only at the boundary, rather than integrating a gradient or recursively marching through nested volumes [S1, unofficial].

## How it works
**Inputs:**
- `ray`: Incident ray direction (normalized vector).
- `N`: Surface normal at the intersection point (normalized vector, pointing outward from the object surface).
- `ref`: Current refractive index of the medium the ray is traveling in.
- `n_obj`: Refractive index of the object being intersected.

**Outputs:**
- `direction_refracted`: The new ray direction after refraction (normalized vector).
- `ref_new`: The refractive index of the medium the ray is now traveling in.

**Data Structures:**
- Vectors are 3D floating-point vectors.
- Scalars are double-precision floats.

**Steps:**
1. Compute the dot product $s = \text{dot}(\text{ray}, N)$ [S1, unofficial].
2. Determine the relative refractive index $\mu$ and the indices $n_1, n_2$:
   - If the ray is entering the object ($s < 0$), set $n_1 = ref$, $n_2 = n_{obj}$, and $\mu = n_1 / n_2$ [S1, unofficial].
   - If the ray is exiting the object ($s > 0$), set $n_1 = n_{obj}$, $n_2 = ref$, and $\mu = n_1 / n_2$ [S1, unofficial]. The effective normal for the calculation becomes $-N$ [S1, unofficial].
3. Compute the dot product $c = \text{dot}(\text{ray}, N_{\text{eff}})$, where $N_{\text{eff}}$ is $N$ for entry and $-N$ for exit [S1, unofficial].
4. Calculate the intermediate variable $tmp = 1 - \mu^2 (1 - c^2)$ [S1, S2, unofficial].
5. Check for Total Internal Reflection (TIR): if $tmp < 0$, the ray undergoes TIR and does not refract [S1, S2, unofficial].
6. Calculate the refracted direction: $\text{direction\_refracted} = \sqrt{tmp} \cdot N_{\text{eff}} + \mu \cdot (\text{ray} - c \cdot N_{\text{eff}})$ [S1, S2, unofficial].
7. Normalize $\text{direction\_refracted}$ [S1, unofficial].
8. Update the current refractive index: $ref_{new} = n_2$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def refract(ray, N, ref, n_obj):
    """
    ray: incident ray direction (normalized)
    N: surface normal (normalized, outward)
    ref: current medium refractive index
    n_obj: object refractive index
    returns: (refracted_direction, new_ref_index) or None on TIR
    """
    s = dot(ray, N)
    
    if s > 0:
        # Exiting: ray goes from n_obj to ref
        n1 = n_obj
        n2 = ref
        mu = n1 / n2
        N_eff = -N  # Flip normal for exit interface [S1, unofficial]
    else:
        # Entering: ray goes from ref to n_obj
        n1 = ref
        n2 = n_obj
        mu = n1 / n2
        N_eff = N
        
    c = dot(ray, N_eff)
    tmp = 1.0 - mu * mu * (1.0 - c * c)
    
    if tmp < 0:
        return None  # Total internal reflection [S1, S2, unofficial]
        
    dir_ref = sqrt(tmp) * N_eff + mu * (ray - c * N_eff)
    dir_ref = normalize(dir_ref)
    return dir_ref, n2
```

**Edge Cases and Pitfalls:**
- **Total Internal Reflection:** If $tmp < 0$, the square root is invalid, indicating the angle of incidence exceeds the critical angle [S1, S2, unofficial]. The method must detect this and return a failure flag or handle reflection instead [S1, S2, unofficial].
- **Precision:** Near grazing angles, $tmp$ may be very close to 0. Use epsilon guards if necessary [G].
- **Normal Orientation:** The formula relies on consistent normal orientation. If $N$ is not the outward normal, the sign of $s$ and the resulting direction will be incorrect [G].

## Subtopics

### [Fresnel Reflection/Refraction](9067-fresnel-reflection-refraction.md)
Calculates the Fresnel reflectance for unpolarized light at an interface between two media with different indices of refraction. It determines the ratio of reflected to refracted light based on the angle of incidence, enabling realistic rendering of transparent and reflective surfaces. Unlike basic glass models that ignore angular dependence, this method produces characteristic darkening of glass sides at grazing angles and more accurate caustics beneath the object. It serves as the core weighting function for combining reflected and refracted ray contributions in path tracing and ray marching.

### [Piecewise evaluation of Snell's law](16699-piecewise-evaluation-of-snell-s-law.md)
An approximation technique for continuous refraction that repeatedly evaluates Snell's law at discrete steps along a ray path. It serves as a middle ground between constant refraction (single-step) and higher-order numerical integration (e.g., RK4) for rays traversing media with spatially varying refractive indices. Unlike [Refracted Ray Directions](3915-refracted-ray-directions.md), which handles discrete interfaces, this method approximates the curved trajectory within a gradient medium by treating it as a sequence of small, homogeneous slabs.

### [Thick Lens (Snell's Law Refraction)](21374-thick-lens-snell-s-law-refraction.md)
Models a thick lens using Snell's law at two spherical interfaces, accounting for lens thickness and curvature. It differs from thin lens approximations by explicitly computing ray propagation through the lens material volume.

### Ray Tracing with Refraction and Reflection
A general ray tracing scheme that handles both refraction and reflection at the air-glass-resin interface, improving upon earlier methods that only warped patterns or ignored attenuation changes along refracted segments [S3]. Initial TVAM works required placing the resin vial in a refractive-index matching bath to satisfy the straight ray assumption of the Radon transform, which is inconvenient [S3]. Earlier methods by Loterie et al. [2019] and Orth et al. [2021] warped computed patterns to account for refraction at the air-resin interface but were slightly inaccurate because they ignored changes in attenuation along the refracted ray segment [S3].

## Operating characteristics
- **Time Complexity:** $O(1)$ per interface intersection [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Exact solution for planar or spherical interfaces between homogeneous media. Computationally inexpensive [G].
- **Limitations:** Does not handle gradient-index (GRIN) media. Requires accurate surface normals [G]. Fails for total internal reflection without additional handling [S1, S2, unofficial].
- **When to use:** Rendering transparent objects with constant refractive indices (glass, water, plastic) [G].
- **When not to use:** Rendering atmospheric effects, heat haze, or GRIN lenses where refraction varies continuously [G].

## Background
Originated from standard geometric optics and Snell's Law [G]. Implementation details for ray tracing are provided in graphics programming repositories [S1, unofficial]. It is a fundamental building block for rendering transparent and refractive materials [G].

## Sources
[S1] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
[S2] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
[S3] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
