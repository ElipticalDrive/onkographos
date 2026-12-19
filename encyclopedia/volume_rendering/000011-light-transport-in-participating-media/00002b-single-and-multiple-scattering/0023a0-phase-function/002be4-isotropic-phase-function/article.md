# Isotropic Phase Function
Also called: Isotropic Diffusion Phase Function

## Overview
The Isotropic Phase Function models light scattering in a participating medium where the probability of scattering into any direction is uniform, independent of the incoming light direction [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5]. It serves as the baseline symmetric scattering model, contrasting with anisotropic variants like the [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md) which bias scattering forward or backward [S2, unofficial][S4, unofficial]. While computationally trivial, it is physically unrealistic for most dense media such as clouds, which exhibit strong directional dependence [S1, unofficial].

## How it works
**Inputs:** Incoming direction $\omega_i$, outgoing direction $\omega_o$, and position $\mathbf{x}$ [S5].
**Outputs:** The phase function value $p(\omega_o, \omega_i)$, a scalar probability density [S5].

**Data Structures:**
The function is stateless and constant, requiring no per-particle or per-voxel data for the angular distribution [S5]. In implementation contexts, it may be wrapped in a class inheriting from a `Material` or `PhaseFunction` interface, storing a reference to a `Texture` for attenuation color, while the angular sampling logic remains constant [S5][S7, unofficial].

**Formula:**
The phase function is constant over the unit sphere $\mathbb{S}^2$:
$$
p(\omega_o, \omega_i) = \frac{1}{4\pi}
$$
Where:
*   $4\pi$ is the surface area of the unit sphere, ensuring normalization: $\int_{\mathbb{S}^2} p(\omega_o, \omega_i) d\omega_o = 1$ [S1, unofficial][S2, unofficial][S5].
*   The value is independent of $\omega_i$, $\omega_o$, and $\mathbf{x}$ [S5].

**Sampling Algorithm:**
To sample a scattered direction $\omega_o$ given an incoming direction $\omega_i$:
1.  Generate a random unit vector $\mathbf{v}$ uniformly distributed on the sphere [S7, unofficial].
2.  Set $\omega_o = \mathbf{v}$ [S7, unofficial].
    *   Note: Since the distribution is uniform, the incoming direction $\omega_i$ is irrelevant to the selection of $\omega_o$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_isotropic_phase_function(omega_in: tuple, u: tuple) -> tuple:
    """
    Samples the isotropic phase function.
    
    Args:
        omega_in: Incoming direction (unused in isotropic case).
        u: Random sample point (unused in isotropic case, as distribution is uniform).
        
    Returns:
        omega_out: The sampled outgoing direction as (x, y, z).
        pdf: The probability density value (1 / 4pi).
    """
    # Generate a uniform random direction on the unit sphere [G].
    u1 = random.random()
    u2 = random.random()
    theta = math.acos(1.0 - 2.0 * u1)
    phi = 2.0 * math.pi * u2
    x = math.sin(theta) * math.cos(phi)
    y = math.sin(theta) * math.sin(phi)
    z = math.cos(theta)
    omega_out = (x, y, z)
    
    # The PDF is constant for all directions on the sphere.
    pdf = 1.0 / (4.0 * math.pi)
    
    return omega_out, pdf
```

**Parameters:**
*   None. The function is fully defined by the constant $1/4\pi$ [S5].

**Edge Cases and Pitfalls:**
*   **Unrealism:** Real-world media like clouds, smoke, or skin exhibit anisotropy (preferential forward or backward scattering) [S1, unofficial][S4, unofficial].
*   **Normalization:** The factor $1/4\pi$ is critical for energy conservation; using an incorrect normalization will cause energy conservation errors [S2, unofficial].

## Subtopics

### Isotropic Scattering
A specific implementation variant often found in path tracers [S7, unofficial]. It treats the phase function as a material property that scatters incident light uniformly in all directions [S7, unofficial].
*   **Definition:** Scatters incident light uniformly in all directions, with attenuation determined by a spatial texture [S7, unofficial].
*   **Layout:** Class `Isotropic` inherits `Material`. Fields: `Texture *texture_`. Constructor: `explicit Isotropic(Texture *texture)` [S7, unofficial].
*   **Algorithm:** 1. Generate a random unit vector. 2. Create scattered ray from hit point with random direction. 3. Set attenuation to texture value at hit point. 4. Return true [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$. Sampling requires generating a random vector, which is constant time relative to scene complexity [S7, unofficial].
*   **Memory Complexity:** $O(1)$. No additional storage is needed for the phase function itself; if wrapped in a material class, it stores a pointer to a texture [S7, unofficial].
*   **Strengths:** Simplest possible scattering model; analytically normalized; no parameters to tune [S5].
*   **Limitations:** Physically inaccurate for most participating media except perhaps very sparse gases or idealized theoretical models [S1, unofficial][S3, unofficial].
*   **When to use:** Educational purposes, baseline comparisons, or simulating very sparse, non-interacting particles where directionality is negligible [S3, unofficial].
*   **When not to use:** Rendering media where directional scattering control is required [S4, unofficial][S6].

## Background
The isotropic phase function is the simplest solution to the normalization constraint of phase functions [S5]. The term "isotropic diffusion" is also used to describe this uniform redistribution of radiance [S6].

## Sources
[S1] "Volume Rendering for Developers" Group Read Part 1, https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S2] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S3] A real-time rendering method for high albedo anisotropic materials with multiple scattering, https://doi.org/10.48550/arxiv.2401.14051, fetched 2026-10-26 (unofficial)
[S4] [Graphics] Volume Rendering - GitHub Pages, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S5] 11.2 Phase Functions - pbr-book.org, https://pbr-book.org/3ed-2018/Volume_Scattering/Phase_Functions, fetched 2026-10-27
[S6] Scattering Phase Function, https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/Optis_UG_LAB/Optis/UG_Lab/scattering_phase_function_162669.html, fetched 2026-10-28
[S7] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
