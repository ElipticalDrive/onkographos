# Single Scatter Volume Rendering

Also called: Direct Volume Rendering with Single Scattering

## Overview
Single Scatter Volume Rendering computes the radiance arriving at a point along a view ray by integrating volumetric emission and light scattered exactly once from an external source, attenuated by volume transmittance [S1, unofficial][S2]. It sets itself apart from the full Volume Rendering Equation with Extinction and Inscattering by neglecting multiple scattering events, and from simple emission-absorption models by explicitly modeling external illumination interaction via a scattering phase function [S1, unofficial][S2].

## How it works
**Inputs:**
*   View ray defined by origin $\mathbf{x}_0$ and direction $\boldsymbol{\omega}$ (or $\hat{\mathbf{n}}$) [S2].
*   Volume density field $\kappa_d(\mathbf{x})$ (absorption coefficient) and $\kappa_s(\mathbf{x})$ (scattering coefficient) [S2].
*   Volumetric emission field $q(\mathbf{x}, \boldsymbol{\omega})$ [S2].
*   External light source: Single point or directional light with radiance $L_l$ and direction $\boldsymbol{\omega}_l$ [S2].
*   Scattering phase function $f_s$ (e.g., Henyey-Greenstein) [S2].
*   Surface reflection model $f_r$ (e.g., Blinn-Phong) and reflection indication function $R(\mathbf{x})$ [S2].
*   Deep Shadow Map (DSM) or shadow ray transmittance data for the light source [S1, unofficial].

**Outputs:**
*   Radiance $L(\mathbf{x}, \boldsymbol{\omega})$ or $L_1(\mathbf{x}, \hat{\mathbf{n}})$ accumulated along the ray [S1, unofficial][S2].

**Data Structures:**
*   **Volume Grid:** 3D array storing $\kappa_d$, $\kappa_s$, and $q$ [G]. Standard trilinear interpolation is used to sample these fields at arbitrary 3D coordinates [G].
*   **Deep Shadow Map (DSM):** A 2D texture or data structure storing the accumulated transmittance from the light source to the first opaque surface or boundary encountered along each light ray [G]. This allows $O(1)$ lookup of light attenuation for a given point and light direction, avoiding per-point shadow ray casting [S1, unofficial].

**Formulas:**
The total incoming radiance $L(\mathbf{x}, \boldsymbol{\omega})$ at point $\mathbf{x}$ from direction $\boldsymbol{\omega}$ is the sum of emission and single scattering contributions, attenuated by the transmittance from the ray start $\mathbf{x}_0$ to $\mathbf{x}$ [S2]:

$$
L(\mathbf{x}, \boldsymbol{\omega}) = \int_{\mathbf{x}_0}^{\mathbf{x}} \left( q(\mathbf{x}', \boldsymbol{\omega}) + \kappa_s(\mathbf{x}') f(\mathbf{x}', \boldsymbol{\omega}, \boldsymbol{\omega}_l) L_l(\mathbf{x}', \boldsymbol{\omega}_l) \right) T(\mathbf{x}', \mathbf{x}) \, d\mathbf{x}'
$$

Where:
*   $T(\mathbf{x}_1, \mathbf{x}_2)$ is the transmittance between points $\mathbf{x}_1$ and $\mathbf{x}_2$:
    $$
    T(\mathbf{x}_1, \mathbf{x}_2) = \exp \left( - \int_{\mathbf{x}_1}^{\mathbf{x}_2} (\kappa_d(\mathbf{x}) + \kappa_s(\mathbf{x})) \, d\mathbf{x} \right)
    $$
    [S2]
*   $f(\mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}_l)$ is the combined scattering/reflection function:
    $$
    f(\mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}_l) = R(\mathbf{x}) f_r(\mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}_l) + f_s(\mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}_l)
    $$
    [S2]
    *   $R(\mathbf{x})$: Reflection indication function (1 if surface reflection occurs, 0 otherwise) [S2].
    *   $f_r$: BRDF for surface reflections (e.g., Blinn-Phong) [S2].
    *   $f_s$: Phase function for volumetric scattering (e.g., Henyey-Greenstein) [S2].
*   $L_l(\mathbf{x}', \boldsymbol{\omega}_l)$ is the incident radiance from the light source at $\mathbf{x}'$, which may be attenuated by volumetric occlusion $T(\mathbf{x}', \mathbf{x}_l)$ before reaching the scattering point [S2].

For point lights and spot lights, the DSM simplifies, and the equation can be expressed in terms of distance $s$ along the view ray $\hat{\mathbf{n}}$ [S1, unofficial]:

$$
L_1(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty ds \, T(0, s, \mathbf{x}, \hat{\mathbf{n}}) \, b(\mathbf{x} - \hat{\mathbf{n}}s) \int d\Omega' \, P(\hat{\mathbf{n}}, \hat{\mathbf{n}}') \, DSM(\mathbf{x} - \hat{\mathbf{n}}s, \hat{\mathbf{n}}')
$$

Where $b$ is the scattering coefficient, $P$ is the phase function, and $T$ is transmissivity [S1, unofficial]. The transmissivity is defined as:

$$
T(s', s, \mathbf{x}, \hat{\mathbf{n}}) = \exp \left( - \int_0^{s-s'} ds'' \, c(\mathbf{x} - \hat{\mathbf{n}}s'') \right)
$$

where $c$ is the extinction coefficient [S1, unofficial].

**Parameters:**
*   **Phase Function:** Henyey-Greenstein, approximating Mie scattering [S2].
*   **Reflection Model:** Blinn-Phong [S2].
*   **Light Source:** Single point or directional light [S2].

**Algorithm (Ray Marching):**
Since analytical integration is intractable, numerical integration via ray marching is used [S2]. The ray is discretized into segments between sampling points $\mathbf{x}_{i-1}$ and $\mathbf{x}_i$ [S2]. Assuming optical parameters are piece-wise constant over each segment, the contribution is computed in closed form and accumulated iteratively [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def single_scatter_volume_rendering(ray_origin, ray_direction, ray_length, volume_data, light_source, num_samples):
    """
    Renders a single ray using single scatter volume rendering.
    
    Args:
        ray_origin: 3D vector, start of the view ray.
        ray_direction: 3D vector, direction of the view ray.
        ray_length: float, total length of the view ray in world units.
        volume_data: Object providing methods to sample kappa_d, kappa_s, q.
        light_source: Object providing position, direction, and radiance L_l.
        num_samples: Integer, number of steps along the ray.
        
    Returns:
        radiance: 3D vector, accumulated radiance.
    """
    radiance = [0.0, 0.0, 0.0]
    transmittance = 1.0
    delta_s = ray_length / num_samples

    for i in range(num_samples):
        t = (i + 0.5) * delta_s
        x = ray_origin + ray_direction * t

        kappa_d = volume_data.sample_absorption(x)
        kappa_s = volume_data.sample_scattering(x)
        q = volume_data.sample_emission(x)

        kappa_ext = kappa_d + kappa_s
        T_seg = math.exp(-kappa_ext * delta_s)

        # Light attenuation from point x to light source using DSM [G]
        # Implementation details for DSM lookup not given in the sources.
        light_trans = 1.0  # Placeholder for DSM lookup [G]
        L_inc = light_source.radiance * light_trans

        # Combined scattering/reflection function [S2]
        # Phase function: Henyey-Greenstein [S2]
        cos_theta = max(-1.0, min(1.0, dot(ray_direction, light_source.direction)))
        g = 0.8  # Anisotropy factor [G]
        f_vol = (1.0 - g*g) / (4.0 * math.pi * math.pow(1.0 + g*g - 2.0*g*cos_theta, 1.5))

        # Reflection model: Blinn-Phong [S2]
        # Surface normal and reflection indicator logic not given in the sources [G]
        f_surf = 0.0
        R = 0.0
        f = R * f_surf + f_vol

        scattering_term = kappa_s * f * L_inc
        emission_term = q

        radiance[0] += (scattering_term[0] + emission_term[0]) * T_seg * transmittance
        radiance[1] += (scattering_term[1] + emission_term[1]) * T_seg * transmittance
        radiance[2] += (scattering_term[2] + emission_term[2]) * T_seg * transmittance

        transmittance *= T_seg

        if transmittance < 1e-4:
            break

    return radiance

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
```

**Edge Cases and Pitfalls:**
*   **Energy Conservation:** The phenomenological use of surface reflections $R(\mathbf{x})$ combined with volumetric scattering may violate energy conservation, leading to physically incorrect results [S2].
*   **Light Occlusion:** Accurate evaluation of light attenuation $T(\mathbf{x}', \mathbf{x}_l)$ requires a secondary integral or a precomputed structure like a Deep Shadow Map (DSM) [S2].
*   **Multiple Scattering:** This method ignores light scattered more than once [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Captures shadows and lit structures within the volume; computationally feasible compared to full multiple scattering [S1, unofficial][S2].
*   **Limitations:** Fails in highly scattering media (multiple scattering ignored); surface reflection component is phenomenological and may violate energy conservation [S2].
*   **When to Use:** Not given in the sources. [G]
*   **When Not to Use:** Not given in the sources. [G]

## Background
Single scatter volume rendering is derived from the zero-scatter solution $L_0$ plus the single-scatter solution $L_1$ of the radiative transfer equation [S1, unofficial]. It is widely used in scientific visualization and computer graphics for rendering participating media such as clouds, smoke, and biological tissues [S1, unofficial][S2]. The combination of volumetric scattering with surface-like reflections (Blinn-Phong) is a common heuristic to enhance visual perception of structures in SPH (Smoothed Particle Hydrodynamics) data and other volumetric datasets [S2].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S2] Stochastic Volume Rendering of Multi‐Phase SPH Data, https://www.semanticscholar.org/paper/a98c80b5342eb0c4831b04d269db596f39f0241e, fetched 2026-12-26
