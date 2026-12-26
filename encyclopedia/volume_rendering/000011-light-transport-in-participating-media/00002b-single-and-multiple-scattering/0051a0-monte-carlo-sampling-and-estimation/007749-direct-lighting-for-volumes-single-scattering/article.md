# Direct Lighting for Volumes (Single Scattering)

Also called: Single Scattering via Light Source Importance Sampling, Single scattering estimator

## Overview
This method calculates the contribution to ray radiance from direct illumination (single scattering) by importance sampling light sources [S1, unofficial]. It solves the failure of brute-force scattering sampling for small light sources by replacing low-probability scattering events with direct queries to light geometry [S1, unofficial]. The approach resembles a Kajiya-style path tracer for participating media [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Camera ray origin $\mathbf{x}$, direction $\omega$, medium scattering coefficient $\sigma_s(\mathbf{x})$, light source geometry and emission $L_e^0$, and a light sampling strategy defined by area PDF $p_A(\mathbf{z})$ [S1, unofficial].
*   **Output:** An unbiased estimator $g(\omega')$ for the single-scattered radiance $L^1(\mathbf{x}, \omega)$ [S1, unofficial].

**Data Structures**
*   Light source representation supporting area sampling, normal retrieval $n(\mathbf{z})$, and emission evaluation $L_e^0(\mathbf{z}, \omega')$ [G].
*   Medium representation supporting extinction/transmittance evaluation $\tau(\mathbf{x}, \mathbf{y})$ and scattering coefficient $\sigma_s(\mathbf{x})$ evaluation [G].

**Steps**
1.  **Sample Interaction Point:** Generate the first scattering point $\mathbf{x}'$ along the camera ray $\mathbf{x}$ using distance sampling [G].
2.  **Sample Light Source:** Generate a point $\mathbf{z}$ on the light source surface using the area-based PDF $p_A(\mathbf{z})$ [S1, unofficial].
3.  **Compute Direction:** Determine the direction $\omega'$ from $\mathbf{x}'$ to $\mathbf{z}$ [G].
4.  **Compute Transmittance:** Evaluate the transmittance $\tau(\mathbf{x}, \mathbf{z})$ from the camera origin to the light source point [S1, unofficial].
5.  **Convert PDF:** Convert the area-based PDF $p_A(\mathbf{z})$ to a solid-angle-based PDF $p_\sigma(\omega')$ relative to $\mathbf{x}'$ [S1, unofficial]:
    $$ p_\sigma(\omega') = p_A(\mathbf{z}) \frac{\|\mathbf{x}' - \mathbf{z}\|^2}{\langle \omega', n(\mathbf{z}) \rangle} $$
    where $n(\mathbf{z})$ is the surface normal at $\mathbf{z}$ and $\langle \cdot, \cdot \rangle$ denotes the dot product [S1, unofficial].
6.  **Evaluate Estimator:** Compute the single scattering estimator $g(\omega')$ [S1, unofficial]:
    $$ g(\omega') = \frac{\tau(\mathbf{x}, \mathbf{z}) \sigma_s(\mathbf{x}') f_p(\mathbf{x}', \omega, \omega') L_e^0(\mathbf{x}', \omega') \langle \omega', n(\mathbf{z}) \rangle}{p_A(\mathbf{z}) \|\mathbf{x}' - \mathbf{z}\|^2} $$
    where:
    *   $\tau(\mathbf{x}, \mathbf{z})$ is the transmittance from the camera ray origin $\mathbf{x}$ to the light source point $\mathbf{z}$ [S1, unofficial].
    *   $\sigma_s(\mathbf{x}')$ is the scattering coefficient at the interaction point [S1, unofficial].
    *   $f_p(\mathbf{x}', \omega, \omega')$ is the phase function evaluating scattering from direction $\omega'$ to $\omega$ [S1, unofficial].
    *   $L_e^0(\mathbf{x}', \omega')$ is the emitted radiance from the light source at $\mathbf{z}$ in direction $\omega'$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def estimate_single_scattering(ray_origin, ray_direction, medium, light_source):
    # 1. Sample distance to first interaction point x' along the camera ray [G]
    t = -math.log(random.uniform(1e-7, 1.0)) / medium.extinction_coefficient
    x_prime = ray_origin + ray_direction * t
    
    # 2. Sample a point z on the light source area [S1, unofficial]
    z, pdf_area = light_source.sample_area()
    
    # 3. Compute direction and squared distance from scattering point to light source [G]
    direction_to_light = (z - x_prime).normalized()
    distance_sq = (z - x_prime).length_squared()
    
    # 4. Compute transmittance from camera origin to light source point [S1, unofficial]
    tau_x_z = medium.transmittance(ray_origin, z)
    
    # 5. Evaluate phase function for scattering from direction_to_light to ray_direction [S1, unofficial]
    phase = medium.phase_function(x_prime, direction_to_light, ray_direction)
    
    # 6. Evaluate scattering coefficient at interaction point [S1, unofficial]
    sigma_s = medium.scattering_coefficient(x_prime)
    
    # 7. Evaluate emitted radiance from light source at z in direction_to_light [S1, unofficial]
    light_radiance = light_source.emission(z, direction_to_light)
    
    # 8. Compute normal at z [G]
    normal_z = light_source.normal(z)
    
    # 9. Compute dot product for solid angle conversion [S1, unofficial]
    dot_product = direction_to_light.dot(normal_z)
    
    # 10. Guard against division by zero for tangent surfaces or zero PDF [G]
    if pdf_area == 0.0 or dot_product == 0.0:
        return 0.0
        
    numerator = tau_x_z * sigma_s * phase * light_radiance * dot_product
    denominator = pdf_area * distance_sq
    
    return numerator / denominator
```

**Parameters**
*   $p_A(\mathbf{z})$: Area PDF of the light source sampler [S1, unofficial].

**Edge Cases**
*   **Zero Dot Product:** If the light surface is tangent to the ray from $\mathbf{x}'$ to $\mathbf{z}$, the solid angle conversion denominator becomes zero [G].
*   **Small Light Sources:** The method specifically targets small light sources where brute-force scattering sampling fails to produce meaningful samples [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Strengths:** Efficiently captures direct illumination from small, bright light sources [S1, unofficial].
*   **Limitations:** Only accounts for single scattering events [S1, unofficial].
*   **When to use:** Scenes with small, bright light sources where brute-force scattering sampling produces noisy results [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
This method was developed as part of volumetric path tracing techniques, drawing direct parallels to surface path tracing [S1, unofficial]. It addresses the limitation of "BRDF-only sampling" in volumes, which fails for small light sources [S1, unofficial]. The approach generalizes multiple importance sampling and Russian Roulette from surface path tracing to participating media [S1, unofficial].

## Sources
[S1] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
