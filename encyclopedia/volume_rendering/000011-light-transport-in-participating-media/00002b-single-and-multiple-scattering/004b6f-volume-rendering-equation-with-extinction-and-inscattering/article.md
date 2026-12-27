# Volume Rendering Equation with Extinction and Inscattering

Also called: Beer-Lambert with Inscattering, Physical Volume Model

## Overview
The Volume Rendering Equation with Extinction and Inscattering is a physically accurate volume rendering model that accounts for light attenuation (absorption and out-scattering) and light gain (emission and in-scattering) by integrating over the sphere of directions, replacing the simplified single-light-source approximation [S1, unofficial]. It solves the problem of accurate radiance transfer in participating media by decomposing the rendering equation into separate attenuation and augmentation terms [S1, unofficial]. It is distinguished from [Single Scattering Approximations](5340-single-scattering-approximations.md) by its general formulation for multiple scattering contributions, and from [No Scattering Model](#no-scattering-model) by its explicit inclusion of the in-scattering integral [G].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Position $\mathbf{x}$ along the view ray [G].
    *   View direction $\boldsymbol{\omega}$ (unit vector, pointing from object to eye) [S1, unofficial].
    *   Light direction $\boldsymbol{\omega}'$ (unit vector, pointing from light source to particle) [S1, unofficial].
    *   Absorption coefficient $\sigma_a(\mathbf{x})$ ($m^{-1}$) [S1, unofficial].
    *   Scattering coefficient $\sigma_s(\mathbf{x})$ ($m^{-1}$) [S1, unofficial].
    *   Emission coefficient $\sigma_e(\mathbf{x})$ (radiance per unit length) [G].
    *   Phase function $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ (dimensionless, normalized) [S1, unofficial].
    *   Incident radiance $L(\mathbf{x}, \boldsymbol{\omega}')$ from the environment or light sources, attenuated through the volume [S1, unofficial].
    *   Transmittance $T(\mathbf{x}_0, \mathbf{x})$ from the camera origin $\mathbf{x}_0$ to $\mathbf{x}$ [G].
*   **Outputs:**
    *   Outgoing radiance $L_o(\mathbf{x}, \boldsymbol{\omega})$ at position $\mathbf{x}$ in direction $\boldsymbol{\omega}$ [G].

**Data Structures**
The method relies on scalar fields for coefficients ($\sigma_a, \sigma_s, \sigma_e$) and a function for the phase [G]. In implementation, these are typically accessed via trilinear interpolation from 3D textures or voxel grids [G]. A global density variable scales scattering and absorption coefficients uniformly across the volume [S1, unofficial]. The phase function is evaluated as a scalar value based on the angle between vectors [S1, unofficial].

**Formulas**
The total extinction coefficient $\sigma_t$ is the sum of absorption and scattering [S1, unofficial]:
$$ \sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x}) $$
The transmittance $T$ from point $\mathbf{x}_1$ to $\mathbf{x}_2$ along direction $\boldsymbol{\omega}$ is defined by the Beer-Lambert law [S1, unofficial]:
$$ T(\mathbf{x}_1, \mathbf{x}_2) = \exp \left( - \int_{\mathbf{x}_1}^{\mathbf{x}_2} \sigma_t(\mathbf{s}) \, d\mathbf{s} \right) $$
The in-scattering contribution $L_i(\mathbf{x}, \boldsymbol{\omega})$ at position $\mathbf{x}$ in view direction $\boldsymbol{\omega}$ is defined as the integral over the sphere of directions [S1, unofficial]:
$$ L_i(\mathbf{x}, \boldsymbol{\omega}) = \int_{\Omega} p(\boldsymbol{\omega}, \boldsymbol{\omega}') L(\mathbf{x}, \boldsymbol{\omega}') \, d\boldsymbol{\omega}' $$
The phase function $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ is normalized such that its integral over the sphere of directions equals 1 to conserve energy [S1, unofficial]. It depends on the angle $\theta$ between the view direction $\boldsymbol{\omega}$ and light direction $\boldsymbol{\omega}'$, typically computed via dot product and cosine [S1, unofficial].

**Parameters**
*   $\sigma_a$: Absorption coefficient. Represents the amount of light absorbed by the volume [S1, unofficial].
*   $\sigma_s$: Scattering coefficient. Represents the probability of light scattering outwards in random directions. It contributes to both energy loss (out-scattering) and energy gain (in-scattering) [S1, unofficial].
*   $\sigma_t$: Extinction coefficient. The sum of absorption and scattering coefficients, used in Beer's Law to compute transmission [S1, unofficial].
*   Density: A global scaling variable for scattering and absorption coefficients to adjust volume opacity uniformly [S1, unofficial].
*   Phase function output range: [0, 1] [S1, unofficial].

**Steps**
1.  **Compute Extinction:** Calculate $\sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x})$ at the current sample position [S1, unofficial].
2.  **Check Density:** If density is zero, add nothing to the result variable for this sample (no accumulated light, no in-scattering) [S1, unofficial].
3.  **Compute Transmittance:** Use $\sigma_t$ in the Beer's Law equation to compute the transmission value for the camera ray segment and the ray to the light source [S1, unofficial].
4.  **Compute In-Scattering:**
    a. Determine the incident radiance $L(\mathbf{x}, \boldsymbol{\omega}')$ from light directions, attenuated through the volume [S1, unofficial].
    b. Evaluate the phase function $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ based on the angle $\theta$ between view direction $\boldsymbol{\omega}$ and light direction $\boldsymbol{\omega}'$ using the dot product and cosine [S1, unofficial].
    c. Integrate over the sphere of directions: $L_i(\mathbf{x}, \boldsymbol{\omega}) = \int_{\Omega} p(\boldsymbol{\omega}, \boldsymbol{\omega}') L(\mathbf{x}, \boldsymbol{\omega}') \, d\boldsymbol{\omega}'$ [S1, unofficial].
5.  **Accumulate Radiance:** Add the contribution of the current sample to the total radiance, weighted by transmittance and step size [G].
6.  **Update Transmittance:** Update the accumulated transmittance from the camera to the current position: $T_{acc}(\mathbf{x}) = T_{acc}(\mathbf{s}) \times T(\mathbf{s}, \mathbf{x})$ [G].
7.  **Final Compositing:** After marching to the end of the volume or background, the final pixel color is $C = T_{acc}(\mathbf{x}_{end}) L_{bg} + L_{total}$ [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def volume_rendering_equation(ray_origin, ray_direction, sigma_a_field, sigma_s_field, sigma_e_field, light_intensities, light_positions):
    accumulated_radiance = 0.0
    accumulated_transmittance = 1.0

    step_size = 0.1
    max_distance = 100.0
    current_pos = ray_origin

    background_radiance = 0.05  # [G]

    while accumulated_transmittance > 0.001 and current_pos.distance(ray_origin) < max_distance:
        # 1. Sample volume properties at current position
        sigma_a = sample_field(sigma_a_field, current_pos)
        sigma_s = sample_field(sigma_s_field, current_pos)
        sigma_e = sample_field(sigma_e_field, current_pos)

        # 2. Compute extinction coefficient
        sigma_t = sigma_a + sigma_s

        # 3. Check density
        if sigma_t < 1e-6:
            current_pos += ray_direction * step_size
            continue

        # 4. Compute transmittance for this step
        transmittance_step = math.exp(-sigma_t * step_size)

        # 5. Compute In-Scattering
        in_scattering_radiance = 0.0
        for i in range(len(light_intensities)):
            light_direction = (light_positions[i] - current_pos).normalize()
            dist_to_light = current_pos.distance(light_positions[i])
            transmittance_to_light = math.exp(-sigma_t * dist_to_light)
            incident_radiance = light_intensities[i] * transmittance_to_light

            # Phase function p(omega, omega')
            cos_theta = dot(ray_direction, light_direction)
            phase = evaluate_phase_function(cos_theta)

            in_scattering_radiance += sigma_s * phase * incident_radiance

        # 6. Accumulate Radiance
        contribution = accumulated_transmittance * (sigma_e * step_size + in_scattering_radiance * step_size)
        accumulated_radiance += contribution

        # 7. Update accumulated transmittance
        accumulated_transmittance *= transmittance_step

        # 8. Advance ray
        current_pos += ray_direction * step_size

    final_radiance = accumulated_transmittance * background_radiance + accumulated_radiance
    return final_radiance

def sample_field(field, pos):
    """Returns scalar value at position from a 3D grid [G]."""
    return field[pos]  # Simplified grid access

def evaluate_phase_function(cos_theta):
    """Returns isotropic phase function value 1/(4*pi) [G]."""
    return 1.0 / (4.0 * math.pi)

def dot(v1, v2):
    return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z
```

**Edge Cases and Pitfalls**
*   **Zero Density:** If density is zero, no light is accumulated or in-scattered [S1, unofficial].
*   **Phase Function Normalization:** The phase function must be normalized such that its integral over the sphere of directions equals 1 to conserve energy [S1, unofficial].
*   **Precision:** Computing transmittance as `exp(-sigma_t * ds)` can suffer from precision issues if `sigma_t * ds` is very large or very small [G].
*   **In-Scattering Approximation:** The integral over the sphere of directions is computationally expensive. In practice, it is often approximated by sampling only direct light sources, neglecting indirect in-scattering [G].

## Subtopics

### [Volume Rendering (Single Scattering Stratified)](16671-volume-rendering-single-scattering-stratified.md)
This method renders participating media (fog, smoke, smog) by numerically integrating the radiance transfer equation along view rays using stratified sampling. It solves the problem of light attenuation and in-scattering in volumetric scenes by decomposing the rendering equation into separate attenuation and augmentation terms, estimating the latter via single scattering from direct light sources. It is distinguished from general single scattering methods by its use of stratified sampling to reduce variance in the 1D light transfer integral, and from multiple scattering methods by its neglect of indirect lighting contributions. See [Volume Rendering (Single Scattering Stratified)](16671-volume-rendering-single-scattering-stratified.md).

### No Scattering Model
A situation where the participating medium does not scatter (scattering = 0). An example is an explosion with high emission light where all types of scattering are neglected [S2, unofficial]. The rendering equation reduces to:
$$ L(\mathbf{x}, \boldsymbol{\omega}) = L(\mathbf{x}_0, \boldsymbol{\omega}) T(\mathbf{x}, \mathbf{x}_0) + \int_{\mathbf{x}_0}^{\mathbf{x}} \sigma_t(\mathbf{s}) L_{in}(\mathbf{s}, \boldsymbol{\omega}) T(\mathbf{x}, \mathbf{s}) \, d\mathbf{s} $$
When homogeneous non-emitting medium ($\sigma_a = \text{constant}$) and $L_e = 0$, the rendering equation reduces to:
$$ L(\mathbf{x}, \boldsymbol{\omega}) = L(\mathbf{x}_0, \boldsymbol{\omega}) \exp(-\sigma_a |\mathbf{x} - \mathbf{x}_0|) $$
[S2, unofficial].

### Single Scatter Volume Rendering
The volume rendering equation for single scattered light for any lighting type excluding volumetric lights, derived from the zero scatter solution $L_0$ plus single scatter $L_1$ [S3, unofficial].
$$ L_1(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty ds \, T(0, s, \mathbf{x}, \hat{\mathbf{n}}) \, b(\mathbf{x} - \hat{\mathbf{n}}s) \int d\Omega' \, P(\hat{\mathbf{n}}, \hat{\mathbf{n}}') \, DSM(\mathbf{x} - \hat{\mathbf{n}}s, \hat{\mathbf{n}}') $$
where $T$ is transmissivity, $b$ is scattering coefficient, $P$ is phase function, and $DSM$ is the deep shadow map [S3, unofficial].
Transmissivity is defined as:
$$ T(s', s, \mathbf{x}, \hat{\mathbf{n}}) \equiv \exp \left\{ - \int_{s'}^s ds'' \, c(\mathbf{x} - \hat{\mathbf{n}}(s - s'')) \right\} = \exp \left\{ - \int_0^{s-s'} ds'' \, c(\mathbf{x} - \hat{\mathbf{n}}s'') \right\} $$
where $c$ is extinction coefficient [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Physically accurate representation of light transport in participating media. Accounts for both attenuation and gain. [S1, unofficial]
*   **Limitations:** Computationally expensive due to the in-scattering integral. Single-scattering approximation (as commonly implemented) neglects indirect lighting, leading to dark shadows in dense media. [G]
*   **When to Use:** Real-time or offline rendering of fog, smoke, clouds, and other participating media where physical accuracy is desired. [G]
*   **When Not to Use:** When performance is critical and approximate effects (like [Single Scattering Approximations](5340-single-scattering-approximations.md)) are sufficient, or when multiple scattering is dominant and cannot be ignored. [G]

## Background
The Volume Rendering Equation with Extinction and Inscattering is derived from the Radiative Transfer Equation (RTE), a fundamental equation in physics describing the transport of energy through a medium [S1, unofficial]. It generalizes the Beer-Lambert law by including source terms for emission and in-scattering. [G] The model is widely used in computer graphics for rendering participating media such as fog, smoke, and clouds. [G] The specific formulation integrating over the sphere of directions is a standard approach in physically based rendering [S1, unofficial].

## Sources
[S1] "Volume Rendering for Developers" Group Read Part 1 [2023-03-30], https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S2] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S3] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
