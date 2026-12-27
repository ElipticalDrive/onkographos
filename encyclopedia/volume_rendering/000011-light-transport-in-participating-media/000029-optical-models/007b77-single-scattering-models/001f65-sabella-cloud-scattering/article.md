# Sabella Cloud Scattering

Also called: Sabella 88

## Overview
Sabella Cloud Scattering is a ray-casting method that generates cloud-like images illustrating internal structure by using an accurate light-scattering model to compute line integrals through volumetric data along view rays [S1, unofficial]. It addresses the limitation of contour surface representations by explicitly modeling light scattering within the cloud medium to reveal internal density variations [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A volumetric dataset representing cloud density or scalar fields; view rays traversing the data [S1, unofficial].
*   **Output:** A 2D image where each pixel color is the result of integrating radiance along the corresponding view ray [S1, unofficial].

**Data Structures**
The method operates on a volumetric grid representing the cloud data, sampled along view rays [S1, unofficial].

**Steps**
1.  Determine ray bounds $x_a, x_b$ within the volume [S1, unofficial].
2.  Compute direct transmission $L_{ri}$ using transmittance from $x_a$ to the viewpoint [S1, unofficial].
3.  Discretize the path $[x_a, x_b]$ into $N_{steps}$ segments [S1, unofficial].
4.  For each segment, sample $\kappa_s$, compute transmittance to the viewpoint, evaluate the scattering term $J_{ss}$, and accumulate the scattered radiance along the ray [S1, unofficial]. The process terminates when the ray exits the volume or the accumulated opacity along the ray equals one [S1, unofficial].
5.  Return $L_{out} = L_{ri} + L_{ss}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sabella_cloud_scattering(viewpoint, ray_direction, volume_grid, light_source, num_steps):
    # 1. Determine ray bounds within the volume
    xa, xb = volume_grid.intersect_ray(viewpoint, ray_direction)
    if xa is None or xb is None:
        return 0.0

    Da = math.dist(viewpoint, xa)
    Db = math.dist(viewpoint, xb)

    # 2. Compute direct transmission (Reduced Incident Radiance)
    tau_view = compute_transmittance(viewpoint, xa, volume_grid)
    L_in_direct = light_source.get_radiance(ray_direction)
    L_ri = L_in_direct * tau_view

    # 3. Compute Single-Scattering Radiance
    L_ss = 0.0
    step_size = (Db - Da) / num_steps

    for i in range(num_steps):
        Du = Da + i * step_size
        xu = [viewpoint[j] + ray_direction[j] * Du for j in range(3)]

        kappa_s = volume_grid.get_kappa_s(xu)
        if kappa_s == 0:
            continue

        # Compute transmittance from sample point to viewpoint
        tau_xu_view = compute_transmittance(viewpoint, xu, volume_grid)
        albedo = volume_grid.get_albedo(xu)

        # Evaluate scattering term J_ss
        J_ss_integral = compute_incident_scattering_term(xu, ray_direction, light_source, volume_grid.get_phase_function)
        J_ss = (albedo / (4 * math.pi)) * J_ss_integral

        contribution = tau_xu_view * kappa_s * J_ss * step_size
        L_ss += contribution

    return L_ri + L_ss

def compute_transmittance(p1, p2, volume_grid):
    dist = math.dist(p1, p2)
    if dist == 0:
        return 1.0

    samples = 10
    integral_kappa_t = 0.0
    step = dist / samples

    for i in range(samples):
        t = i * step
        pos = [p1[j] + (p2[j] - p1[j]) * (t / dist) for j in range(3)]
        kappa_t = volume_grid.get_kappa_t(pos)
        integral_kappa_t += kappa_t * step

    return math.exp(-integral_kappa_t)

def compute_incident_scattering_term(pos, view_dir, light_source, phase_func):
    # Direct evaluation for a single dominant light direction
    light_dir = light_source.get_direction(pos)
    L_in = light_source.get_intensity(pos)
    p_val = phase_func(view_dir, light_dir)
    return L_in * p_val
```

**Formulas**
The outgoing radiance $L_{out}(x, \boldsymbol{\omega})$ at viewpoint $x$ in direction $\boldsymbol{\omega}$ is the sum of direct transmission and single-scattered light:
$$ L_{out}(x, \boldsymbol{\omega}) = L_{ri}(x, \boldsymbol{\omega}) + L_{ss}(x, \boldsymbol{\omega}) $$
The transmittance from $x_0$ to $x_1$ along a path is:
$$ \tau(x_0, x_1) = e^{-\int_{D_1}^{D_0} \kappa_t(x_u) du} $$
where $D_0, D_1$ are distances from viewpoint $x$ to $x_0, x_1$ respectively, and $\kappa_t$ is the extinction coefficient [G]. The reduced incident radiance (direct transmission) is:
$$ L_{ri}(x, \boldsymbol{\omega}) = L_{in}(\boldsymbol{\omega}) \tau(x_a, x) $$
where $x_a$ is the entry point of the ray into the volume [G]. The single-scattering radiance is:
$$ L_{ss}(x, \boldsymbol{\omega}) = \int_{D_a}^{D_b} \tau(x_u, x) \kappa_s(x_u) J_{ss}(x_u, \boldsymbol{\omega}) du $$
where $x_a, x_b$ are entry/exit points, and $x_u$ is a point along the ray [G]. The scattering term is:
$$ J_{ss}(x_u, \boldsymbol{\omega}) = \frac{\Omega(x_u)}{4\pi} \int_{S^2} L_{in}(\boldsymbol{\omega}') p(\boldsymbol{\omega}, \boldsymbol{\omega}') d\boldsymbol{\omega}' $$
where $\Omega = \kappa_s / \kappa_t$ is the scattering albedo and $p$ is the phase function [G].

**Parameters**
*   **Early Termination Threshold:** Opacity = 1.0 [S1, unofficial].
*   **Scattering Model:** Described as "accurate" [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Early Termination:** The optimization of stopping when opacity reaches one is noted in the sources [S1, unofficial].
*   **Sampling Density:** The method is designed to show internal structure; insufficient sampling density may result in loss of this detail [S1, unofficial].

## Subtopics

### Volumetric Riley et al. Particle Scattering
A method for weather-field data based on particle scattering properties of constituent fields, translating input data to particle concentration and using volumetric transfer functions [S2]. It breaks light into three categories assuming a scattering angle $\theta$: unscattered light, central forward scattering ($0$ to $\theta/4$), and peripheral forward scattering ($\theta/4$ to $\theta/2$), each with respective transparencies [S2]. It calculates intensity attenuation or optical depth inside clouds as a function of particle extinction and concentration, and assumes the cloud is composed of water and ice particles with different phase functions applied to each [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Generates cloud-like images that illustrate internal structure, providing more detail than contour surfaces [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Sabella [Sabella 88] introduced this ray-casting method in 1988 [S1, unofficial]. It builds on the work of Blinn [Blinn 82], Kajiya [Kajiya 84], and Max [Max 86] [S1, unofficial]. The method operates within the [Single Scattering Models](15290-single-scattering-models.md) family and was developed to address the need for visualizing internal structures in volumetric data, specifically for cloud rendering, moving beyond contour surface representations [S1, unofficial].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
