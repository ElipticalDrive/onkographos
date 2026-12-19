# Single Scattering Model

Also called: Kajiya and Von Herzen model, RTE with single scattering, Single Scattering Radiance Transport, Single-Scattering Participating Media Rendering, Two-Pass Single Scattering

## Overview
The Single Scattering Model is an optical model for light transport in participating media that assumes photons undergo at most one scattering event before reaching the viewer [S1, S2, S3][S6, unofficial]. It solves the Radiative Transfer Equation (RTE) by decomposing outgoing radiance into reduced incident radiance (direct transmission) and single-scattering radiance [S1, S3][S6, unofficial].

## How it works
**Inputs:**
*   Viewpoint position $x$ [S3].
*   View direction $\boldsymbol{\omega}$ (unit vector) [S3].
*   Volume data containing extinction coefficient $\kappa_t(x)$, scattering coefficient $\kappa_s(x)$, and phase function $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ [S2, S3][S7, unofficial].
*   Light source providing incoming radiance $L_{in}(\boldsymbol{\omega}')$ for all directions $\boldsymbol{\omega}'$ [S3].

**Outputs:**
*   Outgoing radiance $L_{out}(x, \boldsymbol{\omega})$ [S3].

**Data Structures:**
*   **Volume Data:** Stores optical coefficients $\kappa_t(x) = \kappa_a(x) + \kappa_s(x)$, where $\kappa_a$ is absorption and $\kappa_s$ is scattering [S3].
*   **Phase Function:** A function or table $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ dependent on the scattering angle $\theta$ between $\boldsymbol{\omega}$ and $\boldsymbol{\omega}'$ [S7, unofficial].
*   **Light Source:** An object or function returning $L_{in}(\boldsymbol{\omega}')$ for any direction [S3].

**Parameters:**
*   $\kappa_t$: Extinction coefficient [S3].
*   $\kappa_s$: Scattering coefficient [S3].
*   $\Omega = \kappa_s / \kappa_t$: Scattering albedo, probability of scattering versus absorption [S1, S3].
*   $p(\boldsymbol{\omega}, \boldsymbol{\omega}')$: Phase function [S2][S7, unofficial].
*   $N_{steps}$: Number of integration steps along the view ray. Not given in the sources.

**Formulas:**
1.  **Transmittance:** The fraction of light transmitted from $x_0$ to $x_1$ along a path:
    $$ \tau(x_0, x_1) = e^{-\int_{D_1}^{D_0} \kappa_t(x_u) du} $$
    where $D_0, D_1$ are distances from viewpoint $x$ to $x_0, x_1$ respectively [S1, S3][S6, unofficial].
2.  **Reduced Incident Radiance (Direct Transmission):**
    $$ L_{ri}(x, \boldsymbol{\omega}) = L_{in}(\boldsymbol{\omega}) \tau(x_a, x) $$
    where $x_a$ is the entry point of the ray into the volume [S1, S3][S6, unofficial].
3.  **Single-Scattering Radiance:**
    $$ L_{ss}(x, \boldsymbol{\omega}) = \int_{D_a}^{D_b} \tau(x_u, x) \kappa_s(x_u) J_{ss}(x_u, \boldsymbol{\omega}) du $$
    where $x_a, x_b$ are entry/exit points, $D_a, D_b$ are their distances from $x$, and $x_u$ is a point along the ray [S1, S3][S6, unofficial].
4.  **Reduced Incident Radiance at Voxel (Scattering Term):**
    $$ J_{ss}(x_u, \boldsymbol{\omega}) = \frac{\Omega(x_u)}{4\pi} \int_{S^2} L_{in}(\boldsymbol{\omega}') p(\boldsymbol{\omega}, \boldsymbol{\omega}') d\boldsymbol{\omega}' $$
    This represents the light scattered into direction $\boldsymbol{\omega}$ from all incoming directions $\boldsymbol{\omega}'$ [S1][S6, unofficial].

**Algorithm Steps:**
1.  **Ray-Volume Intersection:** Determine entry point $x_a$ and exit point $x_b$ of the view ray from the volume boundary [S3]. If no intersection, return 0.
2.  **Compute Direct Transmission ($L_{ri}$):**
    *   Calculate transmittance $\tau(x_a, x)$ from entry point to viewpoint by integrating $\kappa_t$ along the segment $[x_a, x]$ [S1, S3][S6, unofficial].
    *   Retrieve $L_{in}(\boldsymbol{\omega})$ from the light source [S3].
    *   Compute $L_{ri} = L_{in}(\boldsymbol{\omega}) \cdot \tau(x_a, x)$ [S1, S3][S6, unofficial].
3.  **Compute Single-Scattering Radiance ($L_{ss}$):**
    *   Initialize $L_{ss} = 0$.
    *   Discretize the path from $x_a$ to $x_b$ into $N_{steps}$ segments of size $\Delta u = (D_b - D_a) / N_{steps}$ [S1][S6, unofficial].
    *   For each step $i$ from 0 to $N_{steps}-1$:
        *   Calculate position $x_u$ at distance $D_u$ from the viewpoint, where $D_u$ ranges from $D_a$ to $D_b$ [S3].
        *   Sample $\kappa_s(x_u)$ and $\Omega(x_u)$ from the volume data. If $\kappa_s(x_u) \approx 0$, skip to next step.
        *   Calculate transmittance $\tau(x_u, x)$ from $x_u$ to viewpoint by integrating $\kappa_t$ along $[x_u, x]$ [S1, S3][S6, unofficial].
        *   Compute $J_{ss}(x_u, \boldsymbol{\omega})$:
            *   **For Point/Parallel Lights:** Calculate directly. Let $\boldsymbol{\omega}'$ be the light direction. $J_{ss} = \frac{\Omega}{4\pi} L_{in}(\boldsymbol{\omega}') p(\boldsymbol{\omega}, \boldsymbol{\omega}')$ [S1][S6, unofficial].
            *   **For Environment Maps:** Use Monte Carlo integration or importance sampling to estimate $\int_{S^2} L_{in}(\boldsymbol{\omega}') p(\boldsymbol{\omega}, \boldsymbol{\omega}') d\boldsymbol{\omega}'$ [S1][S6, unofficial].
        *   Accumulate contribution: $L_{ss} \leftarrow L_{ss} + \tau(x_u, x) \cdot \kappa_s(x_u) \cdot J_{ss}(x_u, \boldsymbol{\omega}) \cdot \Delta u$ [S1, S3][S6, unofficial].
4.  **Final Radiance:** Return $L_{out} = L_{ri} + L_{ss}$ [S1, S3][S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def single_scattering_render(viewpoint, ray_direction, volume_grid, light_source):
    """
    Renders a single ray using the Single Scattering Model.
    
    Args:
        viewpoint: 3D position of the camera.
        ray_direction: Unit vector of the view ray.
        volume_grid: Data structure containing kappa_t, kappa_s, albedo, and phase function p.
        light_source: Object providing incoming radiance L_in(omega') for all directions.
        
    Returns:
        L_out: Float, the outgoing radiance at the viewpoint.
    """
    # 1. Determine ray bounds within the volume
    xa, xb = volume_grid.intersect_ray(viewpoint, ray_direction)
    if xa is None or xb is None:
        return 0.0

    Da = math.dist(viewpoint, xa)
    Db = math.dist(viewpoint, xb)

    # 2. Compute Reduced Incident Radiance (Direct Transmission)
    tau_view = compute_transmittance(viewpoint, xa, volume_grid)
    L_in_direct = light_source.get_radiance(ray_direction)
    L_ri = L_in_direct * tau_view

    # 3. Compute Single-Scattering Radiance
    L_ss = 0.0
    num_steps = 100
    step_size = (Db - Da) / num_steps

    for i in range(num_steps):
        # Sample at midpoint of each segment to avoid boundary bias
        Du = Da + (i + 0.5) * step_size
        xu = [viewpoint[j] + ray_direction[j] * Du for j in range(3)]

        kappa_s = volume_grid.get_kappa_s(xu)
        if kappa_s == 0:
            continue

        tau_xu_view = compute_transmittance(viewpoint, xu, volume_grid)
        albedo = volume_grid.get_albedo(xu)

        # J_ss represents the integral of incident radiance weighted by phase function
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
        t = (i + 0.5) * step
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

**Edge Cases and Pitfalls:**
*   **High Albedo/Density:** The model is invalid if the albedo or density is high, as multiple scattering becomes significant [S7, unofficial].
*   **Boundary Conditions:** Incorrect intersection detection leads to incorrect $x_a, x_b$ and thus wrong transmittance [S3].
*   **Numerical Precision:** Transmittance calculations involve exponentials of negative integrals; underflow to zero occurs in optically thick regions, requiring careful handling of $\kappa_t$ sampling density [S1, S3][S6, unofficial].

## Subtopics

### [Single Scattering Propagator](1299-single-scattering-propagator.md)
Models light transport with zero or exactly one scattering event, separating direct and singly-scattered light from indirect light. Distinguished by rigorous inclusion of volume attenuation and phase function integration, unlike the Utah Approximation which ignores occlusion.

### [Single Scattering (Blinn Model)](4581-single-scattering-blinn-model.md)
A particle-based model treating the medium as discrete independent scatterers. Distinguished from continuous density-based models by its particle-based brightness calculation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Efficient for low-density media like smoke or thin clouds where single scattering dominates [S3]. Computationally expensive for high-density media due to the need for many steps and potentially expensive $J_{ss}$ integration for environment lighting [S1][S6, unofficial].
*   **Strengths:** Physically accurate for thin media; differentiable, enabling gradient-based optimization for density reconstruction [S1, S3][S6, unofficial].
*   **Limitations:** Fails for dense media (clouds, fog) where multiple scattering is significant [S2][S7, unofficial].
*   **When to Use:** Smoke reconstruction, thin clouds, and low-density media where single scattering dominates [S3][S7, unofficial].
*   **When Not to Use:** Dense clouds, fog, or any scene with high albedo/density where multiple scattering is non-negligible [S2][S7, unofficial].

## Background
The Single Scattering Model was reviewed by Max (1995) as a standard optical model for light transport in volumes [S4, unofficial]. Kajiya and Von Herzen (1986) popularized the two-pass method for this model, computing illumination propagation and then scattering to the viewpoint [S7, unofficial]. The Heidelberg ray tracing model by Meinzer et al. applied this two-pass method to medical images [S7, unofficial]. Recent works in differentiable rendering have adopted this model for efficient fluid and smoke reconstruction due to its computational simplicity and differentiability [S1, S3][S6, unofficial].

## Sources
[S1] Physics-Based Differentiable Rendering for Efficient and Plausible Fluid Modeling from Monocular Video, https://doi.org/10.3390/e25091348, fetched 2026-10-26
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S3] A High-Efficiency Physics-Based Differentiable Renderer for Smoke Reconstruction, https://doi.org/10.26599/cvm.2026.9450546, fetched 2026-10-27
[S4] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S5] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S6] Physics-Based Differentiable Rendering for Efficient and ... - MDPI, https://www.mdpi.com/1099-4300/25/9/1348, fetched 2026-10-27 (unofficial)
[S7] Mathematical models for volume rendering and neutron transport, https://digital.library.unt.edu/ark:/67531/metadc1274949/?q=volume rendering equation, fetched 2026-10-28 (unofficial)
