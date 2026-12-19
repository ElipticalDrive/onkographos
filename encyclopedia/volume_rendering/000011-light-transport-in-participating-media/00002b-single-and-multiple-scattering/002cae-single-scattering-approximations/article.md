# Single Scattering Approximations

Also called: Single-scattering model, First-order scattering

## Overview
Single scattering approximations simplify the volume rendering integral by assuming that light undergoes at most one scattering event within the medium before reaching the viewer [S1]. This method treats in-scattered radiance as direct lighting from sources, effectively ignoring the recursive illumination of the medium [S1]. It sets itself apart from [Multiple Scattering Models](10687-multiple-scattering-models.md) by neglecting light that bounces more than once, making it suitable for optically thin or low-albedo volumes where deep shadowing and volumetric glow are negligible [S1, S2]. Unlike deterministic ray marching approaches [4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md] or precomputed analytical approximations [4188-single-scattering-approximation-with-precomputed-terms.md], the general class of single scattering approximations encompasses both stochastic and deterministic techniques that rely on this fundamental simplification of the Radiative Transfer Equation (RTE) [S1].

## How it works
The method solves the Radiative Transfer Equation (RTE) by neglecting the multiple scattering term $J_m(\mathbf{x})$ in the source radiance [S1]. The rendering process involves computing the single-scattering source radiance and then integrating this source along the view ray, accounting for extinction [S1].

**Inputs and Outputs**
*   **Inputs:**
    *   View ray origin $\mathbf{x}_0$ and direction $\boldsymbol{\omega}$ [G].
    *   Medium properties: extinction coefficient $\kappa_t(\mathbf{x})$, emission coefficient $\kappa_e(\mathbf{x})$, and phase function $p(\boldsymbol{\omega}_o, \boldsymbol{\omega}_i)$ [S1].
    *   Light sources: positions, intensities, and directions [G].
    *   Background radiance $L(\mathbf{x}_0)$ from surfaces behind the volume [S1].
*   **Outputs:**
    *   Radiance $L(\mathbf{x})$ at the exit point of the volume [S1].

**Data Structures**
*   **Voxel Grid:** For deterministic methods (e.g., Kajiya and Von Herzen), the medium is represented by a voxel model storing $\kappa_t$, $\kappa_e$, and precomputed incident radiance $L_{ri}$ per voxel [S1].
*   **Shadow/Illumination Volumes:** For scan-line or ray-casting methods (e.g., Max, Nishita), geometric primitives define regions where light penetrates the volume [S1].

**Formulas**
The source radiance $J(\mathbf{x})$ is approximated by the single-scattering source radiance $J_{ss}(\mathbf{x})$ [S1]:

$$ J(\mathbf{x}) \approx J_{ss}(\mathbf{x}) = J_e(\mathbf{x}) + \int_{4\pi} L_{ri}(\mathbf{x}, \boldsymbol{\omega}_i) p(\boldsymbol{\omega}_o, \boldsymbol{\omega}_i) d\omega_i $$

Where:
*   $J_e(\mathbf{x})$ is the emission term [S1].
*   $L_{ri}(\mathbf{x}, \boldsymbol{\omega}_i)$ is the incident radiance arriving at $\mathbf{x}$ from direction $\boldsymbol{\omega}_i$ (typically from light sources) [S1].
*   $p(\boldsymbol{\omega}_o, \boldsymbol{\omega}_i)$ is the phase function describing the probability of scattering from $\boldsymbol{\omega}_i$ to the outgoing direction $\boldsymbol{\omega}_o$ [S1].
*   $d\omega_i$ is the differential solid angle [S1].

The final radiance $L(\mathbf{x})$ along the view ray from $\mathbf{x}_0$ to $\mathbf{x}$ is computed by integrating the source radiance weighted by transmittance [S1]:

$$ L(\mathbf{x}) = \tau(\mathbf{x}_0, \mathbf{x}) L(\mathbf{x}_0) + \int_{\mathbf{x}_0}^{\mathbf{x}} \tau(\mathbf{u}, \mathbf{x}) \kappa_t(\mathbf{u}) J_{ss}(\mathbf{u}) d\mathbf{u} $$

Where:
*   $\tau(\mathbf{x}_0, \mathbf{x}) = e^{-\int_{\mathbf{x}_0}^{\mathbf{x}} \kappa_t(\mathbf{v}) d\mathbf{v}}$ is the transmittance from $\mathbf{x}_0$ to $\mathbf{x}$ [S1].
*   $\tau(\mathbf{u}, \mathbf{x})$ is the transmittance from the scattering point $\mathbf{u}$ to the observation point $\mathbf{x}$ [S1].
*   $\kappa_t(\mathbf{u})$ is the extinction coefficient at $\mathbf{u}$ [S1].

**Steps**
1.  **Compute Incident Radiance ($L_{ri}$):** For each point $\mathbf{u}$ in the volume (or voxel), determine the radiance arriving from all light sources. This may involve ray tracing from the light source to the volume or using shadow volumes [S1].
2.  **Compute Single-Scattering Source ($J_{ss}$):** Evaluate the integral of incident radiance weighted by the phase function at each point $\mathbf{u}$ [S1].
3.  **Integrate Along View Ray:**
    *   Initialize accumulated radiance $L_{acc} = 0$ and transmittance $T = 1$ [G].
    *   Sample points $\mathbf{u}$ along the view ray from $\mathbf{x}_0$ to the volume exit [G].
    *   For each sample:
        *   Calculate transmittance from the previous sample to the current sample [G].
        *   Update accumulated radiance: $L_{acc} += T \cdot \kappa_t(\mathbf{u}) \cdot J_{ss}(\mathbf{u}) \cdot \Delta u$ [S1].
        *   Update transmittance: $T *= e^{-\kappa_t(\mathbf{u}) \Delta u}$ [S1].
    *   Add background contribution: $L_{acc} += T \cdot L(\mathbf{x}_0)$ [S1].
4.  **Output:** Return $L_{acc}$ as the final pixel color [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def normalize(v):
    l = math.sqrt(dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0.0, 0.0, 0.0)
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def scale(a, s): return (a[0]*s, a[1]*s, a[2]*s)
def exp(x): return math.exp(x)

def ray_aabb_intersect(origin, direction, aabb_min, aabb_max):
    """Standard ray-AABB intersection returning (t_min, t_max)."""
    t_min = (aabb_min[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    t_max = (aabb_max[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    if t_min > t_max: t_min, t_max = t_max, t_min
    for i in range(1, 3):
        t1 = (aabb_min[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf')
        t2 = (aabb_max[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf')
        if t1 > t2: t1, t2 = t2, t1
        if t1 > t_min: t_min = t1
        if t2 < t_max: t_max = t2
    return t_min, t_max

def compute_transmittance_ray(origin, direction, volume, target_dist, steps=50):
    """[G] Standard front-to-back march to compute transmittance along a ray segment."""
    dt = target_dist / steps
    T = 1.0
    for _ in range(steps):
        pos = add(origin, scale(direction, dt))
        kappa = volume.get_extinction(pos)
        T *= exp(-kappa * dt)
        origin = pos
    return T

def get_background_radiance(origin, direction):
    """[G] Standard technique: trace ray to scene geometry or return zero."""
    return (0.0, 0.0, 0.0)

def single_scattering_approximation(view_ray_origin, view_ray_direction, volume, lights, aabb_min, aabb_max):
    """
    Computes radiance along a view ray using single scattering approximation.
    """
    t_min, t_max = ray_aabb_intersect(view_ray_origin, view_ray_direction, aabb_min, aabb_max)
    if t_max <= t_min or t_max < 0:
        return get_background_radiance(view_ray_origin, view_ray_direction)

    num_samples = 100
    step_size = (t_max - t_min) / num_samples
    accumulated_radiance = [0.0, 0.0, 0.0]
    transmittance = 1.0

    for i in range(num_samples):
        t = t_min + i * step_size
        u = add(view_ray_origin, scale(view_ray_direction, t))

        kappa_t = volume.get_extinction(u)
        kappa_e = volume.get_emission(u)

        j_ss = kappa_e

        for light in lights:
            light_dir = normalize(add(light.position, scale(u, -1.0)))
            light_to_u_dist = math.sqrt(dot(add(light.position, scale(u, -1.0)), add(light.position, scale(u, -1.0))))
            light_to_u_T = compute_transmittance_ray(u, light_dir, volume, light_to_u_dist)
            l_ri = scale(light.intensity, light_to_u_T)
            phase = volume.get_phase_function(view_ray_direction, light_dir)
            j_ss = add(j_ss, scale(l_ri, phase))

        accumulated_radiance = add(accumulated_radiance, scale(j_ss, transmittance * kappa_t * step_size))
        transmittance *= exp(-kappa_t * step_size)

        if transmittance < 1e-6:
            break

    bg = get_background_radiance(view_ray_origin, view_ray_direction)
    return add(accumulated_radiance, scale(bg, transmittance))
```

**Parameters**
*   **Number of Samples:** Not given in the sources. Depends on resolution and density [G].
*   **Phase Function:** Not given in the sources. Typically isotropic or Henyey-Greenstein depending on the medium [G].
*   **Albedo Threshold:** Single scattering is invalid when albedo $\Omega > 0.3$ [S1].

**Edge Cases and Pitfalls**
*   **High Albedo:** Single scattering is not valid for clouds because of their high albedo (0.7–0.9 for cumulus and stratus) [S1]. Blinn states that multiple scattering cannot be neglected when $\Omega > 0.3$ [S1].
*   **Optically Thick Media:** The method fails for dense media, rendering them dark and lifeless [S2].
*   **Boundary Conditions:** Analytic methods often assume no occlusion or boundary interactions [G].

## Subtopics

### [Single-scattering homogeneous volume rendering](1135-single-scattering-homogeneous-volume-rendering.md)
Solves the RTE for a single homogeneous medium with constant coefficients, ignoring multiple scattering. Choose for simple, uniform volumes like fog.

### [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md)
Uses stochastic distance sampling for point lights, reducing bias at the cost of noise. Choose for unbiased rendering of point-lit volumes.

### [Single-Scattering Atmosphere Rendering](3289-single-scattering-atmosphere-rendering.md)
Numerically integrates in-scattered light for a spherical atmosphere with a distant sun. Choose for sky rendering at altitude angles > 16 degrees.

### [Microflake Model](4739-microflake-model.md)
Represents anisotropic scattering in materials like fur using a statistical NDF of flake orientations. Choose for rendering anisotropic participating media.

### [Single Scattering Approximation](5566-single-scattering-approximation.md)
General simplification treating in-scattered radiance as direct lighting. Choose for efficient real-time rendering of optically thin media.

### [Analytical Single Scattering without Boundaries](7210-analytical-single-scattering-without-boundaries.md)
Closed-form solution for homogeneous media with point/spot lights, no occlusion. Choose for noise-free, real-time performance in simple scenes.

### [Real-Time Volumetric Shadows using 1D Min-Max Mipmaps](9426-real-time-volumetric-shadows-using-1d-min-max-mipmaps.md)
Uses 1D min-max mipmaps on shadow maps for parallel GPU processing. Choose for real-time volumetric shadows in complex scenes.

### [Differentiable Radiance Derivative Computation](10675-differentiable-radiance-derivative-computation.md)
Analytically computes radiance derivatives for optimizing volume density. Choose for differentiable rendering applications.

### [Multiple Scattering Models](10687-multiple-scattering-models.md)
Simulates light transport with multiple scattering events. Choose for dense media like clouds or smoke.

### [Optically Thin Approximation Correction](12649-optically-thin-approximation-correction.md)
Applies first-order corrections for self-absorption and secondary scattering. Choose for tomographic retrieval in low-density environments.

### [Indirect Single Scattering via Precomputed Integrals](20416-indirect-single-scattering-via-precomputed-integrals.md)
Precomputes angular integrals for real-time evaluation. Choose for real-time indirect single scattering.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Single scattering methods impose strong limitations on media and are often specific to the problem, making them difficult to adapt to general situations [S1].
*   **Strengths:** Efficient for optically thin media; no sampling noise in deterministic/analytic variants [S1, 7210-analytical-single-scattering-without-boundaries.md].
*   **Limitations:** Fails for dense, high-albedo media (e.g., clouds); renders them dark and lifeless [S2].
*   **When to Use:** Optically thin media, light haze, fog, or when performance is critical and multiple scattering is negligible [S1, S2].
*   **When Not to Use:** Dense clouds, smoke, or any medium with albedo $\Omega > 0.3$ [S1].

## Background
Single scattering approximations were among the first methods for realistic rendering of participating media [S1]. Blinn [11] was the first researcher to visualize participating media, solving the integral transport equation analytically for cloud layers and atmospheres with constant density and light sources at infinity [S1]. Willis [106] focused on flight simulators, assuming isotropic emission from media points [S1]. Kajiya and Von Herzen [41] extended Blinn's model for ray tracing using a voxel model, separating the computation of incident radiance and eye radiance [S1]. Max [54] introduced a scan-line method using shadow volumes for haze glow [S1]. Nishita et al. [62] used ray casting with shadow and illumination volumes, extending to spotlights [S1]. These methods are deterministic and often specific to the medium or problem, imposing strong limitations [S1].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
