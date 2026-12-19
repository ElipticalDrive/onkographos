# Single Scattering Models
## Overview
Single Scattering Models are optical models for light transport in participating media that assume photons undergo at most one scattering event before reaching the viewer . They solve the Radiative Transfer Equation (RTE) by decomposing outgoing radiance into reduced incident radiance (direct transmission) and single-scattering radiance . This family is distinguished from the [Analytic Single Scattering Model](23350-analytic-single-scattering-model.md) by its general numerical integration approach rather than closed-form solutions for specific geometries .

## Shared principles
All methods in this family are derived from the conservation of energy for a differential cylinder of light passing through a medium [G]. They share the core definitions and mechanisms detailed in [Light transport in participating media](32-light-transport-in-participating-media.md) [G].

The outgoing radiance $L_{out}(x, \boldsymbol{\omega})$ at viewpoint $x$ in direction $\boldsymbol{\omega}$ is the sum of direct transmission and single-scattered light :
$$ L_{out}(x, \boldsymbol{\omega}) = L_{ri}(x, \boldsymbol{\omega}) + L_{ss}(x, \boldsymbol{\omega}) $$

**Transmittance:** The fraction of light transmitted from $x_0$ to $x_1$ along a path is:
$$ \tau(x_0, x_1) = e^{-\int_{D_1}^{D_0} \kappa_t(x_u) du} $$
where $D_0, D_1$ are distances from viewpoint $x$ to $x_0, x_1$ respectively, and $\kappa_t$ is the extinction coefficient .

**Reduced Incident Radiance (Direct Transmission):**
$$ L_{ri}(x, \boldsymbol{\omega}) = L_{in}(\boldsymbol{\omega}) \tau(x_a, x) $$
where $x_a$ is the entry point of the ray into the volume .

**Single-Scattering Radiance:**
$$ L_{ss}(x, \boldsymbol{\omega}) = \int_{D_a}^{D_b} \tau(x_u, x) \kappa_s(x_u) J_{ss}(x_u, \boldsymbol{\omega}) du $$
where $x_a, x_b$ are entry/exit points, and $x_u$ is a point along the ray .

**Scattering Term:**
$$ J_{ss}(x_u, \boldsymbol{\omega}) = \frac{\Omega(x_u)}{4\pi} \int_{S^2} L_{in}(\boldsymbol{\omega}') p(\boldsymbol{\omega}, \boldsymbol{\omega}') d\boldsymbol{\omega}' $$
where $\Omega = \kappa_s / \kappa_t$ is the scattering albedo and $p$ is the phase function .

**Algorithm:**
1. Determine ray bounds $x_a, x_b$ within the volume .
2. Compute direct transmission $L_{ri}$ using transmittance from $x_a$ to viewpoint .
3. Discretize path $[x_a, x_b]$ into $N_{steps}$ segments .
4. For each segment, sample $\kappa_s$, compute transmittance to viewpoint, evaluate scattering term $J_{ss}$, and accumulate $L_{ss}$ .
5. Return $L_{out} = L_{ri} + L_{ss}$ .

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
        Du = Da + i * step_size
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
    if dist == 0: return 1.0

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

## Subtopics

### [Single Scattering Model](1053-single-scattering-model.md)
The general numerical integration approach. It discretizes the path into $N_{steps}$ segments and accumulates contributions. Choose this for general volumes with arbitrary light sources.

### [Sabella Cloud Scattering](2029-sabella-cloud-scattering.md)
A ray-casting method for clouds that uses an accurate light-scattering model to compute line integrals. It distinguishes itself by explicitly modeling scattering to reveal internal density variations. Choose this for cloud rendering where internal structure is critical.

### [Gradient-guided single scattering approximation](11126-gradient-guided-single-scattering-approximation.md)
A GPU-based method that approximates single scattering on-the-fly using local gradients to guide scatter sample positions. It improves visual quality over local illumination models while maintaining interactive frame rates. Choose this for real-time rendering of multiple intersecting volumes.

### [Analytic Single Scattering Model](23350-analytic-single-scattering-model.md)
A real-time technique using explicit analytic integration for an isotropic point light in a homogeneous medium, implemented via lookup tables. It provides closed-form solutions for scattering integrals. Choose this for thin fog effects with point lights where performance is paramount.

## Background
The Single Scattering Model is a foundational optical model for participating media [G]. It serves as the basis for more complex approximations and is widely used in computer graphics for rendering fog, clouds, and smoke where multiple scattering is negligible or computationally prohibitive [G].

