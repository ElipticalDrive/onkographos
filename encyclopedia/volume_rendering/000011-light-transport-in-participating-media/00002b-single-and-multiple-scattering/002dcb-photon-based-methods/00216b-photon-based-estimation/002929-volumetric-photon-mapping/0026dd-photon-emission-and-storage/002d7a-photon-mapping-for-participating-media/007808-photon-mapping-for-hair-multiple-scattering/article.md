# Photon Mapping for Hair Multiple Scattering

Also called: 5D Photon Mapping, 5D photon mapping for hair, Hair Photon Mapping, Photon Mapping for Hair, Photon mapping approach for hair, Two-pass particle tracing and density estimation for hair, Volumetric Photon Mapping for Hair

## Overview
A physically accurate, two-pass method for rendering hair assemblies that simulates multiple scattering by generating a photon map via particle tracing and then ray tracing the hair geometry to compute direct illumination and look up indirect radiance from the map [S1]. It differs from traditional volumetric photon mapping by depositing photons uniformly along particle paths (rather than only at scattering events) to store radiance directly, and by using a 5D position-direction data structure to capture the strongly directional nature of light transport in hair, which remains anisotropic even after multiple interactions [S1].

## How it works
The method computes the outgoing radiance $L_o(x, \boldsymbol{\omega}_o)$ at a point $x$ on a hair fiber in direction $\boldsymbol{\omega}_o$ by separating the incident radiance into direct ($L_d$) and scattered/indirect ($L_s$) components [S1]:

$$
L_o(x, \boldsymbol{\omega}_o) = \int_{S^2} f_s(\boldsymbol{\omega}_i, \boldsymbol{\omega}_o) L_d(x, \boldsymbol{\omega}_i) \sin(\boldsymbol{\omega}_i, u) d\boldsymbol{\omega}_i + \int_{S^2} f_s(\boldsymbol{\omega}_i, \boldsymbol{\omega}_o) L_s(x, \boldsymbol{\omega}_i) \sin(\boldsymbol{\omega}_i, u) d\boldsymbol{\omega}_i
$$

where $f_s$ is the scattering function, $u$ is the fiber tangent, and $\sin(\boldsymbol{\omega}_i, u)$ is the sine of the angle between the incident direction and the fiber tangent [S1]. Both integrals are evaluated using Monte Carlo integration [S1].

### Inputs and Outputs
**Inputs:**
*   Hair geometry: A set of fibers, each modeled as a cylinder with a tangent vector $u$ at each point [S1].
*   Light sources: Defined by position and intensity [S1].
*   Camera: View parameters [S1].
*   Parameters:
    *   `Dirs`: Number of directions queried in the photon map per indirect illumination calculation. Typical values: 75 (Spot), 15 (Backlit), 20 (Frontlit) [S1].
    *   `Number`: Number of photons gathered per query. Typical values: 75 (Spot), 50 (Backlit), 50 (Frontlit) [S1].
    *   $w$: Directional weight parameter for photon selection. $w=0$ ignores direction; $w>0$ incorporates direction [S1].

**Outputs:**
*   Rendered image with direct and multiple scattered illumination [S1].

### Data Structures
**Photon Map:**
*   A 5D hierarchical data structure (6D tree) storing photons [S1].
*   Each photon stores:
    *   Position: 3D coordinates $(x, y, z)$ [S1].
    *   Direction: 2D angular coordinates representing the direction of the photon path segment [S1].
    *   Power: Radiance contribution [S1].
*   Photons are deposited uniformly along particle paths with uniform probability per unit length, not just at scattering events [S1]. This ensures the photon density is proportional to radiance, avoiding dependence on local hair density and minimizing boundary bias [S1].

### Steps

**Pass 1: Photon Map Generation**
1.  Trace particles from light sources into the hair volume [S1].
2.  Follow particles through multiple scattering events within the hair geometry [S1].
    *   To generate random scattered directions, trace rays through a cylinder model [S1].
    *   Simulate surface scales and roughness by rotating and jittering normals at each interaction [S1].
    *   Choose reflection or refraction according to appropriate Fresnel probabilities at each interface [S1].
3.  Deposit photons along the entire particle path with uniform probability per unit length into the 5D hierarchical data structure [S1].

**Pass 2: Rendering**
1.  For each pixel, ray trace the hair geometry to find intersections [S1].
2.  For each intersection point $x$ on a hair fiber:
    a.  **Direct Illumination:** Evaluate the direct illumination integral using Monte Carlo integration by choosing random directions toward light sources and evaluating $f_s$ using the Marschner et al. [2003] approximation [S1].
    b.  **Indirect Illumination:** Evaluate the indirect illumination integral using Monte Carlo integration:
        i.  Choose random directions $\boldsymbol{\omega}_i$ according to $f_s$ using the cylinder model (tracing rays through a cylinder with jittered normals) [S1].
        ii. Estimate incoming radiance $L_s(x, \boldsymbol{\omega}_i)$ using a 5D photon map lookup:
            *   Query the photon map in `Dirs` different directions [S1].
            *   For each direction, gather `Number` photons [S1].
            *   Apply directional weighting to photon selection using parameter $w$ [S1]. If $w=0$, select based on position only; if $w>0$, incorporate direction [S1].
            *   Compute the density estimate to determine radiance [S1].
    c.  Compute $L_o(x, \boldsymbol{\omega}_o)$ using the separated integral formula [S1].
3.  Accumulate radiance for the pixel [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_hair_photon_mapping(hair_geometry, light_sources, camera, photon_map, params):
    """
    Render hair using the two-pass photon mapping method.
    photon_map: A 5D hierarchical structure containing photons with pos, dir, power.
    params: Contains Dirs, Number, w, direct_samples.
    """
    image = [[vec3(0.0) for _ in range(camera.width)] for _ in range(camera.height)]
    
    for y in range(camera.height):
        for x in range(camera.width):
            ray_dir = camera.get_ray_direction(x, y)
            hit = trace_hair_geometry(ray_dir, hair_geometry)
            
            if hit is not None:
                pos, tangent_u = hit.position, hit.tangent
                view_dir = -ray_dir
                
                # 1. Direct Illumination
                L_d = vec3(0.0)
                for _ in range(params.direct_samples):
                    light_dir = sample_direction_toward_light(light_sources)
                    pdf_light = get_light_pdf(light_dir)
                    if pdf_light > 0:
                        fs = evaluate_scattering_function(light_dir, view_dir, tangent_u)
                        sin_angle = sqrt(1.0 - dot(light_dir, tangent_u)**2)
                        L_d += (fs * get_light_radiance(light_dir) * sin_angle) / pdf_light
                
                # 2. Indirect Illumination
                L_s = vec3(0.0)
                for _ in range(params.Dirs):
                    # Sample direction according to cylinder model
                    omega_i = sample_cylinder_model(tangent_u)
                    pdf_cyl = get_cylinder_model_pdf(omega_i, tangent_u)
                    
                    # Query 5D photon map
                    photons = query_photon_map_5d(photon_map, pos, omega_i, params.Number, params.w)
                    
                    if len(photons) > 0:
                        L_s_i = estimate_radiance_from_photons(photons, pos, omega_i)
                        fs = evaluate_scattering_function(omega_i, view_dir, tangent_u)
                        sin_angle = sqrt(1.0 - dot(omega_i, tangent_u)**2)
                        L_s += (fs * L_s_i * sin_angle) / pdf_cyl
                
                image[y][x] = L_d + L_s
    return image

def trace_hair_geometry(ray_dir, hair_geometry):
    """Standard ray-cylinder intersection for all fibers."""
    closest = None
    for fiber in hair_geometry:
        t = intersect_cylinder(ray_dir, fiber)
        if t is not None and (closest is None or t < closest.t):
            closest = Hit(t, fiber.get_position(t), fiber.get_tangent(t))
    return closest

def evaluate_scattering_function(omega_i, omega_o, tangent_u):
    """Marschner et al. [2003] approximation for fiber scattering."""
    return marschner_model(omega_i, omega_o, tangent_u)

def sample_cylinder_model(tangent_u):
    """Generate random direction proportional to f_s by tracing ray through cylinder geometry with jittered normals."""
    return random_direction_on_cylinder(tangent_u)

def get_cylinder_model_pdf(omega_i, tangent_u):
    """PDF of the cylinder model sampling."""
    return cylinder_pdf(omega_i, tangent_u)

def query_photon_map_5d(photon_map, pos, dir, num_photons, w):
    """Search 5D space (3 pos, 2 dir) for nearest photons with directional weighting w."""
    return find_nearest_photons(photon_map, pos, dir, num_photons, w)

def estimate_radiance_from_photons(photons, pos, dir):
    """Estimate radiance from gathered photons using 5D density estimation."""
    total_power = sum(p.power for p in photons)
    kernel_vol = compute_5d_kernel_volume(pos, dir, len(photons))
    return total_power / kernel_vol
```

### Edge Cases and Pitfalls
*   **Directional Weighting:** Ignoring directionality in the radiance field (setting $w=0$) results in darker, less saturated images because the camera direction receives more multiply scattered light than the average direction [S1].
*   **Tightly Packed Hairs:** In regions where hairs are pressed tightly together (e.g., bound by a rubber band), fibers may pack in a semi-ordered structure, which could invalidate the smoothness assumption used for incident radiance estimation [S1].
*   **Non-Convex Bounding Volumes:** If the bounding volume used for photon map queries or ray tracing is not convex, the ray must still be traced to see if it re-enters the volume to ensure correct intersection detection [S1].
*   **Blurring:** Photon mapping tends to spread very directional low-order scattering over a slightly broader solid angle, causing some blurring of surface features, whereas path tracing preserves sharpness but is noisy [S1].

## Operating characteristics
*   **Time Complexity:** The method is 1–2 orders of magnitude faster than Monte Carlo path tracing [S1].
*   **Memory Complexity:** Requires storage for $N$ photons in a 5D structure [S1].
*   **Measured Performance:**
    *   Spot scene (800x400, 13,000 hairs, 80M photons): 2.2 hours total (0.6 hr Pass 1, 1.6 hr Pass 2), 98% cache hit rate [S1].
    *   Backlit scene (462x924, 27,000 hairs, 90M photons): 2.7 hours total (0.9 hr Pass 1, 1.8 hr Pass 2), 94% cache hit rate [S1].
    *   Frontlit scene (462x924, 27,000 hairs, 90M photons): 2.5 hours total (0.8 hr Pass 1, 1.7 hr Pass 2), 93% cache hit rate [S1].
*   **Strengths:** Produces effectively noise-free images; handles strong directional scattering in hair; avoids boundary bias near hair assembly surface; scales well with resolution due to high cache hit rates [S1].
*   **Limitations:** Blurs surface features slightly; assumes smooth radiance field (invalid for tightly packed/ordered hairs); requires 5D data structure which is more complex than 3D [S1].
*   **When to use:** When accurate multiple scattering in hair is required and computational efficiency is important compared to path tracing [S1].
*   **When not to use:** When sharp surface features are critical and blurring is unacceptable; when hairs are tightly packed in ordered structures [S1].

## Background
The method builds on volumetric photon mapping for participating media (Jensen and Christensen 1998), modified for hair by requiring radiance-proportional photon density and 5D position-direction queries [S1]. It was implemented in Java as a single-threaded application, running on a dual Intel Xeon 3.8 Ghz workstation, built on the 'skar' rendering system [S1].

## Sources
[S1] Simulating multiple scattering in hair using a photon mapping approach, https://doi.org/10.1145/1141911.1141995, fetched 2026-11-01
