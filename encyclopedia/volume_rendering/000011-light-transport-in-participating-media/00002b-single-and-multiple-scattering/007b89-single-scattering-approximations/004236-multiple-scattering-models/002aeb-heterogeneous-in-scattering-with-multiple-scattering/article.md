# Heterogeneous In-scattering with Multiple Scattering

Also called: Cloud Scattering Luminance, Cloud Scattering Luminance Scale

## Overview
This method computes the radiance contribution from light scattering within a heterogeneous volume, handling direct lighting from light sources and recursively computing indirect lighting (multiple scattering) up to a maximum depth [S1, unofficial]. It addresses the visual complexity of clouds and participating media where light is scattered multiple times, creating a bright, thick appearance [S2]. It differs from [Most Probable Paths (MPP) Lighting Model](12244-most-probable-paths-mpp-lighting-model.md) by using a fixed-depth recursive ray casting approach rather than probabilistic path selection, and from [Riley et al. Angular Distribution Renderer](12249-riley-et-al-angular-distribution-renderer.md) by explicitly sampling the hemisphere for indirect light rather than using a precomputed angular distribution [S1, unofficial][S2].

## How it works
The method consists of two primary components: the recursive computation of in-scattering for a volume segment and the final radiance computation for a ray intersection [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `ray_origin`: The starting position of the ray in world space.
*   `ray_direction`: The direction of the ray.
*   `depth`: The current recursion depth for multiple scattering.
*   `scene_geometry`: A representation of opaque surfaces to test for intersections.
*   `light_sources`: A list of light sources, each with position, intensity, and area.
*   `volume_sampler`: An interface to sample heterogeneous coefficients $\mu_a$ (absorption) and $\mu_s$ (scattering) at arbitrary positions.

**Outputs:**
*   `L_total`: The total radiance at the ray origin in the given direction.

### Data Structures
*   **Volume Coefficients:** $\mu_a(x)$ and $\mu_s(x)$ are sampled at position $x$. The extinction coefficient is $\mu_t(x) = \mu_a(x) + \mu_s(x)$ [S1, unofficial].
*   **Single Scattering Albedo:** $\omega_0(x) = \frac{\mu_s(x)}{\mu_t(x)}$ [S1, unofficial].
*   **Phase Function:** The implementation uses a hardcoded isotropic phase function $p(\omega', \omega) = \frac{1}{4\pi}$ for both direct and indirect scattering contributions [S1, unofficial].

### Step 1: Compute In-scattering for a Segment
This function computes the radiance added to a ray segment due to scattering from light sources and indirect illumination [S1, unofficial].

1.  **Termination Check:** Sample the local extinction coefficient $\mu_t$ at the current position. If $\mu_t < 0.0001$, return 0 (no interaction) [S1, unofficial].
2.  **Calculate Albedo:** Compute the single scattering albedo:
    $$ \omega_0 = \frac{\mu_s}{\mu_t} $$
    [S1, unofficial]
3.  **Direct In-scattering:** For each light source:
    a.  Sample the light position $x_L$.
    b.  Cast a shadow ray from the current volume position $x_V$ to $x_L$.
    c.  If the shadow ray is not occluded:
        i.  Compute the transmittance $T_{to\_light}$ from $x_V$ to $x_L$ using 16-step integration of $\mu_t$ along the path [S1, unofficial].
        ii. Accumulate the direct contribution:
        $$ L_{direct} += L_e \cdot \frac{1}{4\pi} \cdot \text{geometric\_factor} \cdot T_{to\_light} \cdot \text{light\_area} $$
        where $L_e$ is the emitted radiance of the light [S1, unofficial].
4.  **Indirect In-scattering (Recursive):** If `depth` < 5:
    a.  Sample a hemisphere direction $\omega_{ind}$ using a `HemisphericalSampler` [S1, unofficial].
    b.  Cast a ray from $x_V$ in direction $\omega_{ind}$.
    c.  If the ray hits an object at distance $d$:
        i.  Compute the transmittance $T_{to\_scatter}$ from $x_V$ to the hit point [S1, unofficial].
        ii. Recursively call `computeInscattering` for the segment up to the surface to get $L_{indirect}$ [S1, unofficial].
        iii. Add to the in-scattering term:
        $$ L_{indirect\_contrib} = L_{indirect} \cdot \omega_0 \cdot T_{to\_scatter} \cdot \frac{1}{4\pi} $$
        [S1, unofficial]
5.  **Return:** Return the sum of $L_{direct}$ and $L_{indirect\_contrib}$ [S1, unofficial].

### Step 2: Compute Total Radiance for a Ray
1.  **Find Intersection:** Find the closest intersection with scene geometry [S1, unofficial].
2.  **Background Case:** If no intersection (ray escapes to space):
    $$ L_{total} = L_{ambient} + L_{bgColor} \cdot \exp(-(\mu_a + \mu_s) \cdot \text{avg\_density} \cdot 10.0) $$
    Clamp the result to a minimum of 0.2 [S1, unofficial].
3.  **Surface Hit Case:**
    a.  Compute the in-scattering contribution $L_{inscatter}$ for the segment from the ray origin to the hit point using Step 1 [S1, unofficial].
    b.  Compute the transmittance $T$ from the ray origin to the hit point [S1, unofficial].
    c.  Add surface emission:
        $$ L_{emission} = L_{emissive} \cdot T $$
        where $L_{emissive}$ is retrieved from the material at the hit point [S1, unofficial].
    d.  Add surface reflection:
        i.  If `depth` < `MaxDepth` (typically 5), compute reflected radiance (direct + indirect) from the surface [S1, unofficial].
        ii. Multiply by transmittance $T$ and add to $L_{total}$ [S1, unofficial].
4.  **Return:** $L_{total} = L_{inscatter} + L_{emission} + L_{reflection}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PI = math.pi

def integrate_transmittance(origin, direction, distance, volume_sampler, steps=16):
    """Computes transmittance over a segment using fixed-step integration of mu_t."""
    dt = distance / steps
    optical_depth = 0.0
    for i in range(steps):
        t = (i + 0.5) * dt
        pos = origin + direction * t
        mu_t = volume_sampler.get_absorption(pos) + volume_sampler.get_scattering(pos)
        optical_depth += mu_t * dt
    return math.exp(-optical_depth)

def sample_hemisphere():
    """Returns a uniformly sampled direction on the upper hemisphere."""
    # Standard uniform hemisphere sampling [G]
    u = math.random()
    v = math.random()
    theta = 2.0 * PI * u
    phi = math.acos(1.0 - 2.0 * v)
    x = math.sin(phi) * math.cos(theta)
    y = math.sin(phi) * math.sin(theta)
    z = math.cos(phi)
    return (x, y, z)

def compute_surface_reflection(hit, scene, lights, depth):
    """Computes reflected radiance from a surface hit point."""
    # The sources do not specify the exact BRDF or reflection model used [S1, unofficial]
    return 0.0

def compute_inscattering(ray_origin, ray_direction, depth, scene, lights, volume_sampler):
    """Computes in-scattering radiance for a segment."""
    if depth >= 5:
        return 0.0

    # Sample local coefficients
    mu_a = volume_sampler.get_absorption(ray_origin)
    mu_s = volume_sampler.get_scattering(ray_origin)
    mu_t = mu_a + mu_s

    # Termination check
    if mu_t < 0.0001:
        return 0.0

    # Single scattering albedo
    omega_0 = mu_s / mu_t

    L_total = 0.0

    # Direct In-scattering
    for light in lights:
        light_pos = light.position
        light_dir = normalize(light_pos - ray_origin)
        dist_to_light = length(light_pos - ray_origin)
        
        # Shadow ray check
        if not scene.is_occluded(ray_origin, light_dir, dist_to_light):
            # Transmittance via 16-step integration
            T_to_light = integrate_transmittance(ray_origin, light_dir, dist_to_light, volume_sampler, steps=16)
            
            # Geometric factor (exact form not specified in sources)
            geometric_factor = 1.0
            
            # Phase function: isotropic 1/(4*pi)
            phase = 1.0 / (4.0 * PI)
            
            L_total += light.intensity * phase * geometric_factor * T_to_light * light.area

    # Indirect In-scattering
    if depth < 5:
        # Sample hemisphere direction
        ind_dir = sample_hemisphere()
        
        hit = scene.cast_ray(ray_origin, ind_dir)
        if hit.is_valid():
            dist_to_hit = hit.distance
            T_to_scatter = integrate_transmittance(ray_origin, ind_dir, dist_to_hit, volume_sampler, steps=16)
            
            # Recursive call for the segment up to the surface
            L_indirect = compute_inscattering(ray_origin, ind_dir, depth + 1, scene, lights, volume_sampler)
            
            # Add contribution: L_indirect * albedo * T * phase
            L_total += L_indirect * omega_0 * T_to_scatter * (1.0 / (4.0 * PI))

    return L_total

def compute_ray_radiance(ray_origin, ray_direction, depth, scene, lights, volume_sampler):
    """Computes total radiance for a ray."""
    hit = scene.cast_ray(ray_origin, ray_direction)
    
    # Background case
    if not hit.is_valid():
        avg_density = volume_sampler.get_average_density()
        mu_a = volume_sampler.get_absorption(ray_origin)
        mu_s = volume_sampler.get_scattering(ray_origin)
        bg_term = math.exp(-(mu_a + mu_s) * avg_density * 10.0)
        return max(0.2, scene.get_ambient() + scene.get_bg_color() * bg_term)

    # Surface hit case
    # 1. In-scattering for the segment
    L_inscatter = compute_inscattering(ray_origin, ray_direction, depth, scene, lights, volume_sampler)
    
    # 2. Transmittance to surface
    T = integrate_transmittance(ray_origin, ray_direction, hit.distance, volume_sampler, steps=16)
    
    # 3. Surface emission
    material = hit.get_material()
    L_emission = material.get_emissive_radiance() * T
    
    # 4. Surface reflection
    L_reflection = 0.0
    if depth < 5:
        # Compute reflected radiance (direct + indirect)
        L_reflection = compute_surface_reflection(hit, scene, lights, depth + 1) * T
        
    return L_inscatter + L_emission + L_reflection
```

### Parameters
*   `mu_a`: Base absorption coefficient, set to 0.05 [S1, unofficial].
*   `mu_s`: Base scattering coefficient, set to 0.1 [S1, unofficial].
*   `depth`: Current recursion depth. The recursion stops if `depth >= 5` [S1, unofficial].
*   **Cloud Scattering Luminance Scale:** A property on the Atmosphere Light that scales the light contribution using a color picker to compensate for energy loss when simulating multiple scattering via octave approximation [S2].

### Pitfalls
*   **Isotropic Phase Function:** The code uses a hardcoded isotropic phase function ($1/4\pi$) for both direct and indirect scattering contributions, ignoring the actual phase function of the material [S1, unofficial].
*   **Energy Loss:** Simulating light multiple scattering within participating media using the octave approximation can result in energy loss, requiring the `Cloud Scattering Luminance Scale` to compensate [S2].

## Subtopics

### Heterogeneous Radiance Computation
This variant computes the total radiance for a ray by combining volumetric in-scattering, surface emission, and surface reflection, accounting for transmittance through the heterogeneous medium [S1, unofficial]. It differs from the base method by explicitly handling the background case with a specific exponential density falloff and clamping logic [S1, unofficial].

### Multiple Scattering Approximation via Octaves
This variant approximates realistic light scattering in participating media by tracing multiple octaves (steps) of light transmittance within the volume material to simulate complex scattering where albedo is close to 1 [S2]. It differs from the recursive ray casting method by using a fixed number of "octaves" (0 to 2) controlled by shader parameters (`Contribution`, `Occlusion`, `Eccentricity`) rather than explicit recursive ray casting [S2]. Single octave (1) is recommended for games for performance, while high octaves (2) are more expensive [S2]. High `Contribution` and low `Occlusion` can mimic high octaves without performance impact [S2].

## Operating characteristics
*   **Time Complexity:** The method is computationally expensive due to recursive ray casting. Each in-scattering step requires shadow ray queries and transmittance integration (16 steps) for each light, plus recursive calls for indirect light [S1, unofficial]. The depth is capped at 5, but the branching factor (number of lights + hemisphere samples) can be large [S1, unofficial].
*   **Memory Complexity:** Depends on the volume representation. Not given in the sources.
*   **Performance:** The octave approximation variant is significantly faster and recommended for real-time applications (games) [S2].
*   **Strengths:** Handles heterogeneous media and multiple scattering effects realistically [S1, unofficial][S2].
*   **Limitations:** Computationally intensive; uses isotropic phase function which may be inaccurate [S1, unofficial].

## Background
This method originates from implementations of volumetric path tracing and cloud rendering in real-time engines and open-source projects [S1, unofficial][S2]. The recursive in-scattering approach is documented in a GitHub repository for volumetric path tracing [S1, unofficial]. The octave approximation and associated parameters are part of the Unreal Engine 5 Volumetric Cloud Component documentation [S2].

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S2] Volumetric Cloud Component in Unreal Engine  | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
