# Heterogeneous In-scattering with Multiple Scattering

Also called: Cloud Scattering Luminance, Cloud Scattering Luminance Scale

## Overview
This method computes the radiance contribution from light scattering within a heterogeneous participating volume by combining direct lighting from light sources and recursively computing indirect lighting (multiple scattering) up to a fixed maximum depth [S1, unofficial]. It sets itself apart from sibling methods by using a fixed recursion limit and an octave-based transmittance approximation for real-time performance, rather than full path tracing or perturbation series expansions [S1, unofficial][S2].

## How it works
The method traces rays through the volume, computes transmittance via fixed-step integration, and accumulates in-scattered radiance from direct and indirect sources [S1, unofficial]. It builds on the radiative transfer equation principles described in [Parent](10687-multiple-scattering-models.md), specifically evaluating the scattering term $\sigma_s \int_{S^2} p(\omega', \omega) L(x, \omega') d\omega'$ [G].

### Inputs and Outputs
*   **Inputs:** Ray origin $O$ and direction $\omega$; volume coefficients $\mu_a$ (absorption) and $\mu_s$ (scattering); scene geometry for surface intersections; light sources with position and intensity; recursion depth limit [S1, unofficial].
*   **Outputs:** Total radiance $L$ at the ray origin [S1, unofficial].

### Data Structures
*   **Volume Coefficients:** Heterogeneous fields for extinction $\sigma_t(x)$, scattering $\sigma_s(x)$, and absorption $\sigma_a(x)$ [S1, unofficial].
*   **Ray:** Origin $O$, direction $\omega$, current distance $t$ [G].
*   **Hit Record:** Intersection point $P$, surface normal $N$, material properties (albedo, emissive radiance) [G].

### Parameters
*   `mu_a`: Base absorption coefficient. Typical value: $0.05$ [S1, unofficial].
*   `mu_s`: Base scattering coefficient. Typical value: $0.1$ [S1, unofficial].
*   `max_depth`: Maximum recursion depth for multiple scattering. Typical value: $5$ [S1, unofficial].
*   `Cloud Scattering Luminance Scale`: A property on the Atmosphere Light that scales the light contribution to compensate for energy loss when simulating multiple scattering via octave approximation [S2].
*   **Octave Approximation Parameters:** `Number of octaves` (integer $0$ to $2$), `Contribution`, `Occlusion`, and `Eccentricity` in the Volumetric Advanced Material Output expression [S2].

### Steps
1.  **Initial Check:** Calculate local extinction coefficient $\sigma_t$ at the ray origin. If $\sigma_t < 0.0001$, return $0$ (no interaction) [S1, unofficial].
2.  **Single Scattering Albedo:** Compute $\omega_0 = \frac{\sigma_s}{\sigma_t}$ [S1, unofficial].
3.  **Direct In-scattering:** For each light source, sample light position $L_{pos}$ and create a shadow ray. If not occluded, compute transmittance $T_{to\_light}$ using 16-step integration of $\sigma_t$ along the path. Accumulate contribution: $L_{direct} += L_{emitted} \cdot p(\omega_{in}, \omega_{out}) \cdot \text{geometric} \cdot T_{to\_light} \cdot A_{light}$ [S1, unofficial].
4.  **Indirect In-scattering (Recursive):** If `depth` < `max_depth`, sample a hemisphere direction $\omega_{ind}$ using a HemisphericalSampler. Cast a ray from the scatter position. If it hits an object, recursively call `computeInscattering` for the segment up to the surface to get $L_{indirect}$. Add to total in-scattering: $L_{indirect\_contrib} = L_{indirect} \cdot \text{albedo} \cdot T_{to\_scatter} \cdot \frac{1}{4\pi}$ [S1, unofficial].
5.  **Heterogeneous Radiance Computation:** Find the closest intersection with scene geometry along the main ray. If no intersection, return background radiance: $L_{bg} = L_{ambient} + L_{bgColor} \cdot \exp(-(\mu_a + \mu_s) \cdot \bar{\rho} \cdot 10.0)$, clamped to minimum $0.2$ [S1, unofficial]. Compute in-scattering contribution $L_{inscatter}$ for the segment from origin to intersection. Add surface emission: $L_{emission} = L_{emissive} \cdot T_{surface}$. If `depth` < `MaxDepth`, compute reflected radiance (direct + indirect) from the surface and add to $L_{out}$ multiplied by $T_{surface}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PI = math.pi

class Vector3D:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, s): return Vector3D(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s): return self.__mul__(s)
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self):
        l = self.length()
        return Vector3D(self.x/l, self.y/l, self.z/l) if l > 0 else Vector3D(0,0,0)

class HitRecord:
    def __init__(self, point, normal, material, distance):
        self.point = point
        self.normal = normal
        self.material = material
        self.distance = distance

def trace_ray(origin, direction, max_dist):
    # Returns HitRecord or None. Implementation depends on scene [G].
    pass

def sample_hemisphere(origin, ray_direction):
    # Samples a direction on the hemisphere oriented around ray_direction [G].
    pass

def compute_transmittance_16_steps(origin, direction, distance, sigma_t_sampler):
    # 16-step integration of extinction coefficient along the path [S1, unofficial]
    step_size = distance / 16.0
    optical_depth = 0.0
    for i in range(16):
        t = (i + 0.5) * step_size
        sigma_t = sigma_t_sampler(t)
        optical_depth += sigma_t * step_size
    return math.exp(-optical_depth)

def compute_inscattering(ray_origin, ray_direction, depth, max_depth, mu_a, mu_s, sigma_t_sampler):
    sigma_t = sigma_t_sampler(0.0)
    if sigma_t < 0.0001:
        return Vector3D(0, 0, 0)
    
    omega_0 = mu_s / sigma_t
    
    L_direct = Vector3D(0, 0, 0)
    for light in scene.lights:
        light_pos = light.position
        light_dir = (light_pos - ray_origin).normalize()
        dist_to_light = (light_pos - ray_origin).length()
        
        if not trace_ray(ray_origin, light_dir, dist_to_light):
            T_to_light = compute_transmittance_16_steps(ray_origin, light_dir, dist_to_light, sigma_t_sampler)
            phase = 1.0 / (4.0 * PI)
            geometric = 1.0 / (dist_to_light ** 2)
            L_direct += light.emitted * phase * geometric * T_to_light * light.area
            
    L_indirect = Vector3D(0, 0, 0)
    if depth < max_depth:
        omega_ind = sample_hemisphere(ray_origin, ray_direction)
        hit = trace_ray(ray_origin, omega_ind, max_dist=1000.0)
        if hit is not None:
            T_to_scatter = compute_transmittance_16_steps(ray_origin, omega_ind, hit.distance, sigma_t_sampler)
            L_indirect_at_surface = compute_inscattering(ray_origin, omega_ind, depth + 1, max_depth, mu_a, mu_s, sigma_t_sampler)
            albedo = hit.material.albedo
            L_indirect += L_indirect_at_surface * albedo * T_to_scatter * (1.0 / (4.0 * PI))
            
    return L_direct + L_indirect

def compute_heterogeneous_radiance(ray_origin, ray_direction, depth, max_depth, mu_a, mu_s, sigma_t_sampler):
    hit = trace_ray(ray_origin, ray_direction, max_dist=1000.0)
    
    if hit is None:
        avg_density = 1.0  # Placeholder for scene-specific average density [G]
        T_bg = math.exp(-(mu_a + mu_s) * avg_density * 10.0)
        L_bg = scene.ambient + scene.bg_color * T_bg
        return max(L_bg, Vector3D(0.2, 0.2, 0.2))
    
    L_inscatter = compute_inscattering(ray_origin, ray_direction, depth, max_depth, mu_a, mu_s, sigma_t_sampler)
    T_surface = compute_transmittance_16_steps(ray_origin, ray_direction, hit.distance, sigma_t_sampler)
    L_emission = hit.material.emissive_radiance * T_surface
    
    L_reflected = Vector3D(0, 0, 0)
    if depth < max_depth:
        # Compute reflected radiance (direct + indirect) at hit point and multiply by T [S1, unofficial]
        L_reflected = shade_surface(hit, depth + 1, max_depth, mu_a, mu_s, sigma_t_sampler) * T_surface
        
    return L_inscatter + L_emission + L_reflected

def shade_surface(hit, depth, max_depth, mu_a, mu_s, sigma_t_sampler):
    # Computes reflected radiance (direct + indirect) at the hit point [S1, unofficial]
    # Implementation depends on scene shading model [G]
    pass

# Global scene context required by the algorithm
scene = type('Scene', (), {
    'lights': [],
    'ambient': Vector3D(0.1, 0.1, 0.1),
    'bg_color': Vector3D(0.5, 0.5, 0.5)
})()
```

### Edge Cases and Pitfalls
*   **Isotropic Phase Function:** The implementation uses a hardcoded isotropic phase function ($1/4\pi$) for both direct and indirect scattering contributions, ignoring the material's actual phase function [S1, unofficial]. This is a significant simplification that may reduce accuracy for forward-scattering media [S1, unofficial].
*   **Energy Loss:** Simulating multiple scattering via octave approximation can result in energy loss, requiring compensation via the `Cloud Scattering Luminance Scale` parameter [S2].
*   **Precision:** The transmittance calculation uses 16-step integration, which may introduce errors in highly heterogeneous volumes if the step size is not adaptive [S1, unofficial].
*   **Recursion Depth:** The recursion stops at `depth >= 5` [S1, unofficial].

## Subtopics

### [Perturbation Solution for High Albedo](6659-perturbation-solution-for-high-albedo.md)
Computes radiance in participating media with high single-scattering albedo ($\beta \approx 1$) by expanding the solution into a series of forced conservative scattering equations. It addresses the failure of standard approximations to model deep shadowing and indirect illumination in highly scattering media like clouds. It differs from [Correction Texture for Surface Albedo](9421-correction-texture-for-surface-albedo.md) by handling volumetric multiple scattering rather than surface reflections, and from [Multiple Scattering via Volume Trace Depth](10698-multiple-scattering-via-volume-trace-depth.md) by using an analytical series expansion rather than stochastic depth tracing.

### [Correction Texture for Surface Albedo](9421-correction-texture-for-surface-albedo.md)
Corrects the main scattering texture for light reflected off the ground, which is precomputed assuming a homogeneous mean surface albedo $\bar{a}$. It allows the renderer to remove these homogeneous contributions from the main texture and evaluate surface albedos and reflection characteristics separately at runtime for surfaces with varying properties.

### [Bias Compensation for Instant Radiosity](9586-bias-compensation-for-instant-radiosity.md)
Bias Compensation for Instant Radiosity is an unbiased method to handle weak singularities (infinite variance) in Instant Radiosity when volume points are close to light sources, by bounding the geometric term and recursively compensating for the introduced bias.

### [Multiple Scattering via Volume Trace Depth](10698-multiple-scattering-via-volume-trace-depth.md)
Enables volumetric multiple scattering by controlling the maximum number of scattering bounces computed within participating media, transforming dense volumes from opaque grey masses into luminous, believable objects. It is distinct from single-scattering approximations by explicitly simulating indirect light transport within the volume, but it is computationally more expensive and requires Brute Force Global Illumination, unlike faster heuristic shortcuts.

### Heterogeneous Radiance Computation
Computes the total radiance for a ray by combining volumetric in-scattering, surface emission, and surface reflection, accounting for transmittance through the heterogeneous medium [S1, unofficial]. It finds the closest intersection with scene geometry, computes in-scattering for the segment, adds surface emission, and if depth allows, computes reflected radiance [S1, unofficial].

### Multiple Scattering Approximation via Octaves
An approximation of realistic light scattering in participating media by tracing multiple octaves (steps) of light transmittance within the volume material to simulate the complex scattering effect where light is almost never absorbed (albedo close to 1) [S2].
*   **Parameters:** `Number of octaves` (integer $0$ to $2$; $0$ is single scattering, $1$ is one octave, $2$ is two octaves), `Contribution`, `Occlusion`, and `Eccentricity` [S2].
*   **Comparison:** Single octave ($1$) is recommended for games for performance. Higher octaves ($2$) are more expensive. High Contribution/Low Occlusion can approximate high octaves without performance impact [S2].

## Operating characteristics
*   **Time Complexity:** Exponential with respect to recursion depth due to the branching of indirect scattering rays [S1, unofficial]. The use of 16-step integration for transmittance adds a constant factor per light source per bounce [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of light sources and the depth of the recursion stack [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial][S2]. However, higher octaves and deeper recursion increase shader expense [S2].
*   **Scaling:** Performance degrades significantly with increased volume density and number of light sources [S1, unofficial].
*   **Strengths:** Handles heterogeneous volumes; compensates for energy loss with luminance scaling; provides a real-time approximation for multiple scattering [S1, unofficial][S2].
*   **Limitations:** Computationally expensive; uses a hardcoded isotropic phase function by default; requires careful tuning of parameters (depth, octaves, luminance scale) [S1, unofficial][S2].
*   **When to use:** When physically plausible indirect illumination is required and performance allows; for cloud rendering where energy loss compensation is needed [S1, unofficial][S2].
*   **When not to use:** When real-time performance is critical and single scattering approximations are sufficient; when the phase function is highly anisotropic and the isotropic approximation is unacceptable [S1, unofficial].

## Background
The method originates from volumetric path tracing techniques for participating media [S1, unofficial]. The concept of using octave approximation for multiple scattering in real-time rendering is documented in Unreal Engine's Volumetric Cloud Component [S2]. The perturbation solution for high albedo media is based on classical radiative transfer theory [G].

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S2] Volumetric Cloud Component in Unreal Engine  | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
