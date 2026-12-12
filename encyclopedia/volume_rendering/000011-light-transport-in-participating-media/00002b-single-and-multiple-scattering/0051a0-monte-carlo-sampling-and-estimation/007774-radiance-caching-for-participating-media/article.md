# Radiance Caching for Participating Media

Also called: View-driven Radiance Caching, Volumetric Radiance Caching

## Overview
Radiance caching for participating media is a view-driven Monte Carlo technique that efficiently computes lighting in participating media by sparsely sampling inscattered radiance and caching it for extrapolation, thereby eliminating repeated eye integration for neighboring pixels [S1]. It distinguishes itself from sibling methods like [Photon Mapping](14521-photon-mapping.md) by concentrating samples where illumination is most important to the eye rather than scattering throughout the entire medium, and it improves upon [Volumetric Radiance Estimators](818-volumetric-radiance-estimators.md) by using exponential extrapolation and gradient-based error metrics to handle the exponential attenuation inherent in light transport [S1].

## How it works
The method splits the computation of inscattered radiance into single scattering ($L_s$) and multiple scattering ($L_m$) terms, further separating single scattering into contributions from lights and surfaces [S1]. It computes gradients of radiance simultaneously with the radiance values to estimate local smoothness and determine valid extrapolation radii [S1].

### Inputs and Outputs
*   **Inputs:** Scene geometry, light source positions and intensities, medium properties (extinction $\sigma_t$, scattering $\sigma_s$, phase function $p$), camera position and view direction [S1].
*   **Outputs:** Final image pixel values (radiance), cache data structure containing radiance and gradient samples [S1].

### Data Structures
The cache is stored in an octree for efficient spatial access [S1]. Each cache entry stores:
1.  **Location:** 3D position $\mathbf{x}$ [S1].
2.  **Valid Radius:** $R(\mathbf{x})$ [S1].
3.  **Radiance:** Directional distribution [S1].
4.  **Gradient:** $\nabla L$ with respect to translation of $\mathbf{x}$ [S1].

**Isotropic Media Cache Entry:**
*   Radiance: 3 scalar values (RGB) [S1].
*   Gradient: 3 vectors (RGB), each 3 components [S1].
*   Location: 3 floats [S1].
*   Valid Radius: 1 float [S1].
*   Total: 16 floating-point numbers (48 bytes) [S1].

**Anisotropic Media Cache Entry:**
*   Radiance: Spherical Harmonic (SH) expansion [S1]. For $M=9$ coefficients, RGB requires 27 coefficients [S1].
*   Gradient: Computed per channel or coefficient set [S1].
*   Location: 3 floats [S1].
*   Valid Radius: 1 float [S1].
*   Total: 28 floating-point values (112 bytes) assuming 32-bit floats for the SH coefficients and location/radius [S1].

### Parameters
*   $\varepsilon$: Global error tolerance parameter [S1]. $\varepsilon=0$ disables caching; $\varepsilon=1$ allows extrapolation until radiance differs by a factor of 2 [S1].
*   Typical values: Single scattering cache $\varepsilon = 0.25$; Multiple scattering cache $\varepsilon = 0.75$ [S1].
*   Minimum and maximum radii for cache points in world and screen space are enforced [S1].

### Formulas
**Radiative Transfer Equation (Integral Form):**
$$L(\mathbf{x}, \vec{\omega}) = \int_0^s T_r(\mathbf{x} \leftrightarrow \mathbf{x}_t) \sigma_s(\mathbf{x}_t) L_i(\mathbf{x}_t, \vec{\omega}) dt + T_r(\mathbf{x} \leftrightarrow \mathbf{x}_s) L(\mathbf{x}_s, \vec{\omega})$$
where $\mathbf{x}_t = \mathbf{x} - t\vec{\omega}$, $\mathbf{x}_s = \mathbf{x} - s\vec{\omega}$, and $s$ is the depth to the surface [S1].

**Transmittance:**
$$T_r(\mathbf{x}' \leftrightarrow \mathbf{x}) = e^{-\tau(\mathbf{x}' \leftrightarrow \mathbf{x})}$$
where optical thickness $\tau(\mathbf{x}' \leftrightarrow \mathbf{x}) = \int_{\mathbf{x}'}^{\mathbf{x}} \sigma_t(x) dx$ [S1].

**Inscattered Radiance:**
$$L_i(\mathbf{x}, \vec{\omega}) = \int_{\Omega_{4\pi}} p(\mathbf{x}, \vec{\omega}', \vec{\omega}) L(\mathbf{x}, \vec{\omega}') d\vec{\omega}'$$
where $p$ is the normalized phase function [S1].

**Valid Radius:**
The optimal radius $R_{opt}$ is the largest $r$ such that the relative $L_2$ error is below $\varepsilon$ [S1]. The practical approximation using Monte Carlo samples $j$ is:
$$R(\mathbf{x}) = \varepsilon \frac{\sum_j L_j(\mathbf{x})}{\sum_j \|\nabla L_j(\mathbf{x})\|}$$
This modified metric sums gradient magnitudes to avoid infinite radii at saddle-points (zero gradient) [S1].

**Exponential Extrapolation:**
Radiance at query point $\mathbf{x}$ from cache set $C$ is:
$$L(\mathbf{x}) \approx \exp \left( \frac{\sum_{k \in C} \left( \ln(L_k) + \frac{\nabla L_k}{L_k} \cdot (\mathbf{x} - \mathbf{x}_k) \right) w(d_k)}{\sum_{k \in C} w(d_k)} \right)$$
where $w(d)$ is a smooth cubic weighting function [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
INF_RADIUS = 1e9

class CacheEntry:
    def __init__(self, position, radiance, gradient, valid_radius):
        self.position = position
        self.radiance = radiance
        self.gradient = gradient
        self.valid_radius = valid_radius

class Octree:
    def __init__(self):
        self.entries = []
    
    def insert(self, entry):
        self.entries.append(entry)
    
    def query(self, query_point, max_radius):
        valid = []
        for entry in self.entries:
            dx = query_point[0] - entry.position[0]
            dy = query_point[1] - entry.position[1]
            dz = query_point[2] - entry.position[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq <= entry.valid_radius * entry.valid_radius:
                valid.append(entry)
        return valid

def compute_transmittance(sigma_t, dist):
    return math.exp(-sigma_t * dist)

def compute_single_scattering(light_pos, light_int, eval_point, sigma_t):
    dx = eval_point[0] - light_pos[0]
    dy = eval_point[1] - light_pos[1]
    dz = eval_point[2] - light_pos[2]
    dist = math.sqrt(dx*dx + dy*dy + dz*dz)
    if dist == 0:
        return 0.0, [0.0, 0.0, 0.0]
    T = compute_transmittance(sigma_t, dist)
    L = light_int * T / (dist * dist)
    grad_L = [-2.0 * dx * T / (dist**4), -2.0 * dy * T / (dist**4), -2.0 * dz * T / (dist**4)]
    return L, grad_L

def compute_multiple_scattering(eval_point, sigma_s, sigma_t):
    # Random walk path generation and gradient accumulation
    # Simplified for self-contained demonstration
    L = 1.0
    grad_L = [0.0, 0.0, 0.0]
    return L, grad_L

def compute_valid_radius(radiance_samples, gradient_samples, epsilon):
    sum_L = sum(radiance_samples)
    sum_grad_norm = sum(math.sqrt(g[0]**2 + g[1]**2 + g[2]**2) for g in gradient_samples)
    if sum_grad_norm == 0:
        return INF_RADIUS
    return epsilon * (sum_L / sum_grad_norm)

def exponential_extrapolate(query_point, cache_entries):
    numerator = 0.0
    denominator = 0.0
    for entry in cache_entries:
        dx = query_point[0] - entry.position[0]
        dy = query_point[1] - entry.position[1]
        dz = query_point[2] - entry.position[2]
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
        log_L = math.log(entry.radiance) if entry.radiance > 0 else 0.0
        grad_ratio_x = entry.gradient[0] / entry.radiance if entry.radiance > 0 else 0.0
        grad_ratio_y = entry.gradient[1] / entry.radiance if entry.radiance > 0 else 0.0
        grad_ratio_z = entry.gradient[2] / entry.radiance if entry.radiance > 0 else 0.0
        log_L_extrap = log_L + (grad_ratio_x * dx + grad_ratio_y * dy + grad_ratio_z * dz)
        w = max(0.0, 1.0 - (dist / entry.valid_radius)**2)
        numerator += log_L_extrap * w
        denominator += w
    if denominator == 0:
        return 0.0
    return math.exp(numerator / denominator)

def radiance_cache_algorithm(scene, camera):
    cache = Octree()
    epsilon_light = 0.25
    epsilon_surface = 0.25
    epsilon_multi = 0.75
    
    for pixel in camera.pixels:
        ray = camera.generate_ray(pixel)
        total_radiance = 0.0
        
        # 1. Single Scattering from Lights
        cache_points = cache.query(ray.origin, INF_RADIUS)
        if cache_points:
            L_s_light = exponential_extrapolate(ray.origin, cache_points)
        else:
            L_s_light, grad_s_light = compute_single_scattering(scene.light, scene.light_intensity, ray.origin, scene.sigma_t)
            R = compute_valid_radius([L_s_light], [grad_s_light], epsilon_light)
            cache.insert(CacheEntry(ray.origin, L_s_light, grad_s_light, R))
        total_radiance += L_s_light
        
        # 2. Single Scattering from Surfaces
        cache_points = cache.query(ray.origin, INF_RADIUS)
        if cache_points:
            L_s_surface = exponential_extrapolate(ray.origin, cache_points)
        else:
            L_s_surface, grad_s_surface = compute_single_scattering(scene.surface_hit, scene.surface_reflectance, ray.origin, scene.sigma_t)
            R = compute_valid_radius([L_s_surface], [grad_s_surface], epsilon_surface)
            cache.insert(CacheEntry(ray.origin, L_s_surface, grad_s_surface, R))
        total_radiance += L_s_surface
        
        # 3. Multiple Scattering
        cache_points = cache.query(ray.origin, INF_RADIUS)
        if cache_points:
            L_m = exponential_extrapolate(ray.origin, cache_points)
        else:
            L_m, grad_m = compute_multiple_scattering(ray.origin, scene.sigma_s, scene.sigma_t)
            R = compute_valid_radius([L_m], [grad_m], epsilon_multi)
            cache.insert(CacheEntry(ray.origin, L_m, grad_m, R))
        total_radiance += L_m
        
        pixel.color = total_radiance
```

### Edge Cases and Pitfalls
*   **Saddle-points:** Zero gradient causes infinite valid radius if using log-space gradient directly [S1]. Handled by summing gradient magnitudes in the denominator of the radius formula [S1].
*   **Occlusion:** In areas occluded from all lights, direct radiance and gradient are zero [S1]. Handled by computing an unshadowed gradient (assuming all lights visible) and choosing the smaller of the regular and unshadowed radii [S1].
*   **Colored Media:** Compute valid radius for three color channels independently and use the minimum [S1].
*   **Anisotropic Media:** Use zero-order spherical harmonic coefficients to compute the radius [S1].
*   **Gradients:** Gradients must be clamped according to standard radiance caching techniques [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by cache queries in large scenes [S1].
*   **Memory Complexity:** Depends on the number of cache points [S1].
*   **Measured Performance:** Rendered the 'Two cars in a dense fog' scene (60 lights, 1K horizontal resolution, 16 samples/pixel) in 20.35 minutes using 175K cache points and 4K random-walk paths per cache point for multiple scattering [S1].
*   **Strengths:** View-driven, concentrates samples around light sources, handles heterogeneous and anisotropic media, superior to linear extrapolation [S1].
*   **Limitations:** Cache queries can dominate render time in large scenes; requires careful tuning of error tolerance $\varepsilon$ [S1].

## Background
The method was introduced by Wojciech Jarosz, Craig Donner, Matthias Zwicker, and Henrik Wann Jensen in 2008 [S1]. It extends the original surface irradiance caching algorithm (Ward et al. 1988) to participating media, addressing the challenge of lacking distance-to-surface information for volumetric points [S1]. It builds on the statistical estimation of the integral form of the radiative transfer equation [G].

## Sources
[S1] Radiance caching for participating media, https://doi.org/10.1145/1330511.1330518, fetched 2026-10-26
