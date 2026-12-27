# Main Ray Marching with Frostbite Integration

Also called: Frostbite Volume Integration

## Overview
Main Ray Marching with Frostbite Integration is a technique for calculating single scattering in isotropic participating media and airlight contributions [S1, unofficial]. It solves the volume rendering equation by marching along view directions and accumulating radiance using a specific integration scheme from the Frostbite engine that handles transmittance, inscatter, and early termination [S2, unofficial].

## How it works
**Inputs:** Ray origin $O$, direction $D$, bounding volume, scattering coefficient $\sigma_s$, extinction coefficient $\sigma_t$, density field, emission (distance glow), ambient light, and directional sun light [S2, unofficial].
**Outputs:** Accumulated radiance $L$ and total transmittance $T_{total}$ (passed by reference) [S2, unofficial].
**Data Structures:** Scalar values and vectors per ray step; no complex buffers required [S2, unofficial].

**Steps:**
1. **Intersection:** Determine if the ray intersects the bounding volume. If no intersection, return black radiance ($L=0$) and $T_{total}=1$ [S2, unofficial].
2. **Initialization:** Set $L = 0$. Initialize $T_{total} = 1.0$ [S2, unofficial].
3. **Phase Function:** Calculate the phase function $P(\theta)$ using a mixture of Henyey-Greenstein functions: $P(\theta) = 0.3 \cdot HG(-0.3, \cos\theta) + 0.7 \cdot HG(0.3, \cos\theta)$, where $\theta$ is the angle between the view and light directions [S2, unofficial].
4. **Loop:** For each step along the ray:
   a. **Density Check:** If local density $\rho > 0$:
      i. Calculate sample coefficients: $\sigma_{s,step} = \sigma_s \cdot \rho$, $\sigma_{t,step} = \sigma_t \cdot \rho$ [S2, unofficial].
      ii. Calculate inscatter: $L_{inscatter} = L_{emission} + L_{ambient} + L_{sun} \cdot P(\theta) \cdot \tau_{light}$, where $\tau_{light}$ is the light-to-point transmittance [S2, unofficial].
      iii. Scale inscatter: $L_{inscatter} = L_{inscatter} \cdot \sigma_{s,step}$ [S2, unofficial].
      iv. Calculate step transmittance: $T_{step} = \exp(-\sigma_{t,step} \cdot \Delta s)$ [S2, unofficial].
      v. **Frostbite Integration:** Update radiance: $L = L + T_{total} \cdot \frac{L_{inscatter} - L_{inscatter} \cdot T_{step}}{\sigma_{t,step}}$ [S2, unofficial]. If $\sigma_{t,step} \approx 0$, use the limit $L_{inscatter} \cdot \Delta s$ to avoid division by zero [G].
      vi. Update total transmittance: $T_{total} = T_{total} \cdot T_{step}$ [S2, unofficial].
      vii. **Early Termination:** If $\|T_{total}\| \le 10^{-3}$, set $T_{total} = 0$ and return $L$ [S2, unofficial].
   b. **Step Forward:** Update position $p = p + D \cdot \Delta s$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def frostbite_volume_integration(ray_origin, ray_direction, bounds_min, bounds_max, sigma_s, sigma_t, step_size, emission, ambient, sun_light):
    # 1. Intersection with bounding volume
    if not ray_intersects_bounds(ray_origin, ray_direction, bounds_min, bounds_max):
        return 0.0, 1.0

    radiance = 0.0
    total_transmittance = 1.0
    p = ray_origin

    # Henyey-Greenstein phase function
    def heney_greenstein(a, cos_theta):
        num = 1.0 - a * a
        den = 4.0 * math.pi * math.pow(1.0 + a * a - 2.0 * a * cos_theta, 1.5)
        return num / den

    # Light-to-point transmittance (shadowing) [G]
    def light_ray_transmittance(origin, point, cos_theta):
        # Sources do not specify shadowing implementation; returns 1.0 for unshadowed
        return 1.0

    while ray_intersects_bounds(p, ray_direction, bounds_min, bounds_max):
        density = get_density(p)

        if density > 0:
            sample_sigma_s = sigma_s * density
            sample_sigma_t = sigma_t * density

            cos_theta = dot(ray_direction, sun_light)
            phase = 0.3 * heney_greenstein(-0.3, cos_theta) + 0.7 * heney_greenstein(0.3, cos_theta)

            light_ray_trans = light_ray_transmittance(ray_origin, p, cos_theta)
            inscatter = emission + ambient + sun_light * phase * light_ray_trans
            inscatter *= sample_sigma_s

            transmittance = math.exp(-sample_sigma_t * step_size)

            # Frostbite Integration
            if sample_sigma_t > 1e-6:
                term = (inscatter - inscatter * transmittance) / sample_sigma_t
            else:
                term = inscatter * step_size
            radiance += total_transmittance * term

            total_transmittance *= transmittance

            if abs(total_transmittance) <= 1e-3:
                total_transmittance = 0.0
                return radiance, total_transmittance

        p = [p[i] + ray_direction[i] * step_size for i in range(3)]

    return radiance, total_transmittance

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def ray_intersects_bounds(origin, direction, bounds_min, bounds_max):
    # Standard ray-AABB intersection [G]
    t_enter = -math.inf
    t_exit = math.inf
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bounds_min[i] or origin[i] > bounds_max[i]:
                return False
        else:
            t1 = (bounds_min[i] - origin[i]) / direction[i]
            t2 = (bounds_max[i] - origin[i]) / direction[i]
            t_enter = max(t_enter, min(t1, t2))
            t_exit = min(t_exit, max(t1, t2))
    return t_enter <= t_exit

def get_density(p):
    # Volume texture lookup [G]
    return 1.0
```

## Subtopics

### [Uniform Volume Ray Marching](12998-uniform-volume-ray-marching.md)
Uniform Volume Ray Marching is a rendering technique for participating media with constant opacity and density, using ray marching to estimate the integral of light scattering. It assumes a single light source and constant volume properties, allowing precomputation of attenuation factors. Forward ray marching is preferred over backward ray marching for uniform volumes because it allows for early termination when transmission becomes very small, optimizing performance.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** High computational cost due to per-pixel ray marching and multiple density/lighting evaluations [S1, unofficial].
- **Strengths:** Handles isotropic media well; suitable for GPU implementation along view rays [S1, unofficial].
- **Limitations:** High computational cost; limited to single scattering approximation [S1, unofficial].
- **When to use:** Real-time rendering of isotropic participating media where single scattering is sufficient [S1, unofficial].
- **When not to use:** When multiple scattering is required [S1, unofficial].

## Background
Ray marching is a popular method for calculating single scattering in isotropic media and calculating airlight contributions [S1, unofficial]. It can be implemented on the GPU along view rays by drawing blended slices, looping in a pixel shader, or using shadow volumes [S1, unofficial]. The Frostbite integration scheme specifically optimizes the accumulation of radiance and transmittance for real-time engines [S2, unofficial].

## Sources
[S1] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
[S2] al-ro/volumetrics, https://github.com/al-ro/volumetrics, fetched 2026-10-27 (unofficial)
