# Volumetric Path Tracing with Transmittance Sampling and Multiple Scattering

Also called: Multi-scattering phase function sampling, Multiple Monochromatic Homogeneous Volumes with Multiple Scattering (Phase Function Sampling Only), Volumetric Path Tracing 3

## Overview
This method extends volumetric path tracing to handle multiple scattering events within multiple homogeneous participating media, relying exclusively on phase function sampling for direction selection [S1]. It differs from its parent, [Volumetric Path Tracing with Transmittance Sampling](6593-volumetric-path-tracing-with-transmittance-sampling.md), by explicitly managing multiple bounces within volumes and handling index-matched surfaces that change the medium without reflecting or refracting light [S1]. Unlike methods that use Next Event Estimation (NEE) for surface lighting, this variant assumes surfaces only emit light and do not reflect or transmit it [S1].

## How it works
### Inputs and Outputs
- **Inputs**: Camera ray origin and direction, scene geometry with medium assignments, volume absorption and scattering coefficients ($\sigma_a, \sigma_s$), phase function $\rho$, surface emission $L_e$, random number generator, `max_depth`, and `rr_depth` [S1].
- **Outputs**: Radiance value for the pixel [S1].

### Data Structures
- **Intersection**: Contains `material_id`, `interior_medium`, `exterior_medium`, `geometry_normal`, and intersection point [S1, G].
- **Ray**: Contains `origin`, `direction`, and `t_max` [G].
- **Medium**: Defined by absorption coefficient $\sigma_a$ and scattering coefficient $\sigma_s$ [S1]. The method assumes monochromatic volumes where $\sigma_a$ and $\sigma_s$ are identical across color channels [S1].

### Parameters
- `max_depth`: Controls the maximum number of bounces; `-1` means infinite, otherwise the path has at most `max_depth + 1` vertices [S1].
- `rr_depth`: The bounce count at which Russian roulette begins, initializing when the path has `rr_depth + 1` vertices [S1].

### Algorithm Steps
1. Initialize ray, `current_medium`, `current_path_throughput` ($1$), `radiance` ($0$), and `bounces` ($0$) [S1].
2. If in a volume, sample distance $t$ from the transmittance distribution, update ray origin, and update throughput by transmittance/trans_pdf [S1].
3. If no scattering occurred (hit surface), add emission contribution to radiance [S1].
4. If `max_depth` is reached (and not infinite), break the loop [S1].
5. If a surface was hit and is index-matched (`material_id == -1`), update the medium, increment bounces, and continue to the next iteration without sampling a new direction [S1].
6. If scattering occurred, sample a new direction from the phase function and update throughput by phase function PDF and $\sigma_s$ [S1].
7. Apply Russian roulette if `bounces >= rr_depth`. Terminate with probability $P_{rr}$, otherwise divide throughput by $P_{rr}$ [S1].
8. Increment bounces and return radiance [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import NamedTuple, Optional

class Ray(NamedTuple):
    origin: tuple
    direction: tuple
    t_max: float = float('inf')

class Intersection(NamedTuple):
    t_hit: float
    point: tuple
    emission: float
    material_id: int
    interior_medium: Optional[str]
    exterior_medium: Optional[str]
    geometry_normal: tuple

def sample_primary_ray(screen_pos, rng):
    # Standard primary ray generation from camera [G]
    return Ray(origin=(0.0, 0.0, 0.0), direction=(0.0, 0.0, -1.0))

def intersect(scene, ray):
    # Standard scene intersection query [G]
    return Intersection(t_hit=ray.t_max, point=ray.origin, emission=0.0,
                        material_id=-1, interior_medium=None, exterior_medium=None,
                        geometry_normal=(0.0, 0.0, 1.0))

def sample_phase_function(incident_dir, rng):
    # Standard phase function direction sampler [G]
    return incident_dir

def phase_function(incident_dir, outgoing_dir):
    # Standard phase function evaluation [G]
    return 1.0

def pdf_sample_phase(incident_dir, outgoing_dir):
    # Standard phase function PDF evaluation [G]
    return 1.0

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def L(screen_pos, rng, scene, camera, max_depth, rr_depth):
    ray = sample_primary_ray(screen_pos, rng)
    current_medium = camera.medium
    current_path_throughput = 1.0
    radiance = 0.0
    bounces = 0

    while True:
        scatter = False
        transmittance = 1.0
        trans_pdf = 1.0

        isect = intersect(scene, ray)

        if current_medium is not None:
            sigma_t = current_medium.sigma_a + current_medium.sigma_s
            # Sample t from p(t) ~ sigma_t * exp(-sigma_t * t) [G]
            t = -math.log(1.0 - rng()) / sigma_t

            transmittance = math.exp(-sigma_t * t)
            trans_pdf = sigma_t * math.exp(-sigma_t * t)

            if t < isect.t_hit:
                scatter = True
                ray = Ray(origin=(ray.origin[i] + t * ray.direction[i] for i in range(3)),
                          direction=ray.direction, t_max=ray.t_max)
                current_path_throughput *= (transmittance / trans_pdf)
            else:
                ray = Ray(origin=isect.point, direction=ray.direction, t_max=ray.t_max)

        if not scatter:
            radiance += current_path_throughput * isect.emission

            if max_depth != -1 and bounces == max_depth - 1:
                break

            if isect.material_id == -1:
                current_medium = update_medium(isect, ray, current_medium)
                bounces += 1
                continue

        if scatter:
            next_dir = sample_phase_function(-ray.direction, rng)
            phase_val = phase_function(-ray.direction, next_dir)
            phase_pdf = pdf_sample_phase(-ray.direction, next_dir)

            current_path_throughput *= (phase_val / phase_pdf) * current_medium.sigma_s
        else:
            break

        rr_prob = 1.0
        if bounces >= rr_depth:
            # P_rr formula from source [S1]
            rr_prob = min(current_path_throughput, 0.95)

            if rng() > rr_prob:
                break
            else:
                current_path_throughput /= rr_prob

        bounces += 1

    return radiance

def update_medium(isect, ray, current_medium):
    # Only update on medium transition [S1]
    if isect.interior_medium != isect.exterior_medium:
        # Update based on ray direction relative to geometry normal [S1]
        if dot(ray.direction, isect.geometry_normal) > 0:
            return isect.exterior_medium
        else:
            return isect.interior_medium
    return current_medium
```

### Edge Cases and Pitfalls
- **Index-matched surfaces**: Surfaces with `material_id == -1` do not reflect or refract but change the medium [S1]. The ray passes through them, counting as a bounce, and the medium is updated based on the ray direction relative to the geometry normal [S1].
- **Russian Roulette Cap**: The termination probability $P_{rr}$ is capped at $0.95$ [S1].
- **Monochromatic Volumes**: The method assumes $\sigma_a$ and $\sigma_s$ are constant across color channels [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1].
- **Memory Complexity**: Not given in the sources [S1].
- **Strengths**: Handles multiple scattering in homogeneous volumes correctly [S1].
- **Limitations**: Only handles emission from surfaces with no reflection or refraction, assumes homogeneous volumes, and uses only phase function sampling [S1].
- **When to use**: Scenes with multiple homogeneous participating media where surfaces are emissive only [S1].
- **When not to use**: Not given in the sources.

## Background
This method handles multiple scattering in multiple homogeneous volumes with phase function sampling only [S1]. It builds upon previous volumetric path tracing methods that handled single scattering or transmittance sampling [S1].

## Sources
[S1] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2022/homework2.pdf, fetched 2026-10-30
