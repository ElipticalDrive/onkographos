# Volumetric Path Tracing with Transmittance Sampling

Also called: Equiangular sampling (mentioned as alternative), Single-scattering volumetric path tracing

## Overview
Volumetric Path Tracing with Transmittance Sampling is a unidirectional path tracing method that computes single-scattering radiance in participating media by sampling the distance to the next interaction event directly from the transmittance distribution [S1]. It differs from its parent, [Volumetric Path Tracing](1863-volumetric-path-tracing.md), by explicitly handling surface intersections and light emission alongside volume scattering [S1]. Unlike [Multiple Scattering Volume Path Tracing with Phase Function Sampling](1043-multiple-scattering-volume-path-tracing-with-phase-function-.md), this method does not handle multiple scattering events within the volume [S1].

## How it works
**Inputs:**
- `screen_pos`: 2D screen coordinates for the pixel [G].
- `rng`: Random number generator state providing uniform samples in $[0, 1]$ [G].
- `camera`: Camera object providing ray generation [G].
- `scene`: Scene object providing surface intersection and light sampling [G].
- `sigma_t`: Extinction coefficient of the homogeneous volume [S1].
- `sigma_s`: Scattering coefficient of the homogeneous volume [S1].

**Outputs:**
- `L`: Estimated radiance returning from the pixel [G].

**Data Structures:**
- `Ray`: Struct with `org` (origin, `vec3`), `dir` (direction, `vec3`), `t_hit` (distance to nearest surface intersection, `float`) [G].
- `Intersection`: Struct with `t_hit` (distance, `float`), `surface` (surface data, `object`), `Le` (emission, `float` or `vec3`) [G].

**Steps:**
1. **Sample Primary Ray:** Generate a camera ray from `screen_pos` using the camera model and `rng` [S1].
2. **Intersect Scene:** Find the distance to the nearest surface intersection, `t_hit` [S1].
3. **Sample Interaction Distance:** Generate a uniform random number $u \in [0, 1]$ from `rng` [S1]. Compute the sampled distance $t$ to the next scattering event using the inverse CDF of the exponential transmittance distribution:
    $$ t = \frac{\log(1-u)}{-\sigma_t} $$
    [S1]
4. **Determine Event Type:** Compare $t$ with `isect.t_hit` [S1].
    - **Case A: Volume Scattering ($t < \text{isect}.t_{\text{hit}}$):**
        1. Calculate the transmittance from the camera to the scattering point:
            $$ T = \exp(-\sigma_t \cdot t) $$
            [S1]
        2. Calculate the probability density function (PDF) of the sampled distance:
            $$ p(t) = \sigma_t \exp(-\sigma_t \cdot t) $$
            [S1]
        3. Compute the scattering point position:
            $$ p = \text{camera\_ray.org} + t \cdot \text{camera\_ray.dir} $$
            [S1]
        4. Estimate the scattered radiance $L_{s1}$ by sampling a point on a light source and evaluating the phase function and geometry term [S1]. Let $L_{s1\_estimate}$ be the radiance contribution and $L_{s1\_pdf}$ be the PDF of the light sampling [S1].
        5. Return the radiance estimate weighted by the ratio of transmittance to the sampling PDF and the scattering coefficient:
            $$ L = \frac{T}{p(t)} \cdot \sigma_s \cdot \frac{L_{s1\_estimate}}{L_{s1\_pdf}} $$
            [S1]
    - **Case B: Surface Intersection ($t \geq \text{isect}.t_{\text{hit}}$):**
        1. The ray hits a surface before the sampled scattering event [S1]. Calculate the transmittance to the hit point:
            $$ T = \exp(-\sigma_t \cdot \text{isect}.t_{\text{hit}}) $$
            [S1]
        2. Calculate the PDF for hitting the surface (probability that the next scattering event is beyond the surface):
            $$ P(t \geq \text{isect}.t_{\text{hit}}) = \exp(-\sigma_t \cdot \text{isect}.t_{\text{hit}}) $$
            [S1]
        3. Retrieve the surface emission $L_e$. If the hit surface is a light source, $L_e = \text{isect}.Le$; otherwise, $L_e = 0$ [S1].
        4. Return the surface emission weighted by the ratio of transmittance to the PDF:
            $$ L = \frac{T}{P(t \geq \text{isect}.t_{\text{hit}})} \cdot L_e $$
            [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from dataclasses import dataclass
from typing import Tuple, Any

@dataclass
class Ray:
    org: Tuple[float, float, float]
    dir: Tuple[float, float, float]
    t_hit: float

@dataclass
class Intersection:
    t_hit: float
    surface: Any
    Le: float

def vol_path_tracing_transmittance_sampling(screen_pos: Tuple[float, float], rng, camera, scene, sigma_t: float, sigma_s: float) -> float:
    # 1. Sample primary camera ray
    camera_ray = sample_primary(camera, screen_pos, rng)

    # 2. Intersect scene
    isect = intersect(scene, camera_ray)
    t_hit = isect.t_hit

    # 3. Sample distance to next scattering event
    u = next(rng)  # u in [0, 1]
    t = -math.log(1 - u) / sigma_t

    # 4. Determine if scattering or surface hit
    if t < t_hit:
        # Volume scattering
        transmittance = math.exp(-sigma_t * t)
        trans_pdf = sigma_t * math.exp(-sigma_t * t)

        # Compute scattering point
        p = (camera_ray.org[0] + t * camera_ray.dir[0],
             camera_ray.org[1] + t * camera_ray.dir[1],
             camera_ray.org[2] + t * camera_ray.dir[2])

        # Estimate scattered radiance L_s1 by sampling a light point and evaluating phase function/geometry term [S1]
        # L_s1(p, sample_point_on_light(rng)) - sources do not provide full implementation [S1]
        L_s1_estimate, L_s1_pdf = 0.0, 1.0  # Placeholder for light sampling and phase evaluation [S1]

        # Return weighted estimate
        return (transmittance / trans_pdf) * sigma_s * (L_s1_estimate / L_s1_pdf)
    else:
        # Surface intersection
        transmittance = math.exp(-sigma_t * t_hit)
        trans_pdf = math.exp(-sigma_t * t_hit)

        Le = 0
        if is_light(isect):
            Le = isect.Le

        return (transmittance / trans_pdf) * Le

def sample_primary(camera, screen_pos, rng):
    # Standard camera ray generation [G]
    return Ray(camera.origin, camera.direction(screen_pos), float('inf'))

def intersect(scene, ray):
    # Standard scene intersection [G]
    t_min = float('inf')
    hit_surface = None
    for surface in scene.surfaces:
        t, data = surface.intersect(ray)
        if 0 < t < t_min:
            t_min = t
            hit_surface = data
    return Intersection(t_min, hit_surface)

def is_light(isect):
    return isect.surface is not None and isect.surface.is_emissive
```

**Parameters:**
- `sigma_t`: Extinction coefficient. Assumed constant (homogeneous volume) [S1].
- `sigma_s`: Scattering coefficient. Assumed constant (homogeneous volume) [S1].
- `u`: Uniform random number in $[0, 1]$ [S1].

**Edge Cases and Pitfalls:**
- The sampling can generate $t > t_{\text{hit}}$, meaning the ray hits a surface before the sampled scattering event [S1].
- The method is noisy because it does not importance sample the geometry term $\frac{|\omega \cdot n_{p_0}|}{\|p(t) - p_0\|^2}$ along $t$ [S1].

## Subtopics

### [Volumetric Path Tracing with Transmittance Sampling and Multiple Scattering](6629-volumetric-path-tracing-with-transmittance-sampling-and-mult.md)
Extends this method to handle multiple scattering events within homogeneous media and index-matched surfaces. Choose this when multiple bounces are required.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** The method produces noisy images even at high sampling counts because it does not importance sample the geometry term [S1].
- **Strengths:** Handles both volume scattering and surface emission in a unified framework [S1].
- **Limitations:** High variance due to lack of geometry term importance sampling; limited to single scattering in homogeneous media [S1].

## Background
This method is described in the homework assignment "Volumetric Path Tracing" from UCSD CSE 272 (Winter 2022) [S1]. The assignment notes that equiangular sampling is an alternative that handles geometry term importance sampling but is out of scope for the task [S1].

## Sources
[S1] Volumetric Path Tracing, https://cseweb.ucsd.edu/~tzli/cse272/wi2022/homework2.pdf, fetched 2026-10-30
