# Volume Single Scattering (Monte Carlo with Fixed Direction)

Also called: Monte Carlo Scattering (MCS)

## Overview
This method computes single-scattering radiance by stochastically determining the location of the first scattering event along a primary ray and then evaluating the light contribution along a fixed, pre-defined secondary scattering direction [S1, unofficial]. It differs from [Volume Single Scattering (Monte Carlo with Point Light)](2293-volume-single-scattering-monte-carlo-with-point-light.md) by replacing the point-light illumination model with a fixed-direction scattering vector and environment map sampling, effectively decoupling the scattering geometry from the light source position [S1, unofficial].

## How it works
**Inputs:**
- `vPosition`: The current pixel/fragment position (used for random state initialization) [S1, unofficial].
- `uRandSeed`: A float seed for the random number generator [S1, unofficial].
- `uExtinction`: The extinction coefficient ($\sigma_t$) of the medium [S1, unofficial].
- `uScatteringDirection`: A fixed unit vector defining the secondary scattering ray direction [S1, unofficial].
- `from`, `to`: The entry and exit points of the primary ray segment within the volume [S1, unofficial].
- `maxDistance`: The maximum length of the primary ray segment [S1, unofficial].

**Outputs:**
- `oColor`: The computed single-scattering color [S1, unofficial].

**Data Structures:**
- Random state: A 32-bit integer or hash state derived from pixel coordinates and seed [S1, unofficial].
- Vectors: `vec3` for positions and directions; `vec4` for color [S1, unofficial].

**Steps:**

1. **Initialize Random State**: Generate a deterministic random state for the current pixel using the position and seed [S1, unofficial].
   $$ \text{state} = \text{hash}(\text{uvec3}(\text{floatBitsToUint}(vPosition.x), \text{floatBitsToUint}(vPosition.y), \text{floatBitsToUint}(uRandSeed))) $$

2. **Sample Distance to First Scattering Event**: Sample the distance $d$ to the first scattering event along the primary ray from `from` to `to` using the extinction coefficient [S1, unofficial].
   $$ d = \text{sampleDistance}(\text{state}, \text{from}, \text{to}) $$
   [G] `sampleDistance` uses inverse transform sampling on the exponential distribution $P(d) = \sigma_t e^{-\sigma_t d}$ to return the distance in world units.

3. **Check for Escape**: If the sampled distance $d$ exceeds the remaining ray length (`maxDistance`), the ray escapes the volume without scattering [S1, unofficial].
   - Sample the environment map in the primary ray direction.
   - Return the environment color as the result [S1, unofficial].

4. **Update Scattering Location**: Calculate the position of the scattering event [S1, unofficial].
   $$ \text{from} = \text{mix}(\text{from}, \text{to}, d / \text{maxDistance}) $$

5. **Intersect Scattering Ray with Volume**: Determine the entry and exit bounds of the secondary ray starting at `from` in direction `uScatteringDirection` [S1, unofficial].
   $$ \text{tbounds} = \max(\text{intersectCube}(\text{from}, \text{uScatteringDirection}), 0.0) $$
   [G] `intersectCube` computes the $t_{min}$ and $t_{max}$ intersection distances with the volume bounding box. `tbounds.y` represents the exit distance $t_{max}$.

6. **Calculate End Point of Scattering Ray**:
   $$ \text{to} = \text{from} + \text{uScatteringDirection} \times \text{tbounds}.y $$

7. **Sample Volume Color**: Retrieve the diffuse color at the scattering point [S1, unofficial].
   $$ C_{diffuse} = \text{sampleVolumeColor}(\text{from}) $$
   [G] This typically involves trilinear interpolation of a 3D texture or voxel grid at `from`.

8. **Sample Environment Light**: Retrieve the light color in the scattering direction [S1, unofficial].
   $$ C_{light} = \text{sampleEnvironmentMap}(\text{uScatteringDirection}) $$
   The environment map coordinate conversion is defined as:
   $$ \text{texCoord} = \text{vec2}(\text{atan}(d.x, -d.z), \text{asin}(-d.y) \times 2.0) \times \text{INVPI} \times 0.5 + 0.5 $$
   where $\text{INVPI} \approx 0.31830988618$ ($1/\pi$) [S1, unofficial].

9. **Sample Transmittance**: Compute the transmittance along the secondary scattering ray [S1, unofficial].
   $$ T = \text{sampleTransmittance}(\text{state}, \text{from}, \text{to}) $$
   [G] `sampleTransmittance` integrates the extinction coefficient along the path using the Beer-Lambert law $T = e^{-\sigma_t \cdot \text{length}}$.

10. **Compute Final Color**:
    $$ oColor = C_{diffuse} \times C_{light} \times T $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def hash_32bit(x, y, seed):
    """Deterministic 32-bit hash from pixel coordinates and seed."""
    val = (x * 2654435761) ^ (y * 2246822519) ^ (seed * 324299679)
    return val & 0xFFFFFFFF

def sample_distance(state, sigma_t, max_dist):
    """Sample distance to first scattering event using inverse transform sampling."""
    rng = random.Random(state)
    u = rng.random()
    if sigma_t == 0:
        return max_dist
    d = -math.log(1.0 - u) / sigma_t
    return min(d, max_dist)

def intersect_cube(origin, direction, bounds_min, bounds_max):
    """Ray-AABB intersection. Returns (t_min, t_max)."""
    t_min = -math.inf
    t_max = math.inf
    for i in range(3):
        if abs(direction[i]) < 1e-6:
            if origin[i] < bounds_min[i] or origin[i] > bounds_max[i]:
                return (0.0, 0.0)
        else:
            t1 = (bounds_min[i] - origin[i]) / direction[i]
            t2 = (bounds_max[i] - origin[i]) / direction[i]
            t_enter = min(t1, t2)
            t_exit = max(t1, t2)
            t_min = max(t_min, t_enter)
            t_max = min(t_max, t_exit)
    if t_min > t_max:
        return (0.0, 0.0)
    return (t_min, t_max)

def sample_transmittance(sigma_t, from_pt, to_pt):
    """Compute transmittance along a ray segment using Beer-Lambert law."""
    dist = math.sqrt(sum((a - b)**2 for a, b in zip(from_pt, to_pt)))
    if sigma_t == 0:
        return 1.0
    return math.exp(-sigma_t * dist)

def sample_environment_map(direction, INVPI=0.31830988618):
    """Convert direction to environment map coordinates per source formula."""
    d = direction
    theta = math.atan2(d[0], -d[2])
    phi = math.asin(-d[1]) * 2.0
    tex_u = (theta * INVPI * 0.5) + 0.5
    tex_v = (phi * INVPI * 0.5) + 0.5
    tex_u = max(0.0, min(1.0, tex_u))
    tex_v = max(0.0, min(1.0, tex_v))
    return (1.0, 1.0, 1.0, 1.0)

def sample_volume_color(position):
    """Sample volume color at position."""
    return (0.5, 0.5, 0.5, 1.0)

def volume_single_scattering_monte_carlo_fixed_direction(
    v_position, u_rand_seed, u_extinction, u_scattering_direction,
    from_pt, to_pt, max_distance, bounds_min, bounds_max
):
    # 1. Initialize Random State
    state = hash_32bit(v_position[0], v_position[1], u_rand_seed)
    
    # 2. Sample Distance to First Scattering Event
    dist = sample_distance(state, u_extinction, max_distance)
    
    # 3. Check for Escape
    if dist > max_distance:
        primary_dir = [to_pt[i] - from_pt[i] for i in range(3)]
        norm = math.sqrt(sum(x**2 for x in primary_dir))
        if norm > 0:
            primary_dir = [x/norm for x in primary_dir]
        else:
            primary_dir = [0, 0, 1]
        return sample_environment_map(primary_dir)
    
    # 4. Update Scattering Location
    t = dist / max_distance
    from_pt = [from_pt[i] + t * (to_pt[i] - from_pt[i]) for i in range(3)]
    
    # 5. Intersect Scattering Ray with Volume
    tbounds = intersect_cube(from_pt, u_scattering_direction, bounds_min, bounds_max)
    t_min, t_max = tbounds
    # max(tvec2, 0.0) equivalent
    t_min = max(t_min, 0.0)
    t_max = max(t_max, 0.0)
    
    # 6. Calculate End Point of Scattering Ray
    to_scat = [from_pt[i] + u_scattering_direction[i] * t_max for i in range(3)]
    
    # 7. Sample Volume Color
    diffuse_color = sample_volume_color(from_pt)
    
    # 8. Sample Environment Light
    light_color = sample_environment_map(u_scattering_direction)
    
    # 9. Sample Transmittance
    transmittance = sample_transmittance(u_extinction, from_pt, to_scat)
    
    # 10. Compute Final Color
    o_color = [
        diffuse_color[0] * light_color[0] * transmittance,
        diffuse_color[1] * light_color[1] * transmittance,
        diffuse_color[2] * light_color[2] * transmittance,
        1.0
    ]
    return o_color
```

## Operating characteristics
- **Time Complexity**: $O(1)$ per pixel, assuming constant-time texture lookups and intersection tests [G].
- **Memory Complexity**: $O(1)$ auxiliary memory, plus storage for the volume texture and environment map [G].
- **Strengths**: Simple to implement; avoids complex multiple-scattering integration; deterministic per-pixel if seeded correctly [G].
- **Limitations**: Only models single scattering; the fixed scattering direction is a strong approximation that may not represent realistic media behavior (e.g., isotropic or Henyey-Greenstein phase functions) unless the direction is chosen carefully or randomized [G].
- **When to use**: Real-time rendering where single scattering is sufficient for visual effect (e.g., fog, smoke) and performance is critical [G].
- **When not to use**: Physically accurate simulations requiring multiple scattering or complex phase functions [G].

## Background
This method is derived from stochastic volume rendering techniques that use Monte Carlo integration to solve the rendering equation for participating media [G]. The specific variant with a fixed scattering direction simplifies the phase function evaluation by removing the angular dependency, treating the scattering as a deterministic redirection [S1, unofficial]. It is commonly used in real-time graphics engines for volumetric effects like fog or smoke where full path tracing is too expensive [G].

## Sources
[S1] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
