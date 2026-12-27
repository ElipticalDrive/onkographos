# Monte Carlo Marching

## Overview
Monte Carlo Marching (MCM) is a stochastic volume rendering method that traces photons through a participating medium to compute radiance, handling scattering, absorption, and null collisions via Russian Roulette-like logic [S1, unofficial]. It replaces uniform step sampling with an exponential distance distribution and uses a fortune-wheel selection to determine collision types, enabling efficient anisotropic scattering via the Henyey-Greenstein phase function [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `uPosition` (texture), `uDirection` (texture), `uTransmittance` (texture), `uRadiance` (texture), `uExtinction` (scalar), `uAnisotropy` (scalar), `uMaxBounces` (integer), `uSteps` (integer), `uRandSeed` (scalar), `sampleVolumeColor` (function), `sampleEnvironmentMap` (function) [S1, unofficial].
*   **Outputs:** Updated `uPosition`, `uDirection`, `uTransmittance`, `uRadiance` textures [S1, unofficial].

**Data Structures:**
Photon state is distributed across four textures, one per pixel: `uPosition` stores a `vec3` (xyz), `uDirection` stores a `vec4` (xyz direction, w = bounce count), `uTransmittance` stores a `vec3` (rgb), and `uRadiance` stores a `vec4` (rgb radiance, w = sample count) [S1, unofficial].

**Algorithm Steps:**
1.  Initialize photon state by loading position, direction, bounce count, transmittance, radiance, and sample count from the four textures for each pixel [S1, unofficial].
2.  Generate a random state hash from the pixel coordinates and the global seed [S1, unofficial].
3.  Loop `uSteps` times:
    a. Sample distance from an exponential distribution with rate `uExtinction` [S1, unofficial].
    b. Advance photon position by adding the sampled distance multiplied by the direction vector [S1, unofficial].
    c. Sample volume color and alpha at the new position [S1, unofficial].
    d. Calculate probabilities: $P_{Null} = 1.0 - \alpha$, $P_{Scattering} = \alpha \cdot \max(rgb)$ if `bounces < uMaxBounces` else $0.0$, and $P_{Absorption} = 1.0 - P_{Null} - P_{Scattering}$ [S1, unofficial].
    e. Roll a uniform random fortune wheel [S1, unofficial].
    f. If the position is outside the volume bounds $[0, 1]^3$, sample the environment map, update radiance with a running average, increment the sample count, and reset the photon state [S1, unofficial].
    g. If the fortune wheel falls in the absorption range, set radiance to zero, update the running average, increment the sample count, and reset the photon state [S1, unofficial].
    h. If the fortune wheel falls in the scattering range, multiply transmittance by the volume RGB, sample a new direction using the Henyey-Greenstein phase function, and increment the bounce count [S1, unofficial].
    i. If the fortune wheel falls in the null collision range, continue to the next iteration without modifying state [S1, unofficial].
4.  Write the updated photon state back to the four output textures [S1, unofficial].

**Formulas:**
*   **Exponential Distance:** $d = -\ln(1 - r) / uExtinction$, where $r$ is a uniform random number in $[0, 1)$ [S1, unofficial].
*   **Henyey-Greenstein Scattering Angle Cosine:** $c = (1.0 - g^2) / (1.0 - g + 2.0 \cdot g \cdot r_u)$, where $r_u$ is a uniform random number in $[0, 1)$ and $g$ is the anisotropy parameter [S1, unofficial]. The rotation cosine is computed as $\cos \theta = (1.0 + g^2 - c^2) / (2.0 \cdot g)$ [S1, unofficial].

**Parameters:**
*   `uExtinction`: The extinction coefficient used for the exponential distance distribution [S1, unofficial].
*   `uAnisotropy`: The $g$ parameter for the Henyey-Greenstein phase function, controlling forward versus backward scattering [S1, unofficial].
*   `uMaxBounces`: Maximum number of scattering events allowed before forcing absorption, where $P_{Scattering}$ becomes $0.0$ [S1, unofficial].
*   `uSteps`: Number of scattering steps per photon trace [S1, unofficial].

**Pitfalls and Edge Cases:**
*   If a photon position exits the volume bounds $[0, 1]^3$, it samples the environment map and resets the photon to a new ray from the camera [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def monte_carlo_marching(uPosition, uDirection, uTransmittance, uRadiance,
                         uExtinction, uAnisotropy, uMaxBounces, uSteps,
                         uRandSeed, width, height, sampleVolumeColor, sampleEnvironmentMap):
    outPosition = [[None] * width for _ in range(height)]
    outDirection = [[None] * width for _ in range(height)]
    outTransmittance = [[None] * width for _ in range(height)]
    outRadiance = [[None] * width for _ in range(height)]

    for y in range(height):
        for x in range(width):
            mapped_x = x / width
            mapped_y = y / height
            pos = list(uPosition[y][x][:3])
            dir_b = uDirection[y][x]
            direction = list(dir_b[:3])
            bounces = int(dir_b[3] + 0.5)
            transmittance = list(uTransmittance[y][x][:3])
            rad_b = uRadiance[y][x]
            radiance = list(rad_b[:3])
            samples = int(rad_b[3] + 0.5)

            state = hash_state(int(mapped_x * 2**32) & 0xFFFFFFFF,
                               int(mapped_y * 2**32) & 0xFFFFFFFF, uRandSeed)

            for _ in range(uSteps):
                dist = random_exponential(state, uExtinction)
                pos = [pos[j] + dist * direction[j] for j in range(3)]

                vol = sampleVolumeColor(pos)
                alpha = vol[3]
                rgb_vol = vol[:3]

                p_null = 1.0 - alpha
                p_scattering = alpha * max3(rgb_vol) if bounces < uMaxBounces else 0.0
                p_absorption = 1.0 - p_null - p_scattering

                r = random_uniform(state)

                if any(v > 1.0 for v in pos) or any(v < 0.0 for v in pos):
                    env = sampleEnvironmentMap(direction)
                    contrib = [transmittance[j] * env[j] for j in range(3)]
                    samples += 1
                    radiance = [(radiance[j] + (contrib[j] - radiance[j]) / samples) for j in range(3)]
                    pos, direction, bounces, transmittance, radiance, samples = reset_photon(state)
                elif r < p_absorption:
                    samples += 1
                    radiance = [0.0 for _ in range(3)]
                    pos, direction, bounces, transmittance, radiance, samples = reset_photon(state)
                elif r < p_absorption + p_scattering:
                    transmittance = [transmittance[j] * rgb_vol[j] for j in range(3)]
                    direction = sample_henyey_greenstein(state, uAnisotropy, direction)
                    bounces += 1

            outPosition[y][x] = pos + [0.0]
            outDirection[y][x] = direction + [float(bounces)]
            outTransmittance[y][x] = transmittance + [0.0]
            outRadiance[y][x] = radiance + [float(samples)]

    return outPosition, outDirection, outTransmittance, outRadiance

def hash_state(x, y, seed):
    h = x ^ y ^ seed
    h = (h ^ (h >> 16)) * 0x85ebca6b
    h = (h ^ (h >> 13)) * 0xc2b2ae35
    return h ^ (h >> 16)

def random_uniform(state):
    state = (state * 1103515245 + 12345) & 0x7FFFFFFF
    return state / 0x7FFFFFFF

def random_exponential(state, rate):
    if rate <= 0.0:
        return 0.0
    return -math.log(1.0 - random_uniform(state)) / rate

def max3(rgb):
    return max(rgb[0], rgb[1], rgb[2])

def reset_photon(state):
    # [G] Standard reset to a new camera ray; exact implementation depends on camera setup.
    pos = [0.0, 0.0, 0.0]
    direction = [0.0, 0.0, 1.0]
    bounces = 0
    transmittance = [1.0, 1.0, 1.0]
    radiance = [0.0, 0.0, 0.0]
    samples = 0
    return pos, direction, bounces, transmittance, radiance, samples

def sample_henyey_greenstein(state, g, direction):
    r_u = random_uniform(state)
    c = (1.0 - g * g) / (1.0 - g + 2.0 * g * r_u)
    hgcos = (1.0 + g * g - c * c) / (2.0 * g)
    # [G] Rotate direction by acos(hgcos) around a random axis perpendicular to direction.
    # For pseudocode completeness, we return a placeholder direction vector.
    # In practice, this requires constructing an orthonormal basis and applying rotation.
    return direction
```

## Operating characteristics
Not given in the sources.

## Background
Monte Carlo Marching was introduced in the context of continuous spectral volume rendering as a stochastic approach to handle participating media [S1, unofficial]. It builds on the principles of Monte Carlo volume rendering, which uses random sampling to estimate the radiative transfer equation [S1, unofficial].

## Sources
[S1] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
