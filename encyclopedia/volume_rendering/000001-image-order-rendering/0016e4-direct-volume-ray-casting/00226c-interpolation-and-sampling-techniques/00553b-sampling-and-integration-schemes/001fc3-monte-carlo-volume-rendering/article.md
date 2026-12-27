# Monte Carlo Volume Rendering

Also called: Monte Carlo Scattering (MCS), Stochastic Volume Rendering

## Overview
Monte Carlo Volume Rendering is a stochastic approach to solving the volume rendering equation that avoids uniform step sampling by using random distance sampling and null-collision techniques to estimate radiance transport [S1, unofficial][S2, unofficial][S3, unofficial]. Unlike deterministic methods such as [Simpson's Rule Integration](23099-simpson-s-rule-integration.md) or [Pre-integration and Approximation Methods](12352-pre-integration-and-approximation-methods.md), it handles participating media with varying extinction coefficients by tracing photon paths through the volume, accumulating radiance estimates over multiple frames to converge to the final image [S2, unofficial].

## How it works
The method implements two primary variants: a direct ray-casting approach for single-scattering or simplified multi-scattering, and a photon-marching approach for multiple scattering using null-collision Monte Carlo. Both variants rely on stochastic distance sampling to determine interaction points.

### Inputs and Outputs
**Inputs:**
*   Volume data: 3D texture (`sampler3D`) storing density/extinction coefficients and color [S2, unofficial].
*   Transfer function: 2D texture mapping density/gradient to RGBA [S2, unofficial].
*   Environment map: 2D texture for distant light sources [S2, unofficial].
*   Camera matrices: Inverse Model-View-Projection (MVP) matrix for ray unprojection [S2, unofficial][S3, unofficial].
*   Parameters: Extinction ($\sigma_t$), albedo ($\omega$), majorant ($\sigma_{max}$), scattering bias ($g$), max bounces, max steps [S2, unofficial].

**Outputs:**
*   Accumulated color buffer (framebuffer object) for iterative averaging [S2, unofficial].
*   Photon state buffers (position, direction, transmittance, radiance, bounces, samples) for compute shader passes [S2, unofficial].

### Data Structures
**Photon State (Compute Shader Buffers):**
Stored in `vec4` textures/buffers.
*   `position`: `vec3` (x, y, z coordinates).
*   `direction`: `vec3` (normalized scattering direction).
*   `bounces`: `uint` (stored in `w` component of `vec4`).
*   `transmittance`: `vec3` (accumulated transmittance factor).
*   `radiance`: `vec3` (accumulated radiance estimate).
*   `samples`: `uint` (stored in `w` component of `vec4`).

**Random Number Generator State:**
*   Seed derived from fragment position and frame offset: `seed = vPosition + rand(vec2(uOffset, uOffset))` [S2, unofficial].
*   Hash-based initialization: `seed = hash(pixel_position + uRandSeed)` [S3, unofficial].

### Algorithm Steps
#### Variant 1: Direct Ray Casting with Stochastic Distance Sampling
This variant traces a primary ray and a single secondary scattering ray, using exponential distribution for distance sampling [S3, unofficial].

1.  **Ray Initialization:**
    *   Unproject screen coordinates to get ray origin $\mathbf{v}_{from}$ and direction endpoint $\mathbf{v}_{to}$ using the inverse MVP matrix [S2, unofficial][S3, unofficial].
    *   Intersect ray with volume bounding box (unit cube or scaled volume). Get entry distance $t_{entry}$ and exit distance $t_{exit}$ [S2, unofficial][S3, unofficial].
    *   If no intersection ($t_{entry} \ge t_{exit}$), sample environment map and return [S2, unofficial][S3, unofficial].
    *   Calculate ray segment length $L = t_{exit} - t_{entry}$ and max distance $t_{max} = t_{exit}$ [S3, unofficial].

2.  **Stochastic Distance Sampling (Primary Ray):**
    *   Initialize distance $d = 0.0$ and inverse majorant $inv\sigma_{max} = 1.0 / \sigma_{max}$ [S2, unofficial].
    *   Loop:
        *   Generate random number $r_1$ [S2, unofficial][S3, unofficial].
        *   Update distance: $d_{new} = d_{old} - \frac{\ln(1 - r_1)}{\sigma_{max}}$ [S2, unofficial].
        *   If $d_{new} > t_{max}$, break loop [S2, unofficial][S3, unofficial].
        *   Sample volume color `diffuseColor` at position $\mathbf{p} = \mathbf{v}_{from} + \frac{d_{new}}{t_{max}}(\mathbf{v}_{to} - \mathbf{v}_{from})$ [S2, unofficial].
        *   Sample alpha $\alpha$ from volume.
        *   Check scattering condition: If $r_2 < \alpha \cdot inv\sigma_{max}$, break loop and return $d_{new}$ as scattering distance [S2, unofficial]. (Note: [S3, unofficial] describes this as "density sample passes").

3.  **Scattering Event Processing:**
    *   If $d_{new} > t_{max}$, sample environment map and return [S3, unofficial].
    *   Calculate scattering point $\mathbf{p}_{scat} = \mathbf{v}_{from} + \frac{d_{new}}{t_{max}}(\mathbf{v}_{to} - \mathbf{v}_{from})$ [S2, unofficial].
    *   Sample diffuse color `diffuseColor` at $\mathbf{p}_{scat}$ [S2, unofficial][S3, unofficial].
    *   Sample light color `lightColor` from environment map in scattering direction $\mathbf{u}_{scatteringDirection}$ [S2, unofficial][S3, unofficial].
    *   Calculate transmittance from $\mathbf{p}_{scat}$ to volume exit in scattering direction using `sampleTransmittance` [S2, unofficial][S3, unofficial].

4.  **Transmittance Sampling:**
    *   Initialize $T = 1.0$ [S2, unofficial].
    *   Loop:
        *   Generate random number $r_1$.
        *   Update distance $d$ using exponential distribution with $\sigma_{max}$ [S2, unofficial].
        *   If $d > t_{max}$, break.
        *   Sample volume alpha $\alpha$.
        *   Update transmittance: $T_{new} = T_{old} \cdot (1 - \alpha \cdot inv\sigma_{max})$ [S2, unofficial].
    *   Return $T$ [S2, unofficial].

5.  **Final Color Computation:**
    *   $\mathbf{C}_{out} = \text{diffuseColor} \cdot \text{lightColor} \cdot T$ [S2, unofficial][S3, unofficial].

#### Variant 2: Photon Marching with Null-Collision Monte Carlo
This variant traces photons through the volume using a compute shader, handling multiple scattering events via null-collision technique [S2, unofficial].

1.  **Photon Initialization (Reset Shader):**
    *   Calculate screen coordinates from global invocation ID [S2, unofficial].
    *   Unproject to get ray origin $\mathbf{p}_{from}$ and direction $\mathbf{d}$ [S2, unofficial].
    *   Normalize $\mathbf{d}$ [S2, unofficial].
    *   Intersect ray with volume cube to get entry bounds $[t_{entry}, t_{exit}]$ [S2, unofficial].
    *   Set photon position: $\mathbf{p} = \mathbf{p}_{from} + t_{entry} \cdot \mathbf{d}$ [S2, unofficial].
    *   Initialize transmittance $\mathbf{T} = (1, 1, 1)$, radiance $\mathbf{L} = (0, 0, 0)$, bounces $= 0$, samples $= 0$ [S2, unofficial].

2.  **Photon Marching Loop (Compute Shader):**
    *   For $i = 0$ to $uSteps$:
        *   Generate random number $r$ [S2, unofficial].
        *   Compute step size $t = -\frac{\ln(r.x)}{\sigma_{majorant}}$ [S2, unofficial].
        *   Update position: $\mathbf{p} \leftarrow \mathbf{p} + t \cdot \mathbf{d}$ [S2, unofficial].
        *   Sample volume color `volumeSample` at $\mathbf{p}$ [S2, unofficial].
        *   Compute absorption coefficient: $\mu_{abs} = \text{volumeSample}.a \cdot \sigma_{absorption}$ [S2, unofficial].
        *   Compute scattering coefficient: $\mu_{scat} = \text{volumeSample}.a \cdot \sigma_{scattering}$ [S2, unofficial].
        *   Compute null collision coefficient: $\mu_{null} = \sigma_{majorant} - \mu_{abs} - \mu_{scat}$ [S2, unofficial].
        *   Compute majorant: $\sigma_{majorant} = \mu_{abs} + \mu_{scat} + |\mu_{null}|$ [S2, unofficial].
        *   Compute probabilities:
            *   $P_{null} = \frac{|\mu_{null}|}{\sigma_{majorant}}$ [S2, unofficial].
            *   $P_{abs} = \frac{\mu_{abs}}{\sigma_{majorant}}$ [S2, unofficial].
            *   $P_{scat} = \frac{\mu_{scat}}{\sigma_{majorant}}$ [S2, unofficial].
        *   Check bounds: If $\mathbf{p}$ is outside volume, sample environment map, add to radiance estimate, reset photon, and continue to next step [S2, unofficial].
        *   Check collision type using $r.y$:
            *   If $r.y < P_{abs} + P_{scat}$ (Scattering/Absorption):
                *   Generate new random $r$ [S2, unofficial].
                *   Update transmittance: $\mathbf{T} \leftarrow \mathbf{T} \cdot \text{volumeSample}.rgb \cdot \frac{\mu_{scat}}{\sigma_{majorant} \cdot P_{scat}}$ [S2, unofficial].
                *   Sample new direction $\mathbf{d}$ using Henyey-Greenstein phase function with bias $g$ [S2, unofficial].
                *   Increment bounces [S2, unofficial].
            *   Else (Null Collision):
                *   Update transmittance: $\mathbf{T} \leftarrow \mathbf{T} \cdot \frac{\mu_{null}}{\sigma_{majorant} \cdot P_{null}}$ [S2, unofficial].

3.  **Accumulation:**
    *   Write photon state to output buffers [S2, unofficial].
    *   In a separate pass, accumulate radiance estimates into the color buffer using running average:
        $$ \mathbf{C}_{avg} = \mathbf{C}_{avg} + \frac{\mathbf{C}_{new} - \mathbf{C}_{avg}}{N} $$
        where $N$ is the current frame number [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_distance(ray_from, ray_to, sigma_max, max_distance, seed):
    dist = 0.0
    inv_sigma_max = 1.0 / sigma_max
    while dist <= max_distance:
        r1 = random_float(seed)
        dist -= math.log(1.0 - r1) * inv_sigma_max
        if dist > max_distance:
            break
        pos = mix(ray_from, ray_to, dist / max_distance)
        alpha = sample_volume_alpha(pos)
        r2 = random_float(seed)
        if r2 < alpha * inv_sigma_max:
            return dist, pos
    return max_distance, None

def sample_transmittance(ray_from, ray_to, sigma_max, max_distance, seed):
    T = 1.0
    inv_sigma_max = 1.0 / sigma_max
    while True:
        r1 = random_float(seed)
        dist = -math.log(1.0 - r1) * inv_sigma_max
        if dist > max_distance:
            break
        pos = mix(ray_from, ray_to, dist / max_distance)
        alpha = sample_volume_alpha(pos)
        T *= (1.0 - alpha * inv_sigma_max)
    return T

def photon_march(photon, sigma_majorant, steps):
    for i in range(steps):
        r = random_vector2(photon.seed)
        t = -math.log(r.x) / sigma_majorant
        photon.position += t * photon.direction
        
        vol_sample = sample_volume(photon.position)
        mu_abs = vol_sample.a * absorption_coeff
        mu_scat = vol_sample.a * scattering_coeff
        mu_null = sigma_majorant - mu_abs - mu_scat
        sigma_majorant = mu_abs + mu_scat + abs(mu_null)
        
        p_null = abs(mu_null) / sigma_majorant
        p_abs = mu_abs / sigma_majorant
        p_scat = mu_scat / sigma_majorant
        
        if not in_volume(photon.position):
            env_color = sample_environment(photon.direction)
            photon.radiance += env_color
            reset_photon(photon)
            continue
            
        if r.y < p_abs + p_scat:
            r2 = random_float(photon.seed)
            photon.transmittance *= vol_sample.rgb * (mu_scat / (sigma_majorant * p_scat))
            photon.direction = sample_henyey_greenstein(photon.direction, bias)
            photon.bounces += 1
        else:
            photon.transmittance *= (mu_null / (sigma_majorant * p_null))
```

### Parameters and Typical Values
*   $\sigma_{max}$ (uSigmaMax/uMajorant): Maximum extinction coefficient. Default: 2.0 [S2, unofficial].
*   $\sigma_{absorption}$ (uAbsorptionCoefficient): Base absorption multiplier. Default: 1.0 [S2, unofficial].
*   $\sigma_{scattering}$ (uScatteringCoefficient): Base scattering multiplier. Default: 1.0 [S2, unofficial].
*   Albedo ($\omega$): Ratio of scattering to extinction. Range: 0-1. Default: 0.5 [S2, unofficial].
*   Bias ($g$): Henyey-Greenstein anisotropy. Default: 0.0 [S2, unofficial].
*   Max Bounces: Maximum scattering events per photon. Default: 8 [S2, unofficial].
*   Steps: Number of integration steps per photon trace. Default: 512 [S2, unofficial].
*   Resolution: Render buffer resolution. Default: 512x512 [S2, unofficial].
*   Workgroup: Compute shader local size. Default: 8x8 [S2, unofficial].

### Edge Cases and Pitfalls
*   **Precision:** Logarithmic distance sampling requires careful handling of random number ranges to avoid $\ln(0)$ [S2, unofficial].
*   **Boundaries:** Rays missing the volume must be handled by sampling the environment map [S2, unofficial][S3, unofficial].
*   **Null Collision:** If $\sigma_{majorant}$ is too close to the actual extinction, variance increases. If too large, efficiency drops due to many null collisions [S2, unofficial].
*   **Accumulation:** Requires multiple frames to converge. Single-frame results are noisy [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Scales with the number of pixels, steps per photon, and bounces [G].
*   **Memory Complexity:** Scales with the number of pixels for the accumulation buffer [G].
*   **Performance:** Converges slowly due to stochastic nature, requiring many frames for low noise [S2, unofficial].
*   **Strengths:** Handles complex scattering phase functions and high dynamic range extinction efficiently; no need for uniform grid traversal [S1, unofficial][S2, unofficial].
*   **Limitations:** Noisy output; requires accumulation over time; sensitive to parameter tuning (majorant, steps) [S2, unofficial].
*   **When to Use:** Participating media with complex scattering properties where deterministic methods are too slow or inaccurate [S1, unofficial][S2, unofficial].
*   **When Not to Use:** Real-time applications requiring immediate feedback without accumulation; homogeneous media where uniform sampling is sufficient [S1, unofficial].

## Background
Monte Carlo Volume Rendering was introduced as an alternative to uniform sampling to handle non-homogeneous volumes and complex light transport [S1, unofficial]. The null-collision technique allows for efficient sampling in media where the extinction coefficient varies significantly [S2, unofficial]. The method is implemented in open-source projects like `vpt`, demonstrating its practical applicability in GPU-based rendering pipelines [S3, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S3] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
