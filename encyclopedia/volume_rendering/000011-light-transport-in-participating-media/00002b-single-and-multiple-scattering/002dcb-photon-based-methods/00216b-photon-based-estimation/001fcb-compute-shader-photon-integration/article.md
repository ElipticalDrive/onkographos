# Compute Shader Photon Integration

Also called: MCM Renderer, MCCRenderer

## Overview

Compute Shader Photon Integration is a GPU-accelerated method for simulating light transport in participating media by parallelizing the photon tracing phase using compute shaders [S1, S2, S3, unofficial]. Unlike CPU-based photon mapping or methods that defer storage to complex spatial structures, this approach processes photons as independent random walks within a fixed number of steps, accumulating radiance estimates directly into feedback buffers (G-buffers) during the trace [S2, S3, unofficial]. It distinguishes itself from sibling methods like [Volumetric Photon Mapping](2190-volumetric-photon-mapping.md) by relying on a fixed-step null-collision random walk with incremental radiance accumulation rather than storing discrete photon hits for later density estimation [S2, S3, unofficial].

## How it works

### Inputs and Outputs

**Inputs:**
*   **Volume Data:** A 3D texture representing the medium's density, absorption, and scattering coefficients [S2, S3, unofficial].
*   **Environment Map:** A texture for sampling background radiance when photons exit the volume [S2, S3, unofficial].
*   **Camera Parameters:** Model-View-Projection (MVP) inverse matrix, resolution, and blur parameters for ray unprojection [S2, S3, unofficial].
*   **Physical Parameters:**
    *   `uMajorant`: Global majorant extinction coefficient $\sigma_{\text{majorant}}$ [S3, unofficial].
    *   `uAbsorptionCoefficient`: Base absorption multiplier [S3, unofficial].
    *   `uScatteringCoefficient`: Base scattering multiplier [S3, unofficial].
    *   `uAnisotropy` / `uScatteringBias`: Henyey-Greenstein anisotropy parameter $g$ [S2, S3, unofficial].
    *   `uSteps`: Fixed number of random walk steps per photon per frame [S2, S3, unofficial].
    *   `uMaxBounces`: Maximum scattering events allowed before forcing absorption [S2, S3, unofficial].
    *   `uColorBias`, `uAlphaBias`, `uAlphaTransfer`: Blending factors for transfer functions [S3, unofficial].

**Outputs:**
*   **Photon State Buffers:** Four `vec4` textures (G-buffers) storing the current state of all active photons [S2, S3, unofficial]:
    *   `oPosition`: $(x, y, z, 0)$
    *   `oDirection`: $(d_x, d_y, d_z, \text{bounce\_count})$
    *   `oTransmittance`: $(T_r, T_g, T_b, 0)$
    *   `oRadiance`: $(L_r, L_g, L_b, \text{sample\_count})$
*   *Note:* [S1, unofficial] also describes a raw `std430` buffer `bPhotons` of struct `Photon` accessed via `gl_GlobalInvocationID`, but the G-buffer layout is the dominant implementation in the provided evidence [S2, S3, unofficial].

### Data Structures

The photon state is stored in four separate 2D textures with `rgba32f` format [S2, S3, unofficial].

*   **Photon State Fields:**
    *   `position`: `vec3` (from `oPosition`)
    *   `direction`: `vec3` (from `oDirection`)
    *   `transmittance`: `vec3` (from `oTransmittance`)
    *   `radiance`: `vec3` (from `oRadiance`)
    *   `bounces`: `uint` (stored in `oDirection.w`)
    *   `samples`: `uint` (stored in `oRadiance.w`)

### Algorithm Steps

1.  **Initialization:**
    *   Compute the global invocation index: $idx = \text{gl\_GlobalInvocationID}.x + \text{gl\_GlobalInvocationID}.y \times \text{gl\_WorkGroupSize}.x$ [S1, unofficial].
    *   Unproject a ray from the screen space using `unprojectRand(state, vPosition, uMvpInverseMatrix, uInverseResolution, uBlur)` to obtain ray origin `from` and direction `to` [S2, S3, unofficial].
    *   Intersect the ray with the volume bounding box (unit cube) using `intersectCube(from, photon.direction)` to find entry point `tbounds = max(intersectCube(from, photon.direction), 0.0)` [S2, S3, unofficial].
    *   Initialize photon state:
        *   `photon.position = from + tbounds.x * photon.direction`
        *   `photon.direction = normalize(to - from)`
        *   `photon.transmittance = vec3(1.0)`
        *   `photon.bounces = 0`
        *   `photon.radiance = vec3(0.0)`
        *   `photon.samples = 0` [S2, S3, unofficial].

2.  **Random Walk Loop:**
    *   Iterate $i$ from $0$ to `uSteps - 1` [S2, S3, unofficial].
    *   **Step Sampling:**
        *   Generate uniform random number $r_x \in (0, 1)$ [S3, unofficial].
        *   Compute step size: $t = -\frac{\ln(r_x)}{\sigma_{\text{majorant}}}$ [S3, unofficial].
        *   Update position: `photon.position += t * photon.direction` [S2, S3, unofficial].
    *   **Boundary Check:**
        *   If `photon.position` is outside the volume bounds $[0, 1]$ in any component:
            *   Sample environment map: `envSample = sampleEnvironmentMap(photon.direction)` [S2, S3, unofficial].
            *   Compute radiance contribution: $L_{\text{sample}} = \text{photon.transmittance} \times \text{envSample.rgb}$ [S2, S3, unofficial].
            *   Update radiance incrementally: $L_{\text{new}} = L_{\text{old}} + \frac{L_{\text{sample}} - L_{\text{old}}}{N}$, where $N$ is the current sample count [S3, unofficial].
            *   Update `photon.radiance` and increment `photon.samples` [S2, S3, unofficial].
            *   Reset photon state (re-initialize for next frame/trace) [S2, S3, unofficial].
            *   Break loop [S3, unofficial].
    *   **Volume Interaction:**
        *   Sample volume color at `photon.position`: `volumeSample = sampleVolumeColor(photon.position)` [S2, S3, unofficial].
        *   Compute coefficients:
            *   $\mu_{\text{absorption}} = \text{volumeSample.a} \times \text{uAbsorptionCoefficient}$ [S3, unofficial].
            *   $\mu_{\text{scattering}} = \text{volumeSample.a} \times \text{uScatteringCoefficient}$ [S3, unofficial].
            *   $\mu_{\text{null}} = \sigma_{\text{majorant}} - \mu_{\text{absorption}} - \mu_{\text{scattering}}$ [S3, unofficial].
            *   Adjusted majorant: $\sigma_{\text{majorant}}' = \mu_{\text{absorption}} + \mu_{\text{scattering}} + |\mu_{\text{null}}|$ [S3, unofficial].
        *   Compute probabilities:
            *   $P_{\text{Null}} = \frac{|\mu_{\text{null}}|}{\sigma_{\text{majorant}}'}$ [S3, unofficial].
            *   $P_{\text{Absorption}} = \frac{\mu_{\text{absorption}}}{\sigma_{\text{majorant}}'}$ [S3, unofficial].
            *   $P_{\text{Scattering}} = \frac{\mu_{\text{scattering}}}{\sigma_{\text{majorant}}'}$ [S3, unofficial].
            *   *Note:* If `photon.bounces >= uMaxBounces`, set $P_{\text{Scattering}} = 0$ [S2, unofficial].
        *   **Interaction Roll:**
            *   Generate uniform random number $r_y \in (0, 1)$ [S3, unofficial].
            *   If $r_y < P_{\text{Absorption}}$:
                *   **Absorption:** Update transmittance: `photon.transmittance *= 1.0 - \mu_{\text{absorption}} / (\sigma_{\text{majorant}}' \times P_{\text{Absorption}})` [S3, unofficial].
            *   Else If $r_y < P_{\text{Absorption}} + P_{\text{Scattering}}$:
                *   **Scattering:** Update transmittance: `photon.transmittance *= volumeSample.rgb * \mu_{\text{scattering}} / (\sigma_{\text{majorant}}' \times P_{\text{Scattering}})` [S3, unofficial].
                *   Sample new direction using Henyey-Greenstein (see below) [S2, S3, unofficial].
                *   Increment `photon.bounces` [S2, S3, unofficial].
            *   Else:
                *   **Null Collision:** Update transmittance: `photon.transmittance *= \mu_{\text{null}} / (\sigma_{\text{majorant}}' \times P_{\text{Null}})` [S3, unofficial]. No direction change.
    *   **End Loop.**

3.  **Henyey-Greenstein Scattering:**
    *   Generate random direction $\mathbf{u}$ and uniform random $U \in (0, 1)$ [S3, unofficial].
    *   Compute cosine of scattering angle:
        $$ \cos\theta = \frac{1 + g^2 - c^2}{2g} $$
        where $c = \frac{1 - g^2}{1 - g + 2gU}$ and $g$ is the anisotropy parameter [S3, unofficial].
    *   Compute new direction:
        $$ \mathbf{d}' = \frac{\mathbf{u} + (\cos\theta - \mathbf{d} \cdot \mathbf{u})\mathbf{d}}{\|\mathbf{u} + (\cos\theta - \mathbf{d} \cdot \mathbf{u})\mathbf{d}\|} $$
        where $\mathbf{d}$ is the current direction [S3, unofficial].
    *   Update `photon.direction = d'` [S2, S3, unofficial].

4.  **Final Write:**
    *   Write the final `photon` state to the output G-buffers `oPosition`, `oDirection`, `oTransmittance`, `oRadiance` [S2, S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_shader_photon_integration(global_invocation_id, work_group_size, uniforms, textures):
    # 1. Initialization
    idx = global_invocation_id.x + global_invocation_id.y * work_group_size.x
    
    # Unproject ray from screen space with jitter
    ray_origin, ray_direction = unproject_ray(global_invocation_id, uniforms.mvp_inverse, uniforms.resolution, uniforms.blur)
    
    # Intersect with unit cube [0,1]^3
    t_bounds = intersect_unit_cube(ray_origin, ray_direction)
    
    photon_position = ray_origin + t_bounds.x * ray_direction
    photon_direction = normalize(ray_direction)
    photon_transmittance = vec3(1.0)
    photon_bounces = 0
    photon_radiance = vec3(0.0)
    photon_samples = 0
    
    # 2. Random Walk Loop
    for i in range(uniforms.uSteps):
        # Step Sampling
        r_x = random_uniform()
        t = -math.log(r_x) / uniforms.uMajorant
        photon_position += t * photon_direction
        
        # Boundary Check
        if is_out_of_bounds(photon_position):
            env_sample = sample_environment_map(photon_direction, textures.env_map)
            radiance_sample = photon_transmittance * env_sample.rgb
            
            # Incremental Radiance Update
            if photon_samples > 0:
                photon_radiance += (radiance_sample - photon_radiance) / float(photon_samples)
            else:
                photon_radiance = radiance_sample
            photon_samples += 1
            
            # Reset Photon for next trace
            photon_position, photon_direction, photon_transmittance, photon_bounces, photon_radiance, photon_samples = reset_photon()
            break
            
        # Volume Interaction
        volume_sample = sample_volume_color(photon_position, textures.volume)
        
        # Compute Coefficients
        mu_abs = volume_sample.a * uniforms.uAbsorptionCoefficient
        mu_scat = volume_sample.a * uniforms.uScatteringCoefficient
        mu_null = uniforms.uMajorant - mu_abs - mu_scat
        sigma_majorant_adj = mu_abs + mu_scat + abs(mu_null)
        
        # Compute Probabilities
        p_null = abs(mu_null) / sigma_majorant_adj
        p_abs = mu_abs / sigma_majorant_adj
        p_scat = mu_scat / sigma_majorant_adj
        
        # Max Bounces Check
        if photon_bounces >= uniforms.uMaxBounces:
            p_scat = 0.0
            
        # Interaction Roll
        r_y = random_uniform()
        
        if r_y < p_abs:
            # Absorption
            photon_transmittance *= 1.0 - mu_abs / (sigma_majorant_adj * p_abs)
        elif r_y < p_abs + p_scat:
            # Scattering
            photon_transmittance *= volume_sample.rgb * mu_scat / (sigma_majorant_adj * p_scat)
            
            # Sample New Direction (Henyey-Greenstein)
            u_rand_dir = random_direction()
            u_rand_val = random_uniform()
            g = uniforms.uAnisotropy
            
            c = (1.0 - g*g) / (1.0 - g + 2.0 * g * u_rand_val)
            cos_theta = (1.0 + g*g - c*c) / (2.0 * g)
            
            denom_vec = u_rand_dir + (cos_theta - dot(photon_direction, u_rand_dir)) * photon_direction
            photon_direction = normalize(denom_vec)
            
            photon_bounces += 1
        else:
            # Null Collision
            photon_transmittance *= mu_null / (sigma_majorant_adj * p_null)
            
    # 3. Write Output
    store_gbuffer_oPosition(idx, photon_position, textures.oPosition)
    store_gbuffer_oDirection(idx, photon_direction, photon_bounces, textures.oDirection)
    store_gbuffer_oTransmittance(idx, photon_transmittance, textures.oTransmittance)
    store_gbuffer_oRadiance(idx, photon_radiance, photon_samples, textures.oRadiance)

# Helper functions (standard operations)
def unproject_ray(inv_id, mvp_inv, resolution, blur):
    # Standard inverse projection + jitter
    uv = (inv_id.xy + random_uniform_vec2() * blur) / resolution
    # ... standard inverse MVP math ...
    return origin, direction

def intersect_unit_cube(origin, direction):
    # Slab method for unit cube
    tmin = (0.0 - origin.x) / direction.x if direction.x != 0 else -float('inf')
    tmax = (1.0 - origin.x) / direction.x if direction.x != 0 else float('inf')
    # ... similar for y, z ...
    return max(tmin, 0.0)

def is_out_of_bounds(pos):
    return any(c < 0.0 or c > 1.0 for c in pos)

def reset_photon():
    return vec3(0), vec3(0,0,1), vec3(1), 0, vec3(0), 0

def store_gbuffer_oPosition(idx, pos, tex): tex[idx] = vec4(pos, 0.0)
def store_gbuffer_oDirection(idx, dir, bounces, tex): tex[idx] = vec4(dir, float(bounces))
def store_gbuffer_oTransmittance(idx, trans, tex): tex[idx] = vec4(trans, 0.0)
def store_gbuffer_oRadiance(idx, rad, samples, tex): tex[idx] = vec4(rad, float(samples))
```

### Edge Cases and Pitfalls

*   **Out-of-Bounds Positions:** If a photon exits the volume bounds $[0, 1]$, sampling the volume texture at that position may return invalid data or cause division by zero if not handled. The algorithm explicitly checks bounds before sampling and resets the photon upon boundary exit [S3, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of photons and $S$ is the number of steps per photon (`uSteps`) [S2, S3, unofficial].
*   **Memory Complexity:** $O(N)$ for storing photon states in G-buffers [S2, S3, unofficial].
*   **Strengths:** Simple implementation, efficient use of GPU parallelism [S1, S2, unofficial].
*   **Limitations:** Fixed number of steps may not capture deep scattering effects accurately without increasing `uSteps`. Radiance estimation is implicit and accumulated over frames, requiring multiple frames for convergence [S2, S3, unofficial].

## Background

Compute Shader Photon Integration is an implementation of Monte Carlo photon integration specifically designed for GPU compute shaders [S1, unofficial]. The method leverages the parallel processing capabilities of modern GPUs to accelerate the photon tracing phase of volumetric rendering, which is traditionally computationally expensive on CPUs [S1, unofficial]. It builds on the principles of photon mapping and null-collision random walks [S2, S3, unofficial].

## Sources

[S1] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S2] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S3] UL-FRI-LGM/vpt-conductor, https://github.com/UL-FRI-LGM/vpt-conductor, fetched 2026-10-26 (unofficial)
