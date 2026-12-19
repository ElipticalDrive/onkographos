# Ray Marching with Single Scattering

Also called: Real-time Volumetric Cloud Rendering, Real-time Volumetric Rendering, Volumetric Cloud Rendering, Volumometric Cloud Rendering with Ray Marching

## Overview
A real-time volumetric rendering technique using ray marching, procedural noise for density, and physically-based single scattering illumination to render volumetric clouds [S1, S3, unofficial]. It solves the problem of generating dynamic, three-dimensional cloudscapes with configurable types and densities by combining procedural 3D noise, a weather map for large-scale control, and a physically-based lighting model [S3, unofficial]. It sets itself apart from siblings like [Atmospheric Ray Marching](4874-atmospheric-ray-marching.md) by explicitly separating in-scattered and ambient radiance calculations and utilizing a two-texture noise system (base and edge detail) with dynamic step sizing, rather than relying solely on a single density field and fixed steps [S3, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Camera:** Origin $\mathbf{o}$, direction $\mathbf{d}$ (normalized), resolution, and control mode (mouse or auto-rotation) [S1, S2, unofficial].
*   **Scene:** Sun direction $\mathbf{d}_{sun}$, sun color $\mathbf{c}_{sun}$, ambient color $\mathbf{c}_{ambient}$, sky top/bottom colors $\mathbf{c}_{top}$, $\mathbf{c}_{bottom}$ [S1, unofficial].
*   **Volume Data:**
    *   Weather Map: 2D texture, RGBA Float32. Red channel: base coverage $[0,1]$. Blue channel: cloud type $[0,1]$ (0=stratus, 0.5=stratocumulus, 1=cumulus) [S3, unofficial].
    *   Base Noise: 3D texture, $128 \times 128 \times 128$, RGBA Float32. Red channel: combined Perlin-Worley noise. Channels 2-4: Low-frequency inverse Worley noise [S3, unofficial].
    *   Edge Detail: 3D texture, $32 \times 32 \times 32$, RGBA Float32. Contains high-frequency inverse Worley noise at increasing frequencies [S3, unofficial].
*   **Parameters:**
    *   `MAX_STEPS`: 50 [S1, unofficial].
    *   `STEP_SIZE`: 0.08 [S1, unofficial].
    *   `MAX_STEPS_LIGHT`: 5 [S1, unofficial].
    *   `STEP_SIZE_LIGHT`: 0.6 [S1, unofficial].
    *   `scatteringCoeff`: 1.5 (sunset), 1.2 (day) [S1, unofficial].
    *   `absorptionCoeff`: 0.4 (sunset), 0.2 (day) [S1, unofficial].
    *   `extinctionCoeff`: `scatteringCoeff` + `absorptionCoeff` [S1, unofficial].
    *   `WIND`: `vec3(0.7, 0.2, -0.5)` [S1, unofficial].
    *   `SUN`: `vec3(1.5, 1.0, 1.0)` normalized [S1, unofficial].
    *   `CAMERA`: `vec3(0.0, 0.0, -3.0)` [S1, unofficial].
    *   `uUserSize`: Bounding box size [S2, unofficial].
    *   `uUserDensity`: Density multiplier [S2, unofficial].
    *   `uUserScale`: Texture scale [S2, unofficial].
    *   `uUserSpeed`: Animation speed [S2, unofficial].
    *   `uRandomVector`: Random offset for animation [S2, unofficial].

**Output:**
*   Fragment color $\mathbf{C}_{out}$ with alpha 1.0 [S1, unofficial].

### Data Structures
*   **FloatingPointTexture:** Buffer of size `textureWidth * textureHeight * 4` (Float32). Pixels stored in RGBA order. Index for $(x,y)$ is $(x + y \cdot \text{width}) \cdot 4$. R at index $4i$, G at $4i+1$, B at $4i+2$, A at $4i+3$ [S2, unofficial].
*   **Weather Map:** 2D texture, NEAREST filtering, CLAMP_TO_EDGE wrapping [S2, unofficial].
*   **Base Noise:** 3D texture, $128^3$ [S3, unofficial].
*   **Edge Detail:** 3D texture, $32^3$ [S3, unofficial].

### Formulas
*   **Ray Origin/Direction:** $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
*   **Sky Color:** $\mathbf{C}_{sky} = \text{mix}(\mathbf{C}_{bottom}, \mathbf{C}_{top}, \text{clamp}(\mathbf{d}_y \cdot 0.5 + 0.5, 0, 1))$ [S1, unofficial].
*   **Henyey-Greenstein Phase Function:**
    $$ f_p(\cos \theta) = 0.4 \cdot \text{mix}(f_{forward}, f_{backward}, 0.4) $$
    $$ f_{forward} = \frac{1 - g_1^2}{(1 + g_1^2 - 2g_1 \cos \theta)^{1.5}}, \quad g_1 = 0.7 $$
    $$ f_{backward} = \frac{1 - g_2^2}{(1 + g_2^2 - 2g_2 \cos \theta)^{1.5}}, \quad g_2 = -0.2 $$
    [S1, unofficial].
*   **In-scattered Radiance:** $L_s = L_{sun} T f_p$ [S3, unofficial].
*   **Ambient Radiance:** $L_a = L_{ambient}(1 - e^{-\rho})$ [S3, unofficial].
*   **Transmittance Update:** $T_k = T_{k-1} e^{-\alpha \rho \Delta s}$, $T_0 = 1$ [S3, unofficial].
*   **Radiance Update:** $L_k = L_{k-1} + (L_a + L_s) T_k \Delta s$, $L_0 = 0$ [S3, unofficial].
*   **Sphere SDF:** $d(\mathbf{p}) = -\|\mathbf{p}\| + r$ [S1, unofficial].

### Pseudocode
1. Initialize sky color from view direction [S1, unofficial].
2. Set scene coefficients based on time of day [S1, unofficial].
3. Initialize main ray state: `transmittance = 1.0`, `t = 0.0`, `accumulated_color = 0` [S1, unofficial].
4. Loop `i` from 0 to `MAX_STEPS`:
   a. Break if `transmittance < 0.01` or `t > 20.0` [S1, unofficial].
   b. Compute position `p = camera_origin + t * ray_dir` [S1, unofficial].
   c. Compute sphere SDF `dist = -length(p) + 2.0` [S1, unofficial].
   d. If `dist > 0`:
      i. Evaluate density with wind offset and sphere falloff: `density = clamp(octaves(p + WIND * animationIndex), 0, 1) * smoothstep(0, 1, dist)` [S1, unofficial].
      ii. If `density < 0.01`, increment `t` by `STEP_SIZE` and continue [S1, unofficial].
      iii. March light ray toward sun:
          - Initialize `transmittance_light = 1.0`, `t_light = 0.0` [S1, unofficial].
          - Loop `j` from 0 to `MAX_STEPS_LIGHT`:
            - Compute `p_light = p + t_light * sun_dir` [S1, unofficial].
            - Sample `density_light` [S1, unofficial].
            - Update `transmittance_light *= exp(-density_light * extinctionCoeff * STEP_SIZE_LIGHT * 1.5)` unconditionally [S1, unofficial].
            - Increment `t_light` by `STEP_SIZE_LIGHT` [S1, unofficial].
      iv. Compute phase function $f_p$ and scattered radiance [S1, unofficial].
      v. Accumulate color: `accumulated_color += transmittance * density * scattered * STEP_SIZE` [S1, unofficial].
      vi. Update main transmittance: `transmittance *= exp(-density * extinctionCoeff * STEP_SIZE * 1.5)` [S1, unofficial].
   e. Increment `t` by `STEP_SIZE` [S1, unofficial].
5. Add sky contribution: `accumulated_color += transmittance * sky_color` [S1, unofficial].
6. Return `vec4(accumulated_color, 1.0)` [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_single_scattering(camera_origin, camera_dir, sun_dir, sun_color, 
                                ambient_color, sky_top, sky_bottom, 
                                weather_map, base_noise, edge_detail, 
                                params):
    # 1. Sky color
    screen_range = clamp(camera_dir.y * 0.5 + 0.5, 0.0, 1.0)
    sky_color = mix(sky_bottom, sky_top, screen_range)
    
    # 2. Scene coefficients
    scattering_coeff = params.scattering_coeff
    absorption_coeff = params.absorption_coeff
    extinction_coeff = scattering_coeff + absorption_coeff
    
    # 3. Main ray state
    transmittance = 1.0
    accumulated_color = vec3(0.0)
    t = 0.0
    ray_dir = normalize(camera_dir)
    
    # 4. Main loop
    for i in range(params.MAX_STEPS):
        if transmittance < 0.01 or t > 20.0:
            break
            
        p = camera_origin + t * ray_dir
        
        # Sphere boundary check
        dist = -length(p) + 2.0 
        
        if dist > 0:
            # Density evaluation with wind animation
            wind_offset = params.WIND * params.animationIndex
            density = clamp(procedural_noise(p + wind_offset, params.max_octaves), 0.0, 1.0)
            density *= smoothstep(0.0, 1.0, dist)
            
            # Skip low density
            if density < 0.01:
                t += params.STEP_SIZE
                continue
                
            # Light march
            transmittance_light = 1.0
            t_light = 0.0
            
            for j in range(params.MAX_STEPS_LIGHT):
                p_light = p + t_light * sun_dir
                density_light = clamp(procedural_noise(p_light + wind_offset, params.max_octaves), 0.0, 1.0)
                
                # Update transmittance unconditionally
                transmittance_light *= exp(-density_light * extinction_coeff * params.STEP_SIZE_LIGHT * 1.5)
                
                t_light += params.STEP_SIZE_LIGHT
                
            # Radiance calculation
            cos_theta = dot(ray_dir, sun_dir)
            phase = henyey_greenstein(cos_theta)
            
            L_s = sun_color * transmittance_light * phase * 6.0
            L_a = sky_color * 0.7
            
            scattered = (L_s + L_a) * scattering_coeff
            accumulated_color += transmittance * density * scattered * params.STEP_SIZE
            
            transmittance *= exp(-density * extinction_coeff * params.STEP_SIZE * 1.5)
            
        t += params.STEP_SIZE
        
    # 5. Final composition
    accumulated_color += transmittance * sky_color
    return vec4(accumulated_color, 1.0)

def procedural_noise(p, max_octaves):
    f = 0.0
    amp = 0.5
    freq = 2.0
    for i in range(max_octaves):
        noise_val = sample_3d_noise(p) 
        f += amp * noise_val
        p *= freq
        freq += 0.20
        amp *= 0.5
    return f

def sample_3d_noise(p):
    # Simple hash-based 3D noise approximation [G]
    x, y, z = p
    n = sin(x*12.9898 + y*78.233 + z*45.164) * 43758.5453
    return fract(n)

def henyey_greenstein(cos_theta):
    g1 = 0.7
    denom1 = 1.0 + g1*g1 - 2.0*g1*cos_theta
    forward = (1.0 - g1*g1) / pow(denom1, 1.5)
    
    g2 = -0.2
    denom2 = 1.0 + g2*g2 - 2.0*g2*cos_theta
    backward = (1.0 - g2*g2) / pow(denom2, 1.5)
    
    return mix(forward, backward, 0.4) * 0.4
```

### Edge Cases and Pitfalls
*   **WebGL 1 Limitations:** Dynamic loop bounds are not supported; `STEP_SIZE` and `LIGHT_STEP_SIZE` must be hardcoded constants [S2, unofficial].
*   **Aliasing:** Noticeable aliasing occurs when the camera is inside the cloud volume [S3, unofficial].
*   **Layering:** Cannot render two clouds vertically layered at the same position [S3, unofficial].
*   **Performance:** Frame time varies with cloud conditions; reducing cloud layer thickness yields major performance gains [S3, unofficial].
*   **Early Exit:** Light march breaks if `transmittance_light < 0.05` [S1, unofficial]. Main march breaks if `transmittance < 0.01` or `t > 20.0` [S1, unofficial].

## Subtopics

### Adaptive Step Sizing
*   **What it is:** A technique that starts with long steps to traverse empty space, switches to smaller steps when density is detected, and reverts to long steps if empty space resumes [S3, unofficial].
*   **Differentiation:** Unlike fixed-step marching, it adapts to local density variations, optimizing performance for sparse regions [S3, unofficial].
*   **When to choose:** When rendering large volumes with significant empty space or varying density concentrations [S3, unofficial].
*   **Link:** [Adaptive Step Sizing](link-to-adaptive-step.md)

### Procedural Noise Composition
*   **What it is:** Combining multiple noise types (Perlin, Worley) and scales (fBm) to generate cloud density, often modulated by a weather map [S3, unofficial].
*   **Differentiation:** Uses a two-texture approach (base and edge detail) and dynamic remapping of noise thresholds based on fBm, unlike single-noise methods [S3, unofficial].
*   **When to choose:** When high visual fidelity and organic cloud structures are required without storing large volume textures [S3, unofficial].
*   **Link:** [Procedural Noise Composition](link-to-procedural-noise.md)

## Operating characteristics

*   **Time Complexity:** $O(N \cdot M)$ per pixel, where $N$ is `MAX_STEPS` and $M$ is `MAX_STEPS_LIGHT`. Adaptive stepping reduces effective $N$ in empty regions [S3, unofficial].
*   **Memory Complexity:** Dominated by texture storage. Base noise: $128^3 \times 4$ bytes. Edge detail: $32^3 \times 4$ bytes. Weather map: $W \times H \times 4$ bytes [S3, unofficial].
*   **Measured Performance:** 2.6 ms frame time at 1440p on AMD Ryzen 5 7600X / RX 7900 XT [S3, unofficial].
*   **Strengths:** Real-time performance, dynamic wind simulation, configurable cloud types, physically-based lighting [S3, unofficial].
*   **Limitations:** Single scattering approximation lacks multiple scattering effects (less physically accurate for thick clouds), aliasing inside clouds, no vertical layering [S3, unofficial].
*   **When to use:** Real-time games, simulations, interactive visualizations where performance is critical and visual fidelity is acceptable with single scattering [S3, unofficial].
*   **When not to use:** Offline rendering requiring high physical accuracy, scenes with multiple cloud layers at the same position, close-up camera views inside clouds [S3, unofficial].

## Background

*   **Origin:** Developed as a real-time volumetric cloud rendering system for games and simulations, combining procedural noise and single scattering [S3, unofficial].
*   **History:** Developed by Mark Loboda, Ciril Bohak, Matija Marolt, and Ziga Lesar at the University of Ljubljana [S3, unofficial].
*   **Usage:** Implemented in OpenGL [S1, unofficial] and WebGPU [S3, unofficial] for real-time dynamic cloudscapes.

## Sources

[S1] gmanishaa/volumetric-rendering, https://github.com/gmanishaa/volumetric-rendering, fetched 2026-10-26 (unofficial)
[S2] M4trixStrike/WebGL-Volumetric-clouds, https://github.com/M4trixStrike/WebGL-Volumetric-clouds, fetched 2026-10-27 (unofficial)
[S3] PDF Real-time volumetric cloud rendering for games and simulations, https://erk.fe.uni-lj.si/2025/papers/loboda(real_time_volumetric).pdf, fetched 2026-10-29 (unofficial)
