# Volumetric Cloud Raymarching

Also called: Cloud Raymarching, Real-Time Volumetric Clouds, Sky Cloud Raymarching, Volumetric Cloud Rendering, VolumetricCloudPass, VolumometricCloudProgram

## Overview
Volumetric Cloud Raymarching renders realistic, dynamic cloud layers by tracing rays through a 3D density field and integrating light attenuation and scattering using Beer's Law and phase functions [S1, S2, S3, S4, unofficial]. It solves the problem of replacing static skyboxes or low-fidelity billboards with physically plausible participating media that interact with sunlight via self-shadowing and silver linings [S6, S10, unofficial]. Unlike [Procedural Volume Cloud Modeling](2256-procedural-volume-cloud-modeling.md), which may use explicit geometry or level sets, this method relies on continuous noise-based density fields sampled along view rays [S2, S9, unofficial]. It differs from [Fixed-Step Raymarching with Beer's Law](2452-fixed-step-raymarching-with-beer-s-law.md) by employing specific cloud-shaping noise combinations (Perlin/Worley) and jittered sampling for shadows rather than generic scalar thresholds [S1, S9, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position ($\mathbf{r}_o$), view direction ($\mathbf{r}_d$), cloud layer bounds (bottom/top altitudes or bounding box), noise textures (shape, detail), sun direction ($\mathbf{s}$), sun color, ambient color, and configuration parameters (step count, extinction, phase function $g$) [S2, S4, S9, unofficial].
*   **Outputs:** Final pixel color ($\mathbf{C}_{out}$) and alpha ($\alpha_{out}$) [S4, S8, unofficial].

**Data Structures:**
*   **Noise Textures:** 3D textures for shape and detail noise. Typical resolutions: $64^3$ to $128^3$ for shape, $32^3$ for detail [S5, S6, S9, unofficial]. Formats: `RGBA8` for shape/detail/weather textures [S5, unofficial], `ARGBFloat` for noise volumes [S10, unofficial].
*   **Uniforms/Constants:**
    *   `cloudBottom`, `cloudTop`: Altitudes in meters (e.g., 1500.0, 4000.0) [S4, unofficial].
    *   `maxSteps`: Primary raymarch steps (e.g., 64–128) [S4, S10, unofficial].
    *   `lightSteps`: Secondary shadow march steps (e.g., 6) [S4, S10, unofficial].
    *   `stepSize`: Base step length (e.g., 45.0 m) [S4, unofficial].
    *   `extinctionCoefficient` ($\sigma_t$): Absorption rate (e.g., 0.035) [S4, unofficial].
    *   `phaseForwardG`, `phaseBackwardG`: Henyey-Greenstein asymmetry parameters (e.g., 0.82, -0.22) [S4, unofficial].
    *   `coverage`: Threshold for cloud generation (e.g., 0.5) [S4, unofficial].
    *   `densityMultiplier`: Scalar for final density [S4, S9, unofficial].

**Numbered Steps:**

1.  **Ray Initialization:**
    *   Compute ray origin $\mathbf{r}_o$ from camera position and direction $\mathbf{r}_d$ from screen coordinates (NDC) using inverse view-projection matrices [S5, S11, unofficial].
    *   If rendering a sky dome, intersect with a spherical shell defined by inner radius $r_{in}$ (cloud base) and outer radius $r_{out}$ (cloud top) [S5, S13, unofficial].
    *   If rendering a slab, calculate entry $t_{near}$ and exit $t_{far}$ distances:
        $$ t_{near} = \max(0.0, \frac{h_{bottom} - r_{o,y}}{r_{d,y}}) $$
        $$ t_{far} = \frac{h_{top} - r_{o,y}}{r_{d,y}} $$
    *   If $r_{d,y} \le 0.001$ (ray points below horizon) or $t_{far} \le t_{near}$, return sky color/transparent [S4, S13, unofficial].

2.  **Step Size Calculation:**
    *   Calculate step size $\Delta t$:
        $$ \Delta t = \min(\text{configured\_step}, \frac{t_{far} - t_{near}}{\text{maxSteps}}) $$
    *   Apply jitter or random offset to $\Delta t$ for anti-aliasing [S3, S5, unofficial].

3.  **Primary Ray Marching Loop:**
    *   Initialize `transmittance` $T = 1.0$, `accumulated_color` $\mathbf{C}_{acc} = \mathbf{0}$ [S8, S11, unofficial].
    *   Loop $i$ from 0 to `maxSteps`:
        *   If $T < 0.01$ or current distance $> t_{far}$, break [S4, S11, unofficial].
        *   Compute sample position $\mathbf{p} = \mathbf{r}_o + \mathbf{r}_d \cdot (t_{near} + i \cdot \Delta t)$ [S2, S8, unofficial].
        *   **Density Sampling:**
            *   Compute UVW coordinates based on position and wind offset [S9, unofficial].
            *   Sample base shape noise $N_{shape}$ and detail noise $N_{detail}$ [S9, unofficial].
            *   Calculate density $d$:
                $$ d = \max(0.0, (N_{shape} - \text{threshold}) \cdot \text{multiplier} - \text{erosion}) $$
                *Note: Specific erosion formulas vary, e.g., $d = N_{shape} - (1 - N_{detail})^3 \cdot \text{weight}$ [S9, unofficial].*
        *   **Lighting (Self-Shadowing):**
            *   If $d > 0.001$:
                *   Initialize `lightOpticalDepth` $\tau_{sun} = 0.0$ [S4, unofficial].
                *   Loop $l$ from 1 to `lightSteps`:
                    *   $\mathbf{p}_l = \mathbf{p} + l \cdot \text{lightStep} \cdot \mathbf{s}$ [S4, unofficial].
                    *   $\tau_{sun} += \text{SampleDensity}(\mathbf{p}_l) \cdot \text{lightStep}$ [S4, unofficial].
                *   Calculate light transmittance:
                    $$ T_{light} = \exp(-\tau_{sun} \cdot 0.035) $$
                    *Some implementations use a "powder" effect:* $T_{light} = \exp(-\tau_{sun} \cdot 0.04) \cdot (1.0 - \exp(-\tau_{sun} \cdot 0.08))$ [S4, unofficial].
            *   Else, $T_{light} = 1.0$.
        *   **Phase Function:**
            *   Calculate scattering angle cosine $\cos\theta = \mathbf{r}_d \cdot \mathbf{s}$ [S4, unofficial].
            *   Evaluate Dual-Lobe Henyey-Greenstein phase function $p(\theta)$:
                $$ p(\theta) = w \cdot p_{HG}(\theta, g_{fwd}) + (1-w) \cdot p_{HG}(\theta, g_{bwd}) $$
                $$ p_{HG}(\theta, g) = \frac{1}{4\pi} \frac{1 - g^2}{(1 + g^2 - 2g\cos\theta)^{1.5}} $$
                *Typical values:* $g_{fwd}=0.82, g_{bwd}=-0.22, w=0.75$ [S4, unofficial].
        *   **Accumulation:**
            *   Calculate step optical depth: $\tau_{step} = d \cdot \Delta t \cdot \sigma_t$ [S4, unofficial].
            *   Calculate step transmittance: $T_{step} = \exp(-\tau_{step})$ [S4, unofficial].
            *   Calculate scattered light contribution:
                $$ \mathbf{C}_{scatter} = \mathbf{C}_{sun} \cdot T_{light} \cdot p(\theta) + \mathbf{C}_{ambient} \cdot \text{ambientFactor} $$
                *Ambient factor often depends on height within the cloud layer* [S4, unofficial].
            *   Update accumulated color:
                $$ \mathbf{C}_{acc} += T \cdot \mathbf{C}_{scatter} \cdot (1 - T_{step}) $$
                *Simplified:* $\mathbf{C}_{acc} += T \cdot \mathbf{C}_{scatter} \cdot d \cdot \Delta t$ [S10, unofficial].
            *   Update transmittance: $T = T \cdot T_{step}$ [S8, unofficial].

4.  **Final Compositing:**
    *   Composites the accumulated scatter with the sky background modulated by transmittance: $\mathbf{C}_{out} = \mathbf{C}_{acc} + \mathbf{C}_{sky} \cdot T$ [S8, S11, unofficial].
    *   $\alpha_{out} = 1.0 - T$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raymarch_clouds(ray_origin, ray_dir, config, time, sky_color):
    # 1. Intersection with cloud slab
    if abs(ray_dir.y) < 1e-6:
        return sky_color, 1.0, 0

    t_near = max(0.0, (config.cloud_bottom - ray_origin.y) / ray_dir.y)
    t_far = (config.cloud_top - ray_origin.y) / ray_dir.y
    
    # Handle rays pointing downwards or missing the slab
    if t_far < t_near:
        return sky_color, 1.0, 0
        
    # 2. Step Size
    step_size = min(config.base_step_size, (t_far - t_near) / config.max_steps)
    current_t = t_near
    transmittance = 1.0
    accumulated_color = vec3(0.0)
    steps_taken = 0

    # 3. Marching
    for i in range(config.max_steps):
        if transmittance < 0.01 or current_t > t_far:
            break

        pos = ray_origin + ray_dir * current_t
        # Animate noise
        pos.x += time * config.wind_x
        pos.z += time * config.wind_z

        density = sample_cloud_density(pos, config)

        if density > 0.001:
            # Light Marching (Self-Shadowing)
            light_optical_depth = 0.0
            for l in range(1, config.light_steps + 1):
                light_pos = pos + config.sun_dir * (l * config.light_step_dist)
                light_optical_depth += sample_cloud_density(light_pos, config) * config.light_step_dist
            
            light_trans = exp(-light_optical_depth * 0.035)
            
            # Phase Function
            cos_theta = dot(normalize(ray_dir), normalize(config.sun_dir))
            phase = dual_lobe_henyey_greenstein(cos_theta, config.g_fwd, config.g_bwd, config.phase_blend)
            
            # Accumulation
            step_optical_depth = density * step_size * config.extinction_coeff
            step_trans = exp(-step_optical_depth)
            
            # Ambient factor based on height
            height_ratio = (pos.y - config.cloud_bottom) / (config.cloud_top - config.cloud_bottom)
            ambient_factor = 0.6 + 0.4 * max(0.0, min(1.0, height_ratio))
            
            sun_contrib = config.sun_color * light_trans * phase
            ambient_contrib = config.ambient_color * ambient_factor
            
            scatter = sun_contrib + ambient_contrib
            accumulated_color += transmittance * scatter * (1.0 - step_trans)
            
            transmittance *= step_trans

        current_t += step_size
        steps_taken += 1

    final_color = accumulated_color + sky_color * transmittance
    alpha = 1.0 - transmittance
    return final_color, alpha, steps_taken

def sample_cloud_density(pos, config):
    uvw = pos * config.noise_scale
    shape = sample_3d_texture(config.shape_noise, uvw).r
    detail = sample_3d_texture(config.detail_noise, uvw * 4.0).r
    # Erosion logic
    density = shape - (1.0 - detail) ** 3 * config.erosion_weight
    return max(0.0, (density - config.coverage_threshold) * config.density_multiplier)

def sample_3d_texture(texture, uvw):
    # Standard 3D texture sampling with linear filtering and wrapping
    return texture.sample(uvw)

def dual_lobe_henyey_greenstein(cos_theta, g_fwd, g_bwd, blend):
    p_fwd = (1.0 - g_fwd**2) / (4.0 * 3.14159 * pow(1.0 + g_fwd**2 - 2.0 * g_fwd * cos_theta, 1.5))
    p_bwd = (1.0 - g_bwd**2) / (4.0 * 3.14159 * pow(1.0 + g_bwd**2 - 2.0 * g_bwd * cos_theta, 1.5))
    return blend * p_fwd + (1.0 - blend) * p_bwd
```

## Subtopics

### [Fixed-Step Raymarching with Beer's Law](2452-fixed-step-raymarching-with-beer-s-law.md)
A real-time technique that decouples density sampling from radiative transfer, using a fixed step size for deterministic traversal. It differs from the parent by not using adaptive stepping or complex phase functions in its basic form, relying instead on Beer's Law for transmittance and simple density thresholds. Choose this for simpler, faster cloud approximations where self-shadowing is less critical or precomputed.

### Volumetric Ray Marching with Noise
Uses normalized noise vectors to modulate density and light accumulation directly, rather than scalar thresholds [S1, unofficial]. It differs from the parent by integrating noise properties (like gradients) into the scattering calculation, allowing for more organic light interaction [S1, unofficial]. Choose this when high-fidelity noise-driven lighting is required [S1, unofficial].

### Cloud Layer Geometry Definition
Models the cloud boundary as a spherical shell between inner (base) and outer (top) radii around the planet center [S13, unofficial]. It differs by handling global curvature and horizon culling explicitly via sphere intersection [S13, unofficial]. Choose this for open-world games with large planetary scales [S13, unofficial].

### Secondary Light-Cone Self-Shadowing
Integrates optical shadow depth by marching secondary rays along the sun vector at every primary step [S4, unofficial]. It differs by adding expensive but visually critical self-shadowing (god rays, dark bases) [S4, unofficial]. Choose this for photorealistic requirements where sun position varies [S4, unofficial].

### Smoke Rendering
Borrows cloud volumetric techniques but multiplies the result by a smoke color and uses different phase parameters (e.g., $g=0.2$) [S14, unofficial]. It differs by targeting non-cloud participating media with different scattering properties [S14, unofficial]. Choose this for fire/smoke effects that need to blend with atmospheric clouds [S14, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of pixels and $M$ is the number of raymarch steps (primary + light) [S4, S10, unofficial].
*   **Memory Complexity:** $O(R^3)$ for 3D noise textures, where $R$ is the resolution (e.g., $64^3$ to $128^3$) [S5, S6, S10, unofficial].
*   **Performance:** Typically renders at quarter resolution with TAA upscaling in AAA games [S10, unofficial]. Requires GPU compute or fragment shaders [S9, S11, unofficial].
*   **Strengths:** Physically plausible lighting, dynamic shadows, infinite detail via noise [S10, S11, unofficial].
*   **Limitations:** High computational cost for high step counts; noise artifacts if resolution is too low; horizon artifacts if not handled [S4, S5, S11, unofficial].
*   **When to Use:** Real-time rendering of skies, open-world games, VR [S4, S10, unofficial].
*   **When Not to Use:** Mobile devices with low GPU power, static skyboxes, or when performance is critical over realism [S10, unofficial].

## Background
Originating from production techniques for games like *Horizon Zero Dawn* (Schneider & Vos, SIGGRAPH 2015), this method models clouds as continuous participating media [S4, unofficial]. It evolved from sprite-based clouds to ray-marched volumes to achieve realistic silver linings and self-shadowing [S6, S10, unofficial]. It is widely used in modern game engines and WebGPU demos [S4, S11, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] Delyc/rayMarched-volumetric-rendering, https://github.com/Delyc/rayMarched-volumetric-rendering, fetched 2026-10-26 (unofficial)
[S3] OskarSchramm/Volumetric-Clouds, https://github.com/OskarSchramm/Volumetric-Clouds, fetched 2026-10-26 (unofficial)
[S4] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S5] harkawataryan/Volumetric-Cloud-Renderer, https://github.com/harkawataryan/Volumetric-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S6] Realistic volumetric clouds, https://github.com/jpcpais01/city-views/pull/112, fetched 2026-10-28 (unofficial)
[S7] [volumetric-clouds-v2][RenderEngine] 1:1 复刻 NadirRoGue/RenderEngine 体积云, https://github.com/ruochenhua/AetherEngine/issues/139, fetched 2026-10-28 (unofficial)
[S8] Procedural Volumetric Clouds · Jan Wedekind, https://www.wedesoft.de/software/2023/05/03/volumetric-clouds/, fetched 2026-10-28 (unofficial)
[S9] Volumetric Clouds - GitHub Pages, https://mextrin.github.io/Clouds.html, fetched 2026-10-29 (unofficial)
[S10] Real‐Time Volumetric Cloud Rendering in Unity Using Raymarching, http://unityqueen.com/2026/08/29/real-time-volumetric-cloud-rendering-in-unity-using-raymarching/, fetched 2026-10-29 (unofficial)
[S11] Real Time Volumetric Clouds, GLSL and Three - The Front Dev, https://www.thefrontdev.co.uk/real-time-volumetric-clouds-glsl-and-three/, fetched 2026-10-29 (unofficial)
[S12] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S13] Volumetric Clouds with 3D Perlin-Worley Noise in OpenGL, https://salivity.github.io/opengl/article/volumetric-clouds-with-3-d-perlin-worley-noise-in-open-gl, fetched 2026-10-29 (unofficial)
[S14] Fire Simulation and Rendering - GitHub Pages, https://cs184-firesim.github.io/final-report/, fetched 2026-10-27 (unofficial)
