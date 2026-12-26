# Procedural Volumetric Cloud Rendering

Also called: Nubis³, Nubis Cubed, Nubis Evolved

## Overview
Procedural Volumetric Cloud Rendering is a real-time image-order ray casting technique that renders planetary-scale or local cloud layers using tileable 3D procedural noise for density and physically-based atmospheric scattering for lighting [S1, S2, S3, S4, S5, unofficial]. It solves the problem of generating visually realistic, animated cloudscapes with self-shadowing and multiple scattering without relying on pre-baked textures or heavy geometry [S1, S3, unofficial]. It differs from [Mr-Voxel Volume Rendering](3874-mr-voxel-volume-rendering.md) by using continuous procedural noise instead of discrete voxel grids, and from [Ray-marched Volumetric Fog](4248-ray-marched-volumetric-fog.md) by employing complex multi-octave noise shaping and physically-based Mie scattering phase functions rather than simple exponential density falloffs [S1, S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, inverse view-projection matrix, sun direction, sun color, cloud layer bounds (min/max height or spherical radii), noise textures (high-res shape, low-res detail, weather map), solid geometry depth/color buffers, wind offset, frame counter [S3, S4, S5, unofficial].
*   **Outputs:** Radiance (RGB), transmittance (A), and mean depth for compositing [S4, unofficial].

**Data Structures:**
*   **Noise Textures:** `volumeHighRes` (sampler3D, 128³, Perlin-Worley shape noise), `volumeLowRes` (sampler3D, 32³, Worley detail noise), `weatherMap` (sampler2D, 512², coverage and cloud type) [S3, S4, unofficial].
*   **Geometry Buffers:** `solidDepth` (sampler2D, scene depth), `solidColor` (sampler2D, scene color) [S3, unofficial].
*   **State:** `windOffset` (vec2/vec3, accumulated per frame via `windSpeed * deltaTime`), `frame` (uint, for temporal jitter) [S4, S5, unofficial].
*   **Framebuffers:** `cloudFbo_` (GL_RGBA16F for radiance/transmittance, GL_R32F for depth), `resolveFbo_` (GL_RGBA16F for temporal history) [S4, unofficial].

**Step 1: Ray Setup and Intersection**
1.  Compute ray origin $O$ and direction $D$ in world space. For fullscreen quads, $D$ is derived from UV quadrants mapping to frustum corners [S5, unofficial].
2.  Determine intersection with cloud volume bounds [S1, S4, unofficial].
    *   **Spherical Shell (Planetary):** Calculate intersection with outer radius $R_{outer}$ and inner radius $R_{inner}$ [S4, unofficial].
        $$ oc = O - C $$
        $$ r_{cam} = |oc| $$
        $$ b = \text{dot}(oc, D) $$
        $$ c = \text{dot}(oc, oc) $$
        $$ h_{outer} = b^2 - (c - R_{outer}^2) $$
        If $h_{outer} < 0$, no intersection.
        $$ s_{outer} = \sqrt{h_{outer}} $$
        $$ t_{outer\_near} = -b - s_{outer} $$
        $$ t_{outer\_far} = -b + s_{outer} $$
        $$ h_{inner} = b^2 - (c - R_{inner}^2) $$
        If $h_{inner} > 0$, $s_{inner} = \sqrt{h_{inner}}$, else $s_{inner} = 0$ [S4, unofficial].
        Entry $t_{in} = t_{outer\_near}$, Exit $t_{out} = t_{outer\_far}$ [S4, unofficial].
    *   **AABB (Local):** Use slab intersection method [S1, unofficial].
        $$ boxMin = -0.5 \cdot S + T $$
        $$ boxMax = 0.5 \cdot S + T $$
        $$ invDir = 1.0 / D $$
        $$ t_{min\_tmp} = (boxMin - O) \cdot invDir $$
        $$ t_{max\_tmp} = (boxMax - O) \cdot invDir $$
        $$ t_{min} = \min(t_{min\_tmp}, t_{max\_tmp}) $$
        $$ t_{max} = \max(t_{min\_tmp}, t_{max\_tmp}) $$
        $$ t_{entry} = \max(t_{min}.x, t_{min}.y, t_{min}.z) $$
        $$ t_{exit} = \min(t_{max}.x, t_{max}.y, t_{max}.z) $$
        Clamp $t_{entry} = \max(0, t_{entry})$ and $t_{exit} = \min(t_{exit}, t_{solid})$ where $t_{solid}$ is the distance to the nearest solid geometry [S3, unofficial].

**Step 2: Adaptive Step Size Calculation**
1.  Calculate ray span $L = t_{exit} - t_{entry}$ [S4, unofficial].
2.  Determine base step size $\Delta s$ from quality presets (High: 1.0, Medium: 2.0, Low: 3.0) or derive from span: $\Delta s = L / \text{maxSteps}$ [S4, S5, unofficial].
3.  Apply coarse/fine multipliers if used: $\Delta s_{coarse} = \Delta s_{fine} \times 4.0$ [S3, unofficial].
4.  Jitter step position: $s_{jitter} = (\text{Halton}(frame \% 16 + 1, 2) - 0.5) \cdot \Delta s$ [S4, unofficial].

**Step 3: Density Sampling**
1.  Compute world position $P = O + (t_{entry} + i \cdot \Delta s + s_{jitter}) \cdot D$ [S4, unofficial].
2.  Apply wind advection: $P_{wind} = P + windOffset$ [S4, S5, unofficial].
3.  Sample High-Res Shape Noise:
    *   Transform coordinates: $P_{hi} = P_{wind} \cdot S_{hi} + T_{hi}$ [S3, unofficial].
    *   Sample 4-channel texture: $N_{hi} = \text{texture}(volumeHighRes, P_{hi})$ [S3, unofficial].
    *   Compute density: $D_{hi} = \text{dot}(N_{hi}, W_{hi}) / \sum W_{hi}$ [S3, unofficial].
    *   Apply falloff: $F_{y} = \text{YFalloff}(P.y)$, $F_{xz} = \text{XZFalloff}(P.xz)$ [S3, unofficial].
    *   $D_{hi\_final} = D_{hi} \cdot F_{y} \cdot F_{xz} + \text{offset}$ [S3, unofficial].
4.  Sample Low-Res Detail Noise:
    *   Transform coordinates: $P_{lo} = P_{wind} \cdot S_{lo} + T_{lo}$ [S3, unofficial].
    *   Sample: $N_{lo} = \text{texture}(volumeLowRes, P_{lo})$ [S3, unofficial].
    *   Compute density: $D_{lo} = 1.0 - \text{dot}(N_{lo}, W_{lo}) / \sum W_{lo}$ [S3, unofficial].
5.  Combine and Erode:
    *   Erosion Weight: $E = (1.0 - D_{hi\_final})^6$ (Quintic) [S3, unofficial].
    *   Final Density: $D = \max(D_{hi\_final} - E \cdot D_{lo} \cdot \text{erosionScale}, 0.0)$ [S3, unofficial].
    *   Apply cloud type/coverage from Weather Map if used: $D = D \cdot \text{coverage} \cdot \text{profile}(P.y)$ [S4, unofficial].

**Step 4: Lighting and Integration**
1.  **Light Transmittance (Shadowing):**
    *   March $N_{light}$ steps toward the sun direction $L_{dir}$ [S3, unofficial].
    *   Accumulate optical depth: $\tau = \sum D_{light\_sample} \cdot \Delta s_{light}$ [S3, unofficial].
    *   Light Transmittance: $T_{light} = \exp(-\tau \cdot \text{absorptionMult})$ [S3, unofficial].
2.  **Phase Function:**
    *   Compute angle $\theta$ between ray direction $D$ and light direction $L_{dir}$ [S3, unofficial].
    *   Dual-lobe Henyey-Greenstein:
        $$ g_1 \approx 0.75, g_2 \approx -0.2 $$
        $$ HG(g, \cos\theta) = \frac{1-g^2}{4\pi (1+g^2-2g\cos\theta)^{1.5}} $$
        $$ Phase = (1-b) \cdot HG(g_1, \cos\theta) + b \cdot HG(g_2, \cos\theta) $$
        Where $b$ is blend factor [S3, unofficial].
3.  **Multiple Scattering Approximation:**
    *   Evaluate 4-octave approximation of multiple scattering (attenuated extinction, contribution, phase eccentricity) [S4, unofficial].
    *   Apply powder term for back-lit edge darkening [S4, unofficial].
    *   Apply ambient term: $A = \text{lerp}(AmbientTop, AmbientBottom, \text{height\_factor})$ [S4, unofficial].
4.  **Accumulation:**
    *   For each step $i$:
        $$ \alpha = 1.0 - \exp(-D_i \cdot \Delta s \cdot \sigma_t) $$
        $$ L_{step} = \alpha \cdot (T_{light} \cdot Phase \cdot SunColor + MultiScatter + Ambient) $$
        $$ T_{accum} = T_{accum} \cdot (1.0 - \alpha) $$
        $$ L_{total} += T_{accum} \cdot L_{step} $$
    *   Early out if $T_{accum} < \text{threshold}$ (e.g., 0.01) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def halton(index, base):
    result = 0.0
    f = 1.0
    i = index
    while i > 0:
        f /= base
        result += f * (i % base)
        i //= base
    return result

def normalize_l1(v):
    return [x / sum(v) for x in v]

def sample_density(pos, noise_hi, noise_lo, weather_map, hiResS, hiResT, loResS, loResT, erosionScale):
    hiResPos = [pos[j] * hiResS[j] + hiResT[j] for j in range(3)]
    hiResNoise = texture(noise_hi, hiResPos)
    hiResDensity = sum([h * w for h, w in zip(hiResNoise, [1.0]*4)]) / 4.0
    
    ymin, ymax = -0.5 + hiResT[1], 0.5 + hiResT[1]
    distY = min(1.0, min(pos[1] - ymin, ymax - pos[1]))
    yFalloff = distY / 1.0
    
    xmin, xmax = -0.5 + hiResT[0], 0.5 + hiResT[0]
    zmin, zmax = -0.5 + hiResT[2], 0.5 + hiResT[2]
    distX = min(1.0, min(pos[0] - xmin, xmax - pos[0]))
    distZ = min(1.0, min(pos[2] - zmin, zmax - pos[2]))
    xzFalloff = min(distX, distZ) / 1.0
    
    hiResDensity *= yFalloff * xzFalloff
    hiResDensityWithOffset = hiResDensity + 0.0
    if hiResDensityWithOffset <= 0.0:
        return 0.0
        
    loResPos = [pos[j] * loResS[j] * 0.1 + loResT[j] for j in range(3)]
    loResNoise = texture(noise_lo, loResPos)
    loResDensity = 1.0 - sum([l * w for l, w in zip(loResNoise, [1.0]*4)]) / 4.0
    
    erosionWeight = (1.0 - hiResDensityWithOffset) ** 6
    density = max((hiResDensityWithOffset - erosionWeight * loResDensity * erosionScale) * 5.0, 0.0)
    return density

def render_clouds(ray_origin, ray_dir, sun_dir, sun_color, cloud_bounds, noise_hi, noise_lo, weather_map, wind_offset, frame):
    t_entry, t_exit = intersect_volume(ray_origin, ray_dir, cloud_bounds)
    if t_exit <= t_entry:
        return [0.0, 0.0, 0.0, 1.0]

    total_transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    ray_span = t_exit - t_entry
    max_steps = 128
    step_size = ray_span / max_steps
    jitter = (halton(frame % 16 + 1, 2) - 0.5) * step_size

    hiResS = [0.1, 0.1, 0.1]
    hiResT = [0.01, 0.01, 0.01]
    loResS = [0.1, 0.1, 0.1]
    loResT = [0.0, 0.0, 0.0]
    erosionScale = 1.0
    cloudLightAbsorptionMult = 1.0
    minLightTransmittance = 0.0
    EARLY_STOP_THRESHOLD = 0.01

    for i in range(max_steps):
        t = t_entry + i * step_size + jitter
        if t >= t_exit:
            break

        pos = [ray_origin[j] + t * ray_dir[j] for j in range(3)]
        pos_wind = [pos[j] + wind_offset[j] for j in range(3)]

        density = sample_density(pos_wind, noise_hi, noise_lo, weather_map, hiResS, hiResT, loResS, loResT, erosionScale)
        if density < 0.005:
            continue

        numStepsRecursive = max_steps // 8
        dt = ray_span / numStepsRecursive
        ds = [ray_dir[j] * dt for j in range(3)]
        tau = 0.0
        lightPoint = [ray_origin[j] + t_entry * ray_dir[j] for j in range(3)]
        
        for _ in range(numStepsRecursive):
            lightDensity = sample_density(lightPoint, noise_hi, noise_lo, weather_map, hiResS, hiResT, loResS, loResT, erosionScale)
            tau -= lightDensity * dt
            lightPoint = [lightPoint[j] + ds[j] for j in range(3)]
            
        tau *= (cloudLightAbsorptionMult * dt)
        lightTransmittance = math.exp(tau)
        lightTransmittance = minLightTransmittance + lightTransmittance * (1.0 - minLightTransmittance)

        cosTheta = sum([ray_dir[j] * sun_dir[j] for j in range(3)]) / (math.sqrt(sum([d*d for d in ray_dir])) * math.sqrt(sum([d*d for d in sun_dir])))
        g = 0.75
        hg = (1.0 - g*g) / (4.0 * math.pi * (1.0 + g*g - 2.0 * g * cosTheta)**1.5)
        phase = hg

        alpha = 1.0 - math.exp(-density * step_size)
        color_step = [lightTransmittance * phase * sun_color[j] for j in range(3)]
        accumulated_color = [accumulated_color[j] + total_transmittance * alpha * color_step[j] for j in range(3)]
        total_transmittance *= (1.0 - alpha)

        if total_transmittance < EARLY_STOP_THRESHOLD:
            break

    return accumulated_color + [total_transmittance]
```

## Subtopics

### [Volumetric Clouds from Base Shape (Nubis/Frostbite Hybrid)](9609-volumetric-clouds-from-base-shape-nubis-frostbite-hybrid.md)
Renders clouds as a planetary spherical shell using 3D noise, combining Nubis density with Frostbite light transport. Chosen for planetary-scale scenes.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is the number of pixels and $M$ is the number of ray steps. $M$ scales with cloud thickness and density [S4, unofficial].
*   **Memory Complexity:** $O(T)$ for texture storage, where $T$ is the size of noise textures (e.g., $128^3 \times 4$ bytes) and history buffers for temporal reprojection [S4, unofficial].
*   **Performance:** On Mesa llvmpipe at 640×360, full-res 128 steps takes 927 ms; half-res with temporal reprojection takes 266 ms (29% of full-res) [S4, unofficial]. In Bevy, adding raymarch costs +4..19% for deeper layers [S2, unofficial].
*   **Strengths:** High visual fidelity, physically plausible lighting, infinite resolution (procedural), supports complex shapes and animations [S1, S4, unofficial].
*   **Limitations:** High computational cost for thick clouds, requires careful tuning of noise parameters, temporal reprojection can ghost on fast-moving clouds or disocclusions [S4, unofficial].
*   **When to use:** Real-time games requiring realistic skies, planetary simulators [S4, unofficial].
*   **When not to use:** Mobile devices with low GPU power, scenes with extremely fast camera movement causing reprojection artifacts, or when static cloud layers suffice [S4, unofficial].

## Background
Originating from Andrew Schneider's work on *Horizon: Zero Dawn* (SIGGRAPH 2015) and later *Nubis Evolved* (SIGGRAPH 2022) and *Nubis³* (2023), this method combines procedural noise shaping with physically-based atmospheric scattering models from Frostbite (Hillaire 2016) and Unreal Engine 5 [S2, S3, unofficial]. It has been implemented in various open-source projects like *open-rtx*, *Bevy* atmosphere plugin, and standalone OpenGL renderers [S1, S2, S3, S5, unofficial].

## Sources
[S1] feat: Implement physically-inspired volumetric clouds with raymarching, https://github.com/jasonjgardner/open-rtx/pull/5, fetched 2026-10-26 (unofficial)
[S2] WIP: Nubis-based volumetric clouds, https://github.com/mate-h/bevy/pull/26, fetched 2026-10-27 (unofficial)
[S3] Depersonalizc/volumetric-clouds, https://github.com/Depersonalizc/volumetric-clouds, fetched 2026-10-27 (unofficial)
[S4] harkawataryan/Volumetric-Cloud-Renderer, https://github.com/harkawataryan/Volumetric-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S5] ldarnbr/volumetric-cloud-renderer, https://github.com/ldarnbr/volumetric-cloud-renderer, fetched 2026-10-27 (unofficial)
