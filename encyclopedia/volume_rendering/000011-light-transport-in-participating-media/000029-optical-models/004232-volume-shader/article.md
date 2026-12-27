# Volume Shader

Also called: Redshift Volume Shader, Redshift Volume, Redshift Standard Volume shader, Volume Material, Standard Volume Shader, Standard Volume Material, Participating Media Material

## Overview
A Volume Shader is a material definition for participating media that specifies how light interacts with the medium at every point inside a volume, combining scattering, absorption, and emission [S1][S2, unofficial][S3][S4, unofficial]. It solves the problem of rendering space-filling effects like smoke, fire, clouds, and fog, which cannot be represented by surface geometry alone [S2, unofficial][S3]. It differs from its siblings by combining scattering, absorption, and emission into a single material structure driven by simulation data [S2, unofficial][S3]. It builds on [Optical models](33-optical-models.md) by implementing the three core ingredients—Scattering, Absorption, and Emission—into a single material structure [S2, unofficial][S3].

## How it works
**Inputs and Outputs**
*   **Inputs:** VDB grid channels (sparse voxel grids containing density, temperature, velocity, or color data) [S2, S4, unofficial]; Material parameters (Scatter Color, Absorption/Transmittance Color, Emission settings, Anisotropy) [S2, S4, unofficial].
*   **Outputs:** Radiance contribution to the pixel, accumulated via ray marching through the volume [S2, S4, unofficial].

**Data Structures**
*   **VDB Grid:** A sparse voxel grid stored in GPU memory [S2, unofficial]. It contains named channels (e.g., "density", "temperature", "velocity") [S2, S4, unofficial].
    *   *Density:* Scalar value representing particle concentration per unit volume [S1][S4, unofficial].
    *   *Temperature:* Scalar value used for blackbody emission [S2, unofficial].
    *   *Velocity:* Vector field used for motion blur in VDB sequences [S2, unofficial].
*   **Channel Mapping:** The shader maps specific VDB channel names to its internal inputs [S2, S4, unofficial]. Channel names are case-sensitive [S2, S4, unofficial].

**Numbered Steps**
1.  **Initialize:** Set accumulated transmittance $T = 1.0$ and accumulated radiance $L_{accum} = \mathbf{0}$ [G]. Define ray origin $\mathbf{o}$ and direction $\boldsymbol{\omega}$ [G].
2.  **March Loop:** For each step $i$ from $0$ to $N_{steps}$ [G]:
    a.  **Sample Position:** Calculate current position $\mathbf{p}_i = \mathbf{o} + t_i \boldsymbol{\omega}$ [G].
    b.  **Query Grid:** Retrieve density $\sigma_d$ from the VDB density channel at $\mathbf{p}_i$. If the queried density is zero or the channel is missing, the step contributes no radiance and transmittance remains unchanged [S2, unofficial].
    c.  **Compute Extinction:** Calculate extinction coefficient $\sigma_t = \sigma_d \times \text{DensityMultiplier}$ [S2, unofficial].
    d.  **Compute Transmittance:** Calculate step transmittance $T_{step} = e^{-\sigma_t \Delta t}$, where $\Delta t$ is the step size [S3][S4, unofficial].
    e.  **Accumulate Transmittance:** $T_{current} = T_{current} \times T_{step}$ [G].
    f.  **Compute Emission:** Retrieve temperature $Temp$ from the VDB temperature channel at $\mathbf{p}_i$ [S2, unofficial]. If *Blackbody Mode* is active, compute the emissive color and intensity from $Temp$ on the Kelvin scale, yielding deep red around 3,000 K to white/blue-white beyond 9,000 K [S2, unofficial]. If *Color Mode* is active, compute the emissive color using the art-directed gradient based on $Temp$ [S2, unofficial]. Add emission contribution: $L_{accum} += L_e \times T_{current} \times (1 - T_{step})$ [G].
    g.  **Compute Scattering (In-scattering):** Calculate scattering coefficient $\sigma_s = \text{ScatterScale} \times \text{ScatterColor}$ [S2, unofficial]. Evaluate phase function $p(\boldsymbol{\omega}_i, \boldsymbol{\omega})$ based on *Anisotropy Mode* (Henyey-Greenstein or Jendersie-d’Eon) [S2, S4, unofficial]. Add scattering contribution: $L_{accum} += \sigma_s \times L_i \times p(\boldsymbol{\omega}_i, \boldsymbol{\omega}) \times T_{current} \times \Delta t$ [G].
    h.  **Compute Absorption (Out-scattering/Extinction):** The loss of radiance is handled by the transmittance term $T_{current}$ [S2, S4, unofficial]. The "Transmittance Color" and "Depth" parameters modify the effective extinction for specific wavelengths to simulate color bleeding (e.g., deep water appearing blue) [S4, unofficial]. This is implemented by scaling the extinction coefficient per channel based on the depth [S2, S4, unofficial].
3.  **Finalize:** The final radiance for the ray is $L_{accum}$ [G].

**Formulas**
*   Extinction: $\sigma_t = \sigma_d \times \text{DensityMultiplier}$ [S2, unofficial]
*   Step Transmittance: $T_{step} = e^{-\sigma_t \Delta t}$ [S3][S4, unofficial]
*   Accumulated Transmittance: $T_{current} = T_{current} \times T_{step}$ [G]
*   Emission Contribution: $L_{accum} += L_e \times T_{current} \times (1 - T_{step})$ [G]
*   Scattering Coefficient: $\sigma_s = \text{ScatterScale} \times \text{ScatterColor}$ [S2, unofficial]
*   Scattering Contribution: $L_{accum} += \sigma_s \times L_i \times p(\boldsymbol{\omega}_i, \boldsymbol{\omega}) \times T_{current} \times \Delta t$ [G]

**Parameters**
*   **Density:** Multiplier for the density grid value. Sets the overall thickness [S2, unofficial].
*   **Scatter Color:** Albedo of floating particles; determines the color of scattered light (e.g., white for clouds, grey for smoke) [S2, S4, unofficial].
*   **Scatter Scale:** Intensity of the scattered light [S2, unofficial].
*   **Anisotropy Mode:** Selects the phase function [S2, S4, unofficial].
    *   *Henyey-Greenstein:* Slider range -1 to +1 [S2, unofficial]. Default for isotropic smoke [S2, S4, unofficial].
    *   *Jendersie-d’Eon:* Specialized for clouds/water droplets [S2, S4, unofficial].
*   **Transmittance Color (Through Color):** Represents the Mean Free Path for each wavelength (R, G, B) [S4, unofficial]. Defines the average distance light travels before being extinguished [S4, unofficial].
*   **Transparency Depth:** Converts the 0-1 Transmittance Color value to actual distance in centimeters [S2, S4, unofficial]. Must be set relative to the real-world size of the volume [S2, unofficial].
*   **Emission Channel:** Points to the temperature grid [S2, unofficial].
*   **Blackbody Mode:** Converts temperature (Kelvin) to physically correct color/intensity [S2, unofficial]. Deep red ~3,000 K to white/blue-white >9,000 K [S2, unofficial].
*   **Color Mode:** Uses a classic black-to-red-to-yellow gradient for art-directed fire, ignoring physics [S2, unofficial].
*   **Velocity Field:** Input for motion blur [S2, unofficial]. Values >1,000 are normal [S2, unofficial].

**Edge Cases and Pitfalls**
*   Channel names are case-sensitive; incorrect casing causes the volume to render black or invisible [S2, S4, unofficial].
*   Volumes render black/invisible if the grid name is misspelled, has wrong case, or if no light has volume contribution above zero [S2, unofficial].
*   Volumes look noisy if light samples are insufficient; scattering-heavy media need more samples than absorption-heavy ones [S2, unofficial].
*   Volumes look blocky if simulation resolution is too low; higher resolution cache is required to fix it [S2, unofficial].
*   Renders abort with out-of-VRAM errors if VDBs do not fit in GPU memory; volumes are excluded from out-of-core systems [S2, unofficial].
*   Clouds look flat/grey if Volume Trace Depth is too low; fix by raising depth with Brute Force GI, keeping Extinction Falloff at 0.2, and lowering Shadow Density Scale [S2, unofficial].
*   Fog washes out the frame if Environment Scattering is too high; reduce drastically [S2, unofficial].
*   Do not confuse the volume shader material with "Volume Shader BM", which is a GPU stress test benchmark, not a material [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s): return self.__mul__(s)
    def __repr__(self): return f"({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"

def render_volume_shader(ray_origin, ray_direction, vdb_grid, params, step_size=0.5, num_steps=100):
    """
    Renders a volume using the Standard Volume Shader logic.
    vdb_grid: Object with methods get_density(pos), get_temperature(pos)
    params: Dictionary containing scatter_color, scatter_scale, transmittance_color, 
            transparency_depth, emission_mode, anisotropy_mode, anisotropy
    """
    accumulated_radiance = Vec3(0.0, 0.0, 0.0)
    current_transmittance = Vec3(1.0, 1.0, 1.0)
    epsilon = 1e-4

    density_multiplier = params['density']
    scatter_color = params['scatter_color']
    scatter_scale = params['scatter_scale']
    transmittance_color = params['transmittance_color']
    transparency_depth_cm = params['transparency_depth']
    emission_mode = params['emission_mode']
    anisotropy_mode = params['anisotropy_mode']
    anisotropy_g = params.get('anisotropy', 0.0)

    light_dir = Vec3(0.0, 1.0, 0.0)
    light_intensity = Vec3(1.0, 1.0, 1.0)

    for i in range(num_steps):
        if current_transmittance.x < epsilon and current_transmittance.y < epsilon and current_transmittance.z < epsilon:
            break

        t = i * step_size
        pos = Vec3(ray_origin.x + ray_direction.x * t,
                   ray_origin.y + ray_direction.y * t,
                   ray_origin.z + ray_direction.z * t)

        density_val = vdb_grid.get_density(pos)
        if density_val <= 0.0:
            continue

        sigma_t = density_val * density_multiplier

        # Per-channel extinction scaling based on transmittance color and depth
        depth_factor = t / transparency_depth_cm if transparency_depth_cm > 0 else 0.0
        channel_extinction = Vec3(
            sigma_t * transmittance_color.x * depth_factor,
            sigma_t * transmittance_color.y * depth_factor,
            sigma_t * transmittance_color.z * depth_factor
        )

        step_transmittance = Vec3(
            math.exp(-channel_extinction.x * step_size),
            math.exp(-channel_extinction.y * step_size),
            math.exp(-channel_extinction.z * step_size)
        )

        # Accumulate radiance using transmittance *before* this step
        emission_radiance = Vec3(0.0, 0.0, 0.0)
        if emission_mode == 'blackbody':
            temp = vdb_grid.get_temperature(pos)
            emission_radiance = blackbody_color(temp)
        elif emission_mode == 'color':
            temp = vdb_grid.get_temperature(pos)
            emission_radiance = flame_gradient(temp)

        accumulated_radiance = accumulated_radiance + emission_radiance * current_transmittance * (1.0 - step_transmittance)

        # Scattering
        sigma_s = scatter_scale * scatter_color
        cos_theta = ray_direction.x * light_dir.x + ray_direction.y * light_dir.y + ray_direction.z * light_dir.z
        phase = evaluate_phase_function(cos_theta, anisotropy_mode, anisotropy_g)
        L_i = light_intensity

        scattering_contribution = L_i * sigma_s * phase * current_transmittance * step_size
        accumulated_radiance = accumulated_radiance + scattering_contribution

        # Update transmittance after accumulation
        current_transmittance = current_transmittance * step_transmittance

    return accumulated_radiance

def blackbody_color(temp_k):
    if temp_k < 3000: return Vec3(0.8, 0.2, 0.0)
    elif temp_k < 6000: return Vec3(1.0, 0.8, 0.4)
    else: return Vec3(0.9, 0.9, 1.0)

def flame_gradient(temp_k):
    if temp_k < 4000: return Vec3(0.1, 0.0, 0.0)
    elif temp_k < 8000: return Vec3(0.8, 0.2, 0.0)
    else: return Vec3(1.0, 0.8, 0.0)

def evaluate_phase_function(cos_theta, mode, g=0.0):
    if mode == 'henyey_greenstein':
        denom = 4.0 * math.pi * pow(1.0 + g*g - 2*g*cos_theta, 1.5)
        return (1.0 - g*g) / denom if denom != 0 else 1.0 / (4.0 * math.pi)
    else:
        return 1.0 / (4.0 * math.pi)
```

## Subtopics

### [Standard Volume Shader Implementation](10712-standard-volume-shader-implementation.md)
The Standard Volume Shader Implementation is a technique for rendering non-homogeneous participating media, such as smoke and fire, using voxel grids (typically OpenVDB) stored entirely in GPU memory. It differs from subsurface scattering by applying a random-walk light transport model to a heterogeneous medium where density varies at every voxel, rather than a uniform finite surface. It is built upon three shading components: Scatter (diffuse reflection), Absorption (transparency/extinction), and Emission (incandescence).

### [Volumetric Scattering Model](11410-volumetric-scattering-model.md)
Volumetric scattering models light interaction with participating media—substances like fog, smoke, clouds, and translucent solids where space participates in lighting. Unlike surface rendering where radiance is constant between surfaces, participating media modify radiance through emission, absorption, out-scattering, and in-scattering. This method distinguishes itself by explicitly modeling light transport through volume using the radiative transfer equation, decomposed into extinction and in-scattering terms, rather than approximating volume effects via surface shaders. It builds on [Volume Shader](10695-volume-shader.md) and differs from the [Standard Volume Shader Implementation](10712-standard-volume-shader-implementation.md) by exposing the underlying physical coefficients directly.

### [World Volume](12471-world-volume.md)
A World Volume applies a volume shader to the entire scene space, filling it with participating media. It differs from bounded volume objects by assuming the background is infinitely far away. This assumption is accurate for distant light sources like the sun but makes it unsuitable for effects like fog or atmospheric scattering, where most distance between light sources and objects is empty space. It is primarily useful for night-time or other dark scenes.

### [Volume Absorption](12475-volume-absorption.md)
Volume Absorption simulates the attenuation of light as it passes through a participating medium, blocking a portion of the light and allowing the rest to pass straight through. It is primarily used to shade materials such as black smoke, colored glass, or to combine with Volume Scatter for complex media.

### Volumetric Boundary Material
A special material for volumetric interfaces (glass-liquid and liquid-air) that uses a Fresnel BSDF and stores metadata about the bounded volumetric body [S5, unofficial]. It stores indices of refraction, scattering/absorption coefficients, and the scattering direction parameter for the Shlick phase function [S5, unofficial]. It is used specifically for the glass-liquid and liquid-air interfaces in the scene [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray steps and the number of lights contributing to in-scattering [G]. Multi-scattering increases complexity significantly, requiring more bounces or stochastic sampling [S4, unofficial].
*   **Memory Complexity:** Dominated by the VDB grid size. Volumes must fit entirely in GPU memory; out-of-core systems are not supported, leading to VRAM errors if the grid is too large [S2, unofficial].
*   **Performance:** Scattering-heavy media require more light samples than absorption-heavy ones to reduce noise [S2, unofficial]. High simulation resolution reduces blockiness but increases memory and compute cost [S2, unofficial].
*   **Strengths:** Physically-based; supports complex heterogeneous media; integrates with simulation data (VDB); supports blackbody emission for fire [S1][S2, unofficial].
*   **Limitations:** High VRAM usage; noisy renders if samples are insufficient; sensitive to parameter tuning (e.g., transparency depth, anisotropy); case-sensitive channel names [S2, unofficial].
*   **When to Use:** Clouds, smoke, fire, explosions, fog (with World Volume) [S2, unofficial].
*   **When Not to Use:** Simple homogeneous fog (use World Volume or simpler models); scenes with extremely large volumes that exceed VRAM [S2, unofficial].

## Background
The Volume Shader, specifically the "Standard Volume Shader," is a material node in the Redshift renderer developed by Maxon [S2, unofficial][S3][S4, unofficial]. It is designed to provide a physically-based, easy-to-use interface for rendering participating media [S2, unofficial][S3]. The underlying physics is based on the Radiative Transfer Equation and the Beer-Lambert law for transmittance [S3][S4, unofficial]. The use of VDB grids for volumetric data originated at DreamWorks Animation and is supported by tools like Houdini, EmberGen, and Cinema 4D [S2, unofficial]. The "Volumetric Boundary Material" concept appears in earlier photon mapping research, such as the 348B Project Report [S5, unofficial].

## Sources
[S1] Volumes — Blender Manual, https://www.blender.org/manual/nb/3.6/render/materials/components/volume.html, fetched 2026-10-26
[S2] What Is Volumetric Rendering? Volume Shaders Explained, from ... - Maxon, https://www.maxon.net/en/article/volumetric-rendering, fetched 2026-10-26 (unofficial)
[S3] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S4] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
[S5] 348B Project Report, http://www-graphics.stanford.edu/courses/cs348b-competition/cs348b-02/ong/, fetched 2026-10-30 (unofficial)
