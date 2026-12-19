# Emission-only Model

Also called: Direct Volume Rendering (Emission Model), Emission Model, Glow Only Model, Glow model, Glowing transparent gas

## Overview
The Emission-only Model renders a participating medium as a collection of transparent, self-luminous particles that add intensity to the view ray without attenuating it [S1, unofficial][S4, unofficial]. It solves the problem of visualizing glowing phenomena, such as hot tenuous gases, fluorescent stains, or neutron clouds, where the primary visual cue is the accumulated brightness of the volume itself rather than its interaction with external light [S1, unofficial][S4, unofficial]. Unlike the [Emission-Absorption Model](927-emission-absorption-model.md), which accounts for occlusion and depth ordering via attenuation, the Emission-only Model is order-independent because addition is commutative, meaning swapping volume segments along the ray does not change the final result [S6, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D scalar field $f(\mathbf{x})$ representing density or concentration, and a viewing ray defined by origin $\mathbf{o}$ and direction $\boldsymbol{\omega}$ [G].
*   **Output:** The final radiance $I(s)$ at distance $s$ along the ray [S1, unofficial].

**Data Structures**
*   **Scalar Field:** A 3D grid or texture storing values $f(\mathbf{x})$ [G].
*   **Ray:** Defined by origin $\mathbf{o}$ and unit direction $\boldsymbol{\omega}$ [G].
*   **Integration Path:** A sequence of sample points $\mathbf{x}_i = \mathbf{o} + t_i \boldsymbol{\omega}$ along the ray [G].

**Formulas**
The differential change in radiance $dL$ (or intensity $dI$) over a differential path length $dt$ is governed by the emission source term $g(s)$ [S1, unofficial][S4, unofficial]:

$$ \frac{dI}{ds} = g(s) $$

Where $g(s)$ is the added intensity per unit ray length [S4, unofficial]. In many implementations, $g(s)$ is derived from the scalar field $f(\mathbf{x})$ and a constant emission coefficient $C$ [S1, unofficial][S4, unofficial]:

$$ g(s) = C \cdot f(\mathbf{x}(s)) $$

Alternatively, using the extinction coefficient $\tau(s)$ as a density proxy for emission [S1, unofficial][S8]:

$$ g(s) = C(s) \tau(s) $$

The solution to this differential equation is the integral of the source term added to the initial background intensity $I_0$ [S1, unofficial][S4, unofficial][S8]:

$$ I(s) = I_0 + \int_0^s g(t) \, dt $$

**Parameters**
*   $C$: Emission constant or intensity per unit projected area. Typical values depend on the dynamic range of the output device; it must be scaled carefully to prevent overflow [S1, unofficial].
*   $I_0$: Initial intensity (background radiance) at the start of the ray ($s=0$) [S1, unofficial].

**Pseudocode**
The following Python-like pseudocode implements the emission-only model for a single ray, assuming a scalar field `field` accessible via `field.sample(x, y, z)` and a constant `emission_coefficient` [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_emission_only_ray(origin, direction, field, emission_coefficient, background_intensity, num_samples, step_size):
    """
    Renders a single ray using the emission-only model.
    
    Args:
        origin: (x, y, z) tuple, ray origin.
        direction: (dx, dy, dz) tuple, normalized ray direction.
        field: Object with method sample(x, y, z) returning scalar density.
        emission_coefficient: Float, C in the formula g(s) = C * f(x).
        background_intensity: Float, I_0.
        num_samples: Integer, number of integration steps.
        step_size: Float, distance between samples.
        
    Returns:
        Float, final intensity I(s).
    """
    x, y, z = origin
    current_intensity = background_intensity
    
    for _ in range(num_samples):
        # 1. Interpolate scalar field f(X) at current position
        density = field.sample(x, y, z)
        
        # 2. Map f to source term g
        # g(s) = C * f(x)
        source_term = emission_coefficient * density
        
        # 3. Integrate g along the ray
        # dI = g(s) * dt
        current_intensity += source_term * step_size
        
        # Advance ray
        x += direction[0] * step_size
        y += direction[1] * step_size
        z += direction[2] * step_size
        
    return current_intensity
```

**Edge Cases and Pitfalls**
*   **Unbounded Intensity:** Because there is no attenuation term, the accumulated intensity can exceed the representable range of the output device (e.g., 0-255 for 8-bit images) if the volume is thick or the emission coefficient is too high [S1, unofficial][S4, unofficial]. The constant $C$ must be chosen carefully to avoid saturation [S1, unofficial].
*   **Order Independence:** Since addition is commutative, the model cannot distinguish depth order [S6, unofficial]. This is similar to Maximum Intensity Projection (MIP) in that it is order-independent [S6, unofficial].
*   **Linear Optics Assumption:** The model assumes that emitted light $L_e$ does not depend on incoming light $L_i$ [S7, book]. This holds under linear optics assumptions [S7, book].

## Subtopics

### Spatially Constrained Emission Modeling
A variant used in differentiable rendering to prevent overfitting [S9]. Light sources are modeled as area lights with a cosine-based directional profile [S9]. To avoid misinterpreting highlights as light sources, spatial variation of emission is initially restricted to a single intensity value per object based on instance segmentation [S9]. Spatially-varying emission is enabled only after light sources have been identified by the optimization [S9]. Unrestricted optimization converges to implausible solutions with spatially varying emission on all scene surfaces [S9].

### Emissive Area Lighting
A model where voxels act as area light sources with configurable radiant flux, glow attenuation, and total power density [S10]. The emission intensity is calculated as $Emit \times (10^{Power})$, where $Emit$ is the base emission value and $Power$ is an exponent multiplier [S10]. The `Emit->Glow` parameter models energy loss on surfaces closer to the light source, while `Emit->Total` sets the total power for all voxels or power density [S10]. This model enhances post-processing Bloom and Bokeh effects but does not directly illuminate surfaces [S10]. It requires the GI (stochastic sampling) option enabled for advanced lighting effects [S10]. It is only supported on Cubic, RG, and RE voxel shapes; other shapes ignore emissive area parameters [S10]. For small but intense point-like light sources, `Emit->Total` should be used instead of `Emit->Power` to avoid artifacts [S10].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of sample points along the ray [G]. The integration is a simple summation, making it computationally inexpensive compared to models involving transmittance calculations or scattering [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per ray for the integration state, plus the memory required to store the scalar field $f(\mathbf{x})$ [G].
*   **Strengths:** Extremely fast; suitable for real-time visualization of glowing phenomena like flames, neon, or fluorescence [S1, unofficial][S4, unofficial]. Order-independent, which simplifies sorting and blending [S6, unofficial].
*   **Limitations:** Cannot represent occlusion or shadows; the volume appears as a "glow" without depth cues regarding which parts are in front [S6, unofficial]. Intensity can easily saturate the display range [S1, unofficial].
*   **When to use:** When visualizing self-luminous media where transparency is high and occlusion is negligible (e.g., hot tenuous gas, fluorescent stains) [S1, unofficial].
*   **When not to use:** When depth ordering, shadows, or realistic light transport (absorption/scattering) are required [G].

## Background
The Emission-only Model originates from early direct volume rendering techniques, notably described by Marc Levoy and others in the context of optical models for volume rendering [S1, unofficial]. It is based on the physical principle that in the limit as particle size or number density approaches zero while emission goes to infinity in a compensating manner, absorption can be neglected [S1, unofficial]. This model is particularly useful for simulating phenomena like fluorescent stains in micrographs or neutron clouds [S1, unofficial][S4, unofficial]. It is a foundational component in the family of optical models, serving as the base case before adding absorption and scattering terms [S1, unofficial][S7, book].

## Sources
[S1] [PDF] Optical Models for Direct Volume Rendering - Duke Computer Science, https://courses.cs.duke.edu/spring03/cps296.8/papers/max95opticalModelsForDirectVolumeRendering.pdf, fetched 2026-10-26 (unofficial)
[S2] [Graphics] Volume Rendering - GitHub Pages, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S3] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S4] Mathematical models for volume rendering and neutron transport, https://digital.library.unt.edu/ark:/67531/metadc1274949/?q=volume rendering equation, fetched 2026-10-28 (unofficial)
[S5] Volume Rendering in Offline Renderer · A Graphics Guy's Note, https://agraphicsguynotes.com/posts/volume_rendering_in_offline_renderer/, fetched 2026-10-28 (unofficial)
[S6] Direct Volume Rendering, https://cscheid.net/writing/data_visualization/direct_volume_rendering/, fetched 2026-10-29 (unofficial)
[S7] 11.1 Volume Scattering Processes, https://pbr-book.org/4ed/Volume_Scattering/Volume_Scattering_Processes, fetched 2026-10-29 (book)
[S8] Direct_Volume_Rendering.md, https://github.com/pyvista/pyvista/files/9562449/Direct_Volume_Rendering.md, fetched 2026-10-29
[S9] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
[S10] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
