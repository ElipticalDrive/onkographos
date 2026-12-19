# Surface Shading Effects


## Overview
Surface Shading Effects evaluate visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, modulating scattered light or surface color based on local density, normals, and occlusion [G]. Unlike sibling methods that compute full light transport or complex shadow maps, this family focuses on lightweight per-sample attenuation factors or explicit surface shading models for voxel structures, prioritizing performance and visual plausibility [G].

## Shared principles
All methods in this family share the core mechanism of evaluating visibility or illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume, based on a light source direction $\mathbf{l}$ or environment [G].

1.  **Visibility/Transmittance Evaluation:** The fundamental operation is determining how much light reaches $\mathbf{p}$ from a source [G]. This involves integrating the extinction coefficient $\sigma_t(\mathbf{x})$ along a path from the source to $\mathbf{p}$ (or vice versa) [G]. The transmittance $T$ is calculated as:
    $$ T = \exp\left(-\int_{\mathbf{p}_{source}}^{\mathbf{p}} \sigma_t(\mathbf{x}) \, d\mathbf{x}\right) $$
    In discrete implementations, this integral is approximated by summing $\sigma_t \cdot \Delta s$ over samples along the ray [G].

2.  **Local Shading Models:** For surface-like appearance in volumes, normals are approximated from the volume gradient $\mathbf{g} = \nabla V$ [G]. A simple absorption and emission model is typically used because it is relatively cheap to evaluate and yields sufficient visual results [G].

3.  **Shadowing Approximation:** Shadows are computed by testing occlusion along the direction to the light source [G].

4.  **Ambient Occlusion:** Indirect illumination is approximated by integrating over the hemisphere or using simplified models (e.g., upward ray for sky light) [G]. The ambient contribution $L_{ambient}$ is often modulated by a shadowing factor based on local density:
    $$ L_{ambient} = L_{sky} \cdot \exp(-D_{up}) \cdot AO_{factor} $$
    where $D_{up}$ is the integrated density along an upward ray [G].

## Subtopics

### [Powder Sugar Effect](1713-powder-sugar-effect.md)
The Powder Sugar Effect is a local illumination approximation for participating media that reduces scattered light in low-density regions to approximate the lack of available illumination at cloud fringes [G]. It applies a density-dependent attenuation factor directly to the scattered light increment during integration, distinguishing it from sibling methods that modify shadowing or ambient occlusion terms [G]. See [Powder Sugar Effect](1713-powder-sugar-effect.md).

### [Terrain Shading with Direct and Ambient Light](4424-terrain-shading-with-direct-and-ambient-light.md)
This method computes the final color of a terrain surface point by combining surface albedo, direct sunlight (modulated by shadow and cloud shadow), and hemispheric ambient light (sky and ground bounce modulated by ambient occlusion) [G]. It builds on [Surface Shading Effects](11369-surface-shading-effects.md) and distinguishes itself from siblings like the Powder Sugar Effect by explicitly separating direct illumination from a two-component hemispheric ambient model, and from Terrain Shader Lighting and Effects by relying on a specific baked normal map and bias-based shadow tracing rather than generic lighting parameters [G]. See [Terrain Shading with Direct and Ambient Light](4424-terrain-shading-with-direct-and-ambient-light.md).

### [Terrain Shader Lighting and Effects](6926-terrain-shader-lighting-and-effects.md)
This method provides real-time lighting for voxel-based terrain rendered as chunk meshes, combining baked vertex colors with dynamic global and local illumination [G]. It solves the problem of achieving visually rich terrain appearance in voxel engines by blending face-dependent directional shading, soft shadows from spherical occluders, and point light attenuation, while applying post-processing effects like grid overlays and mode-switch visual rings [G]. It differs from pure volume rendering methods by operating on discrete surface normals of meshed chunks rather than continuous volume gradients, and from simple ambient occlusion methods by including explicit directional face shading and soft shadowing calculations [G]. See [Terrain Shader Lighting and Effects](6926-terrain-shader-lighting-and-effects.md).

### Lighting
- Implements a day/night sun cycle with sunset scattering, sun disc, halo and stars [S1, unofficial].
- Generates single-sample golden-angle PCF soft shadows jittered with interleaved gradient noise, where TAA accumulates the penumbra [S1, unofficial].
- Computes bit-test ambient occlusion bilinearly interpolated across the hit face [S1, unofficial].

### Backlighting Glow
- A shading technique for thin, translucent objects like wings that adds a term brightening the surface as it turns away from the light source while the camera looks toward it, simulating light transmission through the wing membrane [S2, unofficial].
- Uses a fixed sun direction vector `vec3(-0.42, 0.60, -0.68)` as the primary light source [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
