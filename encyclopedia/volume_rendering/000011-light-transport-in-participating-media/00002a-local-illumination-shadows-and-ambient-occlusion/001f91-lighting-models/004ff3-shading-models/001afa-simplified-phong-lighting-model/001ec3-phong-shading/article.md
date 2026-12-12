# Phong Shading

Also called: Blinn-Phong (incorrectly implemented as Phong), Phong Illumination, Phong Illumination Model, Phong Illumination in Ray Casting, Phong Model, Phong Shading Model, Standard Phong Illumination Model

## Overview
Phong Shading is a local illumination model that calculates the color of a surface point by summing ambient, diffuse, and specular components based on the surface normal, light direction, and view direction [S2][S4, S11, unofficial]. It solves the problem of rendering smooth, shiny surfaces by approximating specular highlights, providing a significant visual improvement over flat or Gouraud shading [S5, unofficial][S9]. It differs from its sibling [Blinn-Phong Shading Model](2239-blinn-phong-shading-model.md) by using the reflection vector for specular calculation rather than the half-vector, and from [Phong Shading Model for Volume Data](1353-phong-shading-model-for-volume-data.md) by being a general surface model rather than one specifically adapted for volume gradients [S11, S12, unofficial].

## How it works
**Inputs:**
*   Surface position $P$ [S14, unofficial].
*   Surface normal $N$ (unit vector). In volume rendering, $N$ is typically the normalized gradient of the scalar field at the sample point [S11, S12, unofficial].
*   Light direction $L$ (unit vector from surface to light source) [S12, unofficial].
*   View direction $V$ (unit vector from surface to camera/viewer) [S20, unofficial].
*   Material properties: Ambient coefficient $k_a$, Diffuse coefficient $k_d$, Specular coefficient $k_s$, Shininess exponent $n$ (or $\alpha$), and object color(s) [S2][S4, unofficial].
*   Light properties: Ambient intensity/color $I_a$, Diffuse intensity/color $I_d$, Specular intensity/color $I_s$ [S2][S4, unofficial].

**Outputs:**
*   Final color $I$ (or radiance approximation) at the surface point [S11, unofficial][S15].

**Data Structures:**
*   Material parameters: coefficients $k_a, k_d, k_s$, exponent $n$, and object color(s) [S2][S4, unofficial].
*   Light parameters: intensities/colors $I_a, I_d, I_s$ [S2][S4, unofficial].

**Steps:**
1.  **Compute Normal:** If not provided, compute the normal $N$ as the normalized gradient of the volume data at the sample point [S11, S12, unofficial].
2.  **Compute Ambient Component:** Calculate the ambient contribution, which is constant and independent of light direction [S2][S10, unofficial].
    $$ I_{ambient} = k_a I_a $$
    Where $k_a$ is the ambient reflection coefficient and $I_a$ is the ambient light intensity/color [S2][S10, unofficial].
3.  **Compute Diffuse Component:** Calculate the Lambertian diffuse reflection [S20, unofficial]. This depends on the angle between the light direction $L$ and the normal $N$ [S2][S5, unofficial].
    $$ I_{diffuse} = k_d I_d \max(0, N \cdot L) $$
    Where $k_d$ is the diffuse reflection coefficient and $I_d$ is the diffuse light intensity/color [S2, S15]. The $\max(0, \dots)$ ensures no light is reflected if the surface faces away from the light [S15].
4.  **Compute Specular Component:** Calculate the specular highlight [S19, unofficial]. This depends on the alignment between the view direction $V$ and the reflection direction $R$ [S2][S5, unofficial].
    *   Compute the reflection vector $R$:
        $$ R = 2(N \cdot L)N - L $$
        [S4, S13, unofficial][S15]
    *   Compute the specular intensity:
        $$ I_{specular} = k_s I_s \max(0, V \cdot R)^n $$
        Where $k_s$ is the specular reflection coefficient, $I_s$ is the specular light intensity/color, and $n$ is the shininess exponent [S2][S11, unofficial][S15]. A higher $n$ results in a sharper, smaller highlight [S5, unofficial].
5.  **Combine:** Sum the components to get the final color:
    $$ I = I_{ambient} + I_{diffuse} + I_{specular} $$
    [S10, S21, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def phong_shading(position, normal, light_direction, view_direction, material, light):
    # Normalize inputs
    N = normalize(normal)
    L = normalize(light_direction)
    V = normalize(view_direction)
    
    # Ambient component
    ambient = material.k_a * light.I_a
    
    # Diffuse component
    # Clamp dot product to 0 to handle back-facing surfaces
    diff_factor = max(dot(N, L), 0.0)
    diffuse = material.k_d * light.I_d * diff_factor
    
    # Specular component
    # Calculate reflection vector R
    # R = 2 * (N . L) * N - L
    N_dot_L = dot(N, L)
    R = 2.0 * N * N_dot_L - L
    
    # Calculate specular intensity
    # Clamp dot product to 0
    spec_factor = max(dot(V, R), 0.0)
    specular = material.k_s * light.I_s * (spec_factor ** material.n)
    
    # Combine
    color = ambient + diffuse + specular
    
    return color
```

**Parameters:**
*   $n$ (shininess): Controls the size of the specular highlight. Typical values range from 10 (dull) to 128 (mirror-like) [S2][S7, S19, unofficial].
*   $k_a, k_d, k_s$: Material coefficients, typically in $[0, 1]$ [S2][S4, unofficial].
*   Light direction: Often fixed in camera space, e.g., $(0.4, 0.4, -1)$ [S13, unofficial].

**Edge Cases and Pitfalls:**
*   **Back-facing surfaces:** The dot product $N \cdot L$ becomes negative. The $\max(0, \dots)$ clamp prevents negative lighting contributions [S15][S21, unofficial].
*   **Precision:** High shininess exponents can lead to numerical instability if not clamped properly [S13, unofficial].
*   **Non-physical:** The model is empirical and not physically based; it does not conserve energy or account for microfacet distribution [S4, unofficial][S15].
*   **Volume Normals:** In volume rendering, normals are approximated via gradients, which can be noisy or inaccurate at low resolutions [S11, S12, unofficial].

## Subtopics

### [Reflectance Map Shading](3606-reflectance-map-shading.md)
Reflectance Map Shading evaluates the Phong model per-pixel using cube map dependent texture reads, avoiding the need to normalize vectors. It serves as an optimization to reduce lookup table size by replacing per-pixel dot-product calculations with a direct lookup into a pre-computed reflectance map organized as six $n \times n$ tables.

### [Phong Shading with Exponential Fog](4998-phong-shading-with-exponential-fog.md)
Phong Shading with Exponential Fog is a local illumination model that combines standard Phong lighting components with exponential depth cueing to simulate distance-based fading in volume rendering. It extends [Phong Shading](1853-phong-shading.md) by integrating a distance-dependent attenuation factor into the final color calculation. It differs from [Reflectance Map Shading](3606-reflectance-map-shading.md) by computing lighting dynamically per fragment rather than via precomputed textures.

### Illuminated Line Rendering
A method to render illuminated line primitives using texture mapping hardware to enhance spatial perception, replacing flat shading [S22]. The diffuse component is $I_{diffuse} = k_{diffuse} \sqrt{1 - (l \cdot t)^2}^p$ and the specular component is $I_{specular} = k_{specular} \left( \sqrt{1 - (l \cdot t)^2} \sqrt{1 - (v \cdot t)^2} - (l \cdot t)(v \cdot t) \right)^m$, where $l$ is light direction, $v$ is viewing direction, $t$ is tangent vector, $k$ are coefficients, $p$ is an exponent for brightness compensation, and $m$ is the specular exponent [S22].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per surface point per light source [S4, G, unofficial].
*   **Memory Complexity:** $O(1)$ for material and light parameters [G].
*   **Performance:** Widely used for real-time direct illumination due to its low computational cost [S4, unofficial].
*   **Strengths:** Simple to implement, computationally efficient, produces visually pleasing specular highlights [S9, S15].
*   **Limitations:** Not physically based, does not account for indirect lighting or shadows (unless added separately), approximates specular reflection [S4, unofficial][S15].
*   **When to use:** Real-time rendering, simple scenes, when performance is critical [S4, unofficial][S15].
*   **When not to use:** Physically based rendering, scenes requiring accurate indirect lighting or caustics [S4, unofficial][S15].

## Background
Phong Shading was developed by Bui Tuong Phong in 1975 [S4, unofficial][S15]. It was introduced to provide a more realistic appearance of shiny surfaces compared to flat shading, by interpolating normals across polygons (in the context of polygon rendering) or evaluating the lighting model at each point (in ray casting/volume rendering) [S5, S12, unofficial]. It has become a de facto baseline for local illumination in computer graphics [S4, unofficial].

## Sources
[S1] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)
[S2] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S3] Antara: An Interactive 3D Volume Rendering and Visualization Framework, https://arxiv.org/abs/1812.04233v1, fetched 2026-10-26 (unofficial)
[S4] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S5] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S6] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S7] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S8] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S9] Enhanced volumetric visualization for real time 4D intraoperative ophthalmic swept-source OCT, https://doi.org/10.1364/boe.7.001815, fetched 2026-11-08
[S10] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S11] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S12] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S13] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S14] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S15] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S16] [PDF] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S17] Learning to Predict 3D Objects with an Interpolation-based Differentiable Renderer, https://doi.org/10.48550/arxiv.1908.01210, fetched 2026-10-26 (unofficial)
[S18] PDF Direct Volume Rendering - KTH, https://www.kth.se/social/files/565e35dff27654457fb84363/08_VolumeRendering.pdf, fetched 2026-10-27 (unofficial)
[S19] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S20] MProgramingUnityCsharp/VoxelCoreEngine, https://github.com/MProgramingUnityCsharp/VoxelCoreEngine, fetched 2026-10-27 (unofficial)
[S21] GPU Ray Marching for Ambient Occlusion, https://www.scribd.com/document/520755804/imm6392, fetched 2026-10-28 (unofficial)
[S22] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
