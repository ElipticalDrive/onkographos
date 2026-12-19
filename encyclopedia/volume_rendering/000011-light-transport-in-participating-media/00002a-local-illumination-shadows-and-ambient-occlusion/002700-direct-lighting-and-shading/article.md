# Direct Lighting and Shading

Also called: Direct Diffuse Light Calculation, Direct Lighting, General Lighting Calculation, Lambertian Diffuse with GGX Specular, Local Illumination Shading, Local Shading

## Overview
Direct Lighting and Shading computes the illumination at a specific point $\mathbf{p}$ within or on the boundary of a volume by evaluating the direct contribution from light sources, typically using local visibility tests [S1, unofficial][S3, unofficial][S4, unofficial]. It solves the problem of determining how much light reaches a surface or volume element from immediate sources, distinguishing itself from global illumination methods by ignoring indirect bounces [S3, unofficial]. Unlike [Lighting Models](2056-lighting-models.md) which may define broader material responses, this method focuses on the calculation of the lighting term itself, often relying on shadow maps or ray-marching for visibility [S4, unofficial].

## How it works
The method evaluates direct illumination by combining a diffuse term, a specular term, and an ambient floor, modulated by visibility [S1, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs:** Surface normal $\mathbf{n}$, view direction $\mathbf{v}$, light direction $\mathbf{l}$, light color/intensity $\mathbf{I}_L$, material properties (albedo $\rho$, shininess/specular exponent, emissive flag), and visibility status (from shadow map or ray test) [S4, unofficial].
*   **Outputs:** Final shaded color $\mathbf{C}_{final}$ [S1, unofficial].

### Data Structures
*   **Material Properties:** A structure containing diffuse albedo $\rho$, specular shininess, and emissive intensity, which may vary by tissue type (e.g., teeth vs. tissue) [S3, unofficial].
*   **Shadow Map:** A depth texture rendered from the light source's perspective, used to determine visibility [S4, unofficial].

### Steps
1.  **Visibility Determination:** Determine if the point $\mathbf{p}$ is occluded from the light source [S4, unofficial].
    *   If using shadow maps, render the scene from the light's viewpoint to create a depth map [S4, unofficial]. During shading, compare the fragment's depth against the shadow map depth [S4, unofficial].
    *   If using ray marching (common in voxel rendering), trace a ray from $\mathbf{p}$ towards the light source $\mathbf{l}$ and check for intersections with opaque voxels [S1, unofficial].
    *   Let $V$ be the visibility factor ($1$ if visible, $0$ if occluded) [S4, unofficial].
2.  **Diffuse Calculation:** Compute the Lambertian diffuse component [S3, unofficial].
    *   Calculate the dot product between the normal $\mathbf{n}$ and the light direction $\mathbf{l}$: $NdotL = \max(0, \mathbf{n} \cdot \mathbf{l})$ [S1, unofficial][S4, unofficial].
    *   Apply visibility and material/light properties: $L_{diffuse} = V \cdot NdotL \cdot \mathbf{I}_L \cdot \rho$ [G].
3.  **Specular Calculation:** Compute the specular highlight [S1, unofficial].
    *   Calculate the half-vector $\mathbf{h} = \text{normalize}(\mathbf{l} + \mathbf{v})$ [G].
    *   Some implementations use a non-standard half-vector $\mathbf{h} = \text{normalize}(\mathbf{l} - \mathbf{v})$, which is noted as a potential source of incorrect highlights [S1, unofficial].
    *   Compute the specular term using a GGX-like or Blinn-Phong model with Schlick's Fresnel approximation [S1, unofficial].
4.  **Ambient Component:** Add a base ambient term $L_{ambient}$ to ensure visibility in shadowed areas [S1, unofficial][S3, unofficial]. This is often a constant floor or modulated by local density [S3, unofficial].
5.  **Emissive Contribution:** If the material is marked as emissive (e.g., via a block type hash in voxel systems), add the emissive intensity $\mathbf{I}_{emissive}$ [S1, unofficial].
6.  **Combination:** Sum the components.
    *   $\mathbf{C}_{lit} = L_{diffuse} + L_{specular} + L_{ambient} + \mathbf{I}_{emissive}$ [S1, unofficial][S3, unofficial].
7.  **Tone Mapping:** Apply tone mapping to compress the dynamic range [S1, unofficial]. A common method is exponential tone mapping:
    *   $\mathbf{C}_{final} = 1 - \exp(-2 \cdot \mathbf{C}_{lit})$ [S1, unofficial].

### Formulas
*   **Direct Diffuse Light:**
    $$ \text{Direct Diffuse Light} = \text{visibility} \cdot \max(0, \text{dot}(\text{normal}, \text{lightDirection})) $$
    [S4, unofficial]
*   **Final Color (General):**
    $$ \text{Final Color} = \text{DiffuseRadiance} + \text{SpecularRadiance} $$
    [S4, unofficial]
*   **Diffuse Radiance with Ambient Occlusion:**
    $$ \text{diffuseRadiance} = \text{AO} \cdot \text{indirect DiffuseLight} + \text{direct DiffuseLight} $$
    [S4, unofficial]
*   **Specular Reflect Direction:**
    $$ \text{Reflect Direction} = \text{normalize}(\mathbf{I} - 2.0 \cdot \text{dot}(\mathbf{N}, \mathbf{I}) \cdot \mathbf{N}) $$
    where $\mathbf{I}$ is the incoming camera direction and $\mathbf{N}$ is the surface normal [S4, unofficial].

### Parameters
*   **Shininess/Specular Exponent:** Controls the sharpness of specular highlights [S3, unofficial]. Varies by material; teeth may have higher specular reflection than tissue [S3, unofficial].
*   **Light Intensity:** Often modulated by spot fall-off if the light is a spot light [S2, unofficial].
*   **Ambient Factor:** Weighting for the ambient component [S3, unofficial].

### Edge Cases and Pitfalls
*   **Half-Vector Sign Error:** Using $\mathbf{h} = \text{normalize}(\mathbf{l} - \mathbf{v})$ instead of the standard $\mathbf{h} = \text{normalize}(\mathbf{l} + \mathbf{v})$ produces incorrect specular highlights [S1, unofficial].
*   **Start-Voxel Normal:** In voxel traversal, if the ray starts inside a voxel, the normal may default to $(0,1,0)$, which can be inaccurate for interior shading [S1, unofficial].
*   **Shadow Map Precision:** Depth comparison requires an offset (e.g., $0.001$) to prevent shadow acne [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_direct_lighting(normal, view_dir, light_dir, light_color, albedo, shininess, visibility, is_emissive, emissive_intensity):
    # 1. Visibility is passed in (1.0 if visible, 0.0 if occluded)
    
    # 2. Diffuse Component (Lambertian)
    n_dot_l = max(0.0, dot(normalize(normal), normalize(light_dir)))
    # Direct Diffuse Light = visibility * max(0, dot(normal, lightDirection)) [S4, unofficial]
    # Albedo and light color are applied as standard multiplicative factors [G]
    diffuse = visibility * n_dot_l * light_color * albedo
    
    # 3. Specular Component
    # Standard half-vector: h = normalize(l + v) [G]
    # Non-standard variant (voxel shader): h = normalize(l - v) [S1, unofficial]
    half_vec = normalize(normalize(light_dir) + normalize(view_dir))
    n_dot_h = max(0.0, dot(normalize(normal), half_vec))
    # GGX-like specular with Schlick F approximation [S1, unofficial]
    specular = visibility * pow(n_dot_h, shininess) * light_color
    
    # 4. Ambient Component
    # Ambient floor available everywhere [S3, unofficial]
    ambient = light_color * 0.1 * albedo
    
    # 5. Emissive Contribution
    emissive = emissive_intensity if is_emissive else 0.0
    
    # 6. Combination
    lit_color = diffuse + specular + ambient + emissive
    
    # 7. Tone Mapping
    # final = 1 - exp(-2 * lit) [S1, unofficial]
    final_color = 1.0 - exp(-2.0 * lit_color)
    
    return final_color
```

## Subtopics

### [Physically-Based Rendering (PBR) Lighting](6815-physically-based-rendering-pbr-lighting.md)
Uses a microfacet-based BRDF with metallic-roughness parameters, separating diffuse and specular components with energy conservation. Choose this for realistic material appearance across varied lighting.

### [Blinn-Phong Relighting](11122-blinn-phong-relighting.md)
Adjusts Blinn-Phong parameters in real-time for dynamic relighting without retraining. Choose this for artistic control and performance in neural/Gaussian representations.

### [Multi-Light Rendering & Relighting Integration](18921-multi-light-rendering-relighting-integration.md)
Extends single-light shading to arbitrary light counts using BRDF integration and light visibility. Choose this for scenes with multiple dynamic light sources.

### Split-Sum IBL Shading
A forward shading strategy where surfels are shaded independently before rasterization using split-sum Image-Based Lighting (IBL) [S5, unofficial]. It computes outgoing radiance $c_k = k_d \rho L_d(\mathbf{n}) + L_s(\mathbf{r}, r) (F_0 \beta_1 + \beta_2)$, where $L_d$ is diffuse irradiance from a pre-convolved environment map, $L_s$ is prefiltered specular radiance, and $\beta_1, \beta_2$ are BRDF LUT terms [S5, unofficial]. Base reflectivity $F_0 = 0.04(1-\rho) + \rho^2$ interpolates between dielectric and metal Fresnel [S5, unofficial].

### Anisotropic Specular Highlights (Disney)
A method for generating anisotropic specular highlights using the Disney roughness-to-alpha convention [S6, unofficial].

### Sky Light Estimation with MIS
Uses Multiple Importance Sampling (MIS) for environment sky light, requiring MIS for both light and phase functions [S7, unofficial]. It converts cartesian directions to spherical coordinates to calculate PDFs for procedural sky sampling [S7, unofficial].

### Sample Lighting Calculation
Calculates light value at a sample point assuming sun is at infinity, using sun intensity $I_{s\lambda}$ outside the atmosphere [S8]. It attenuates intensity based on the sample's initial height and the light's y-component [S8].

### SH Lighting for Training Renderings
Uses four Spherical Harmonic (SH) lightings (first two bands) for training renderings, as more bases yield little accuracy benefit [S9].

### Far-field Illumination
Represents far-field illumination using a learnable environment cubemap, sampled at the reflected direction $\omega_r(u,v)$ as $C_f(u,v) = \text{cubemap}(\omega_r(u,v))$ [S10, unofficial].

### Client-Side Irradiance Shading
Clients receive and overwrite irradiance maps from a server, adding sampled indirect lighting $L_{diff}(u)$ to direct lighting calculations $L_{total}(x) = L_{diff}(u) + \sum s(\text{light}_l, x)$ [S11, unofficial].

### Direct Diffuse Lighting with Shadow Maps
Specifically calculates direct diffuse light using the Lambertian model and shadow maps for visibility, where visibility is determined by depth testing fragments against the light's depth map [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel per light source if shadow maps are used, or $O(N)$ where $N$ is the number of samples along the shadow ray if ray marching is used [S1, unofficial][S4, unofficial].
*   **Memory Complexity:** $O(W \times H)$ for shadow maps, where $W, H$ are the shadow map dimensions [S4, unofficial].
*   **Performance:** Local illumination is much cheaper to compute than global illumination but achieves reasonable image quality [S3, unofficial]. It is suitable for real-time applications [S4, unofficial].
*   **Strengths:** Simple to implement, fast [S3, unofficial].
*   **Limitations:** Does not account for indirect lighting (color bleeding, soft shadows from multiple bounces) [S3, unofficial].
*   **When to use:** Real-time rendering, voxel games, medical visualization where speed is critical [S1, unofficial][S3, unofficial][S4, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method originates from standard computer graphics shading techniques, adapted for volume rendering [S3, unofficial]. Local illumination was highlighted in volume visualization tutorials as a cost-effective way to add depth and shape to volumetric data, such as medical scans (e.g., skulls) [S3, unofficial]. The use of shadow maps for voxel cone tracing and direct lighting evaluation was explored in real-time voxel applications [S4, unofficial]. The specific implementation details, such as the non-standard half-vector and exponential tone mapping, are found in community voxel shaders [S1, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] destroflyer/cubes, https://github.com/destroflyer/cubes, fetched 2026-10-26 (unofficial)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S5] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S6] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S7] Lighting And Transmittance, https://sergeneren.com/2019/04/26/lighting-and-transmittance/, fetched 2026-10-30 (unofficial)
[S8] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
[S9] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28
[S10] Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere, https://doi.org/10.48550/arXiv.2512.14180, fetched 2026-10-30 (unofficial)
[S11] NetLight: Cloud Baked Indirect Illumination, https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=8031&context=etd, fetched 2026-10-26 (unofficial)
