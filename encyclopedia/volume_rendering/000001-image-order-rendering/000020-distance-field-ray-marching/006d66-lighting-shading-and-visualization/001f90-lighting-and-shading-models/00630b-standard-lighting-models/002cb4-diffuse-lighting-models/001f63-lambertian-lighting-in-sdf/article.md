# Lambertian Lighting in SDF

Also called: Lambertian Shading, Lambertian Lighting, Lambertian Model, Lambertian Diffuse, Lambertian Lighting Model, Lambert Shading

## Overview
Lambertian Lighting in SDF calculates diffuse illumination for a surface point $\mathbf{p}$ derived from a Signed Distance Field (SDF), using the surface normal $\mathbf{n}$ and the light direction $\mathbf{l}$ [S3, S5, unofficial]. It models ideal diffuse reflection where light is scattered equally in all directions, ignoring specular components [S2, S5, unofficial]. Unlike [Phong Shading with SDF Normals](1977-phong-shading-with-sdf-normals.md) which includes specular highlights, this method computes only the diffuse term, making it computationally cheaper and suitable for matte materials [S2, S5, unofficial]. It builds on [Diffuse Lighting Models](5343-diffuse-lighting-models.md) by adapting the standard Lambertian BRDF to the implicit geometry representation provided by SDFs, where normals are estimated rather than stored [S4, unofficial].

## How it works
**Inputs:**
*   Surface position $\mathbf{p}$ (world or object space) [S1, G, unofficial].
*   Surface normal $\mathbf{n}$ (normalized) [S1, G, unofficial].
*   Light position $\mathbf{l}_{pos}$ (or light direction $\mathbf{l}$ if already normalized) [S1, G, unofficial].
*   Light color/intensity $\mathbf{C}_{light}$ (often a vector or scalar multiplier) [S1, G, unofficial].
*   Base color/albedo $\mathbf{C}_{base}$ (texture or constant) [S5, G, unofficial].
*   Ambient term $\mathbf{C}_{ambient}$ (optional, often a constant or scaled base color) [S1, S6, unofficial].

**Outputs:**
*   Final pixel color $\mathbf{C}_{final}$ [S1, G, unofficial].

**Data Structures:**
*   No complex data structures required. The method operates on scalar and vector values computed per fragment/pixel during ray marching or sphere tracing [G].

**Steps:**
1.  **Coordinate Transformation (if needed):** If the light position is in object space and the surface point is in texture or another local space, transform the light position to match the surface point's coordinate system [S1, unofficial]. For example, converting from object space `[-0.5, 0.5]` to texture space `[0, 1]` involves:
    $$ \mathbf{L}_{posTex} = \frac{\mathbf{L}_{posObj} - \mathbf{min}}{\mathbf{max} - \mathbf{min}} $$
    where $\mathbf{min} = (-0.5, -0.5, -0.5)$ and $\mathbf{max} = (0.5, 0.5, 0.5)$ [S1, unofficial].
2.  **Light Direction Calculation:** Compute the vector from the surface point to the light source and normalize it [S1, S3, unofficial]:
    $$ \mathbf{l} = \text{normalize}(\mathbf{L}_{posTex} - \mathbf{p}) $$
    If the light direction is provided directly, ensure it is normalized [S3, unofficial].
3.  **Normal Normalization:** Ensure the surface normal $\mathbf{n}$ is normalized [S1, unofficial]. In SDF contexts, $\mathbf{n}$ is typically estimated via finite differences of the SDF function $S(\mathbf{p})$:
    $$ \mathbf{n} = \text{normalize}(\nabla S(\mathbf{p})) $$
    [S1, S4, unofficial].
4.  **Diffuse Term Calculation:** Compute the dot product of the normal and the light direction, clamping negative values to zero [S3, S4, unofficial]:
    $$ \text{diff} = \max(0.0, \mathbf{n} \cdot \mathbf{l}) $$
    [S1, S3, S4, S6, unofficial].
5.  **Final Color Computation:** Combine the base color, ambient lighting, and the diffuse term scaled by light intensity and color [S1, S6, unofficial]:
    $$ \mathbf{C}_{final} = \mathbf{C}_{base} \times (\mathbf{C}_{ambient} + \text{diff} \times \mathbf{C}_{light}) $$
    [S1, unofficial]. If ambient is not used, $\mathbf{C}_{ambient}$ is zero [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lambertian_lighting_sdf(p, n, light_pos, light_color, base_color, ambient_color=vec3(0.0)):
    """
    Calculate Lambertian diffuse lighting for an SDF surface.
    
    Args:
        p (vec3): Surface position.
        n (vec3): Surface normal (should be normalized).
        light_pos (vec3): Light position in the same coordinate space as p.
        light_color (vec3): Light color/intensity.
        base_color (vec3): Albedo/base color of the surface.
        ambient_color (vec3): Ambient lighting contribution. Default 0.
        
    Returns:
        vec3: Final color.
    """
    # Step 1 & 2: Calculate and normalize light direction
    # Note: If light_pos is already in the correct space relative to p, 
    # no transformation is needed. If not, transform light_pos first.
    l = normalize(light_pos - p)
    
    # Step 3: Ensure normal is normalized (if n is not guaranteed normalized)
    n = normalize(n)
    
    # Step 4: Calculate diffuse term
    diff = max(dot(n, l), 0.0)
    
    # Step 5: Combine terms
    # Using the formula from [S1, unofficial]: baseRGB * (ambient + diff * lightIntensity) * lightColor
    # Note: light_color may already include intensity, or intensity is a scalar.
    # Assuming light_color is the full color vector including intensity.
    final_color = base_color * (ambient_color + diff * light_color)
    
    return final_color
```

**Parameters:**
*   **Albedo ($\mathbf{C}_{base}$):** The percentage of light a surface reflects, determining the object's base color [S5, unofficial].
*   **Ambient Term:** Often set to zero for pure diffuse models [S2, unofficial], or a small constant to prevent black shadows [S1, unofficial].
*   **Light Color:** Typically a white or tinted vector [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Normal Estimation Error:** In SDFs, normals are approximated via finite differences [G].
*   **Coordinate Space Mismatch:** Light position and surface point must be in the same coordinate space [S1, unofficial].
*   **Degenerate Normals:** At singularities or flat regions where the gradient is zero, the normal may be undefined. [G] A common guard is to check if `length(n) < epsilon` and use a default normal (e.g., `(0,1,0)`) or skip shading.

## Subtopics

### [Sphere Tracing with Shading](3812-sphere-tracing-with-shading.md)
Sphere Tracing with Shading is a shading extension of the sphere tracing system that derives surface normals from the SDF using finite differences, calculates diffuse lighting in world space, and combines a base color with computed light. It extends basic sphere tracing by estimating surface normals via finite differences and applying a Lambertian lighting model in world space. Unlike [Sphere Tracing Basics](52-sphere-tracing-basics.md), which returns a flat base color, this method calculates per-pixel lighting intensity based on the angle between the surface normal and the light direction. It builds on [Lambertian Lighting in SDF](2023-lambertian-lighting-in-sdf.md) by providing the specific implementation details for normal estimation and integration within the Unity shader pipeline.

### [Phong Shading with Shadows](4356-phong-shading-with-shadows.md)
Phong Shading with Shadows calculates the final color of a surface point by combining ambient, diffuse, and specular lighting components using the Phong reflection model, modulated by shadow factors. It supports multiple light types including positional, head, and camera lights, with cone angle, attenuation, and one-sided lighting. Unlike its parent [Lambertian Lighting in SDF](2023-lambertian-lighting-in-sdf.md), which computes only diffuse lighting, this method adds specular highlights and shadowing.

### [Lambertian Diffuse Shading with Fog](15995-lambertian-diffuse-shading-with-fog.md)
This method computes lighting using Lambertian diffuse reflection, ambient light, and exponential fog, then maps the result to terminal colors with optional gamma correction.

### Visualization-Oriented Shading
A shading configuration using camera-aligned two-sided diffuse shading and optional Screen-Space Ambient Occlusion (SSAO) to improve surface readability, contrast, and perception of local depth in scientific visualization [S7]. For two-sided rendering, the surface normal is reversed for back-facing fragments before evaluating the diffuse term [S7]. Camera-aligned lighting places the light direction near the viewing direction to provide consistent illumination over view-facing structures [S7].

### Diffuse Lighting Framebuffer Write
Writes diffuse lighting (dot product of normal and light direction) to the framebuffer for visible pixels [S8, unofficial]. It loops over tiles, calculates the shade as `-dot(n, l)` (note the sign difference, likely due to coordinate system conventions), clamps it to `[0, 1]`, scales to 255, and writes a grayscale value to the pixel [S8, unofficial]. If the pixel is occluded, it writes black [S8, unofficial].

### Polygon Lighting Model
Computes diffuse lighting intensity for a polygon based on the angle between the light vector and polygon normal, with a base ambient term. The formula is:
$$ \text{lighting} = 0.2 + 1 - \sqrt{\frac{\text{degrees}(\arccos(\frac{\mathbf{lightVector} \cdot \mathbf{normal}}{|\mathbf{lightVector}|})}{180}} $$
clamped to $[0, 1]$ [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment/pixel, assuming normal estimation is $O(1)$ (finite differences) [G]. The cost is dominated by the SDF evaluation and normal estimation during ray marching, not the lighting calculation itself [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per fragment [G]. No additional buffers are required beyond the standard framebuffer and SDF texture [G].
*   **Measured Performance:** Very fast. The Lambertian model is one of the simplest lighting models, requiring only a dot product and a max operation [S2, S6, unofficial]. It is significantly faster than Phong or Blinn-Phong models which require specular calculations [S2, unofficial].
*   **Scaling:** Scales linearly with the number of fragments. Performance is limited by the cost of SDF evaluation and normal estimation, which depends on the complexity of the SDF function and the number of ray march steps [G].
*   **Strengths:** Simple, computationally inexpensive, physically plausible for diffuse surfaces, easy to implement [S2, S5, unofficial].
*   **Limitations:** Does not account for specular highlights, making it unsuitable for shiny or metallic surfaces [S2, unofficial]. Does not include shadowing unless explicitly added (e.g., via shadow rays) [S4, unofficial]. Normal estimation via finite differences can be noisy or inaccurate for complex SDFs [S1, S4, unofficial].
*   **When to use:** Matte materials, educational examples, real-time applications where performance is critical, or as a base for more complex models [S2, S5, unofficial].
*   **When not to use:** Shiny/metallic surfaces, scenes requiring accurate specular highlights, or when high-fidelity normal maps are available and finite difference normals are insufficient [S2, unofficial].

## Background
The Lambertian model is a basic model for diffuse reflections that does not depend on viewpoint coordinates [S5, unofficial]. It assumes that light is reflected equally in all directions around the hemisphere [S5, unofficial]. It is a simplification of the Phong model, where specular reflection is ignored [S2, unofficial]. The model is widely used in computer graphics for its simplicity and physical plausibility for diffuse surfaces [S5, unofficial]. It is used in both direct and indirect diffuse reflections in implementations like Voxel Cone Tracing [S5, unofficial]. The adaptation to SDFs leverages the ability to compute normals via gradients of the distance field, allowing for smooth shading of implicit surfaces [S1, S4, unofficial].

## Sources
[S1] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S2] Learning to Predict 3D Objects with an Interpolation-based Differentiable Renderer, https://doi.org/10.48550/arxiv.1908.01210, fetched 2026-10-26 (unofficial)
[S3] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S4] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S5] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S6] Sphere Tracing and Ray Marching, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5-sphere-tracing-and-ray-marching, fetched 2026-10-27 (unofficial)
[S7] Visual tools for 3D plasma simulation: GPU-based isosurface extraction ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC13674866/, fetched 2026-10-30
[S8] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
[S9] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
