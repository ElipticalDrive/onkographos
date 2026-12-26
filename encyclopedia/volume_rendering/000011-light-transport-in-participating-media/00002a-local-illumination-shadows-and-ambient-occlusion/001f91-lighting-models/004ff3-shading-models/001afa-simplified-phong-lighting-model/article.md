# Simplified Phong Lighting Model

Also called: Diffuse Illumination Model, Phong Diffuse Only, Phong Illumination, Phong Illumination Model, Simplified Phong Shading

## Overview
The Simplified Phong Lighting Model is a local illumination technique applied during Direct Volume Rendering (DVR) to provide three-dimensional shape cues [S3, S4, unofficial]. It calculates lighting using a Phong model with ambient, diffuse, and specular components [S3, S6, unofficial]. Unlike [Gradient-based Shading with Phase Functions](1020-gradient-based-shading-with-phase-functions.md) which models complex light scattering, or [Lambert Shading with Shadow Rays](1133-lambert-shading-with-shadow-rays.md) which focuses on shadowing, this method explicitly computes reflection vectors based on the data gradient to simulate surface-like illumination [S1, unofficial][S3, S8, unofficial]. It sets itself apart from [Blinn-Phong Shading Model](2239-blinn-phong-shading-model.md) by using the reflection vector for specular calculation rather than the half-vector [S11, S12, unofficial].

## How it works
**Inputs:**
*   `volume`: A 3D scalar field containing density or opacity values.
*   `gradient_volume`: An optional 3D vector field containing pre-computed gradients of the scalar field [S2, unofficial].
*   `ray_origin` ($ro$): The camera position.
*   `ray_direction` ($rd$): The normalized direction of the viewing ray.
*   `light_position` ($L_{pos}$): The 3D position of the light source.
*   `light_color` ($C_{light}$): The RGB color/intensity of the light.
*   `ambient_color` ($C_{amb}$): The RGB color of the ambient light.
*   `material_params`: Coefficients for ambient ($k_a$), diffuse ($k_d$), specular ($k_s$), and shininess ($n$ or $\alpha$) [S5, S11, unofficial].

**Outputs:**
*   `final_color`: The RGB color of the pixel.

**Data Structures:**
*   The volume is stored as a 3D texture or a linear array of floats. [G]
*   Gradients can be stored as a separate 3D texture of `vec3` or computed via finite differences during raymarching [S15, unofficial].

**Steps:**

1.  **Raymarching:** Iterate along the ray from `ray_origin` in `ray_direction`. [S2, unofficial] Sample the volume at the current position $p$ [S2, unofficial].
2.  **Surface Detection:** Determine if a "surface" exists. [S2, unofficial] This is typically the first voxel where the value exceeds a threshold, or the point of maximum opacity/density along the ray [S2, unofficial]. Let this point be $p_{hit}$. If no surface is found, return black (shadow factor 0) [S2, unofficial].
3.  **Normal Estimation:** Compute the surface normal $\mathbf{N}$ at $p_{hit}$ by estimating the gradient of the scalar field $\nabla f$ at $p_{hit}$ [S2, S9, S11, unofficial].
    *   If a `gradient_volume` is available, compute the gradient $\Delta f$ from the annotation gradient volume at the current coordinates, then normalize: $\mathbf{N} = \Delta f / \|\Delta f\|$ [S2, unofficial].
    *   Otherwise, compute via central finite differences using the scalar field $f$:
        $$ \mathbf{N}_{raw} = \begin{pmatrix} f(p_{hit} + \epsilon \mathbf{x}) - f(p_{hit} - \epsilon \mathbf{x}) \\ f(p_{hit} + \epsilon \mathbf{y}) - f(p_{hit} - \epsilon \mathbf{y}) \\ f(p_{hit} + \epsilon \mathbf{z}) - f(p_{hit} - \epsilon \mathbf{z}) \end{pmatrix} $$
        where $\epsilon$ is a small constant [S7, S15, unofficial].
    *   Normalize the normal: $\mathbf{N} = \frac{\mathbf{N}_{raw}}{\|\mathbf{N}_{raw}\|}$ [S5, S6, unofficial].
4.  **Vector Calculation:**
    *   Light direction: $\mathbf{L} = \text{normalize}(L_{pos} - p_{hit})$ [S7, S11, unofficial].
    *   View direction: $\mathbf{V} = \text{normalize}(ro - p_{hit})$ [S7, S11, unofficial].
    *   Reflection vector: $\mathbf{R} = \text{reflect}(-\mathbf{L}, \mathbf{N}) = 2(\mathbf{N} \cdot \mathbf{L})\mathbf{N} - \mathbf{L}$, then normalized [S5, S11, unofficial].
5.  **Lighting Calculation:** Compute the three components [S11, unofficial]:
    *   **Ambient:** $C_{ambient} = k_a \cdot C_{amb}$ [S11, unofficial]. Typical $k_a$ is 0.2, $C_{amb}$ is gray (0.5, 0.5, 0.5) [S11, unofficial].
    *   **Diffuse:** Calculate dot product $dot_{LN} = \mathbf{L} \cdot \mathbf{N}$. If $dot_{LN} < 0$, the point faces away from the light; diffuse contribution is 0 [S7, unofficial]. Otherwise, $C_{diffuse} = k_d \cdot C_{light} \cdot dot_{LN}$ [S11, unofficial].
    *   **Specular:** Calculate dot product $dot_{RV} = \mathbf{R} \cdot \mathbf{V}$. If $dot_{RV} < 0$, the reflection is away from the viewer; specular contribution is 0 [S7, unofficial]. Otherwise, $C_{specular} = k_s \cdot C_{light} \cdot dot_{RV}^n$ [S11, unofficial]. Here $n$ is the shininess exponent [S5, unofficial].
6.  **Composition:** Sum the components: $C_{final} = C_{ambient} + C_{diffuse} + C_{specular}$ [S11, unofficial].
7.  **Gamma Correction:** Apply gamma correction to the final color, typically $C_{out} = C_{final}^{(1/2.2)}$ [S8, S11, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simplified_phong_lighting(volume_sampler, gradient_sampler, ray_origin, ray_direction, 
                              light_pos, light_color, ambient_color, 
                              k_a, k_d, k_s, shininess, max_steps=255, step_size=0.05):
    """
    Renders a single ray using the Simplified Phong Lighting Model.
    
    Args:
        volume_sampler: Function returning scalar value at a 3D position (texture lookup).
        gradient_sampler: Function returning vec3 gradient at a 3D position (optional).
        ray_origin: vec3, camera position.
        ray_direction: vec3, normalized ray direction.
        light_pos: vec3, position of the light source.
        light_color: vec3, color/intensity of the light.
        ambient_color: vec3, color of the ambient light.
        k_a: float, ambient reflection coefficient.
        k_d: float, diffuse reflection coefficient.
        k_s: float, specular reflection coefficient.
        shininess: float, specular exponent (n).
        max_steps: int, maximum number of raymarching iterations.
        step_size: float, distance to advance per iteration.
        
    Returns:
        vec3, the final RGB color.
    """
    
    # 1. Raymarching to find surface
    current_pos = ray_origin
    hit_point = None
    
    for _ in range(max_steps):
        val = volume_sampler(current_pos)
        if val > 0.0:  # Threshold for surface detection
            hit_point = current_pos
            break
        current_pos += ray_direction * step_size
        
    if hit_point is None:
        return vec3(0.0, 0.0, 0.0)  # No surface found, return black [S2, unofficial]

    # 2. Estimate Normal
    if gradient_sampler is not None:
        N_raw = gradient_sampler(hit_point)
    else:
        eps = 0.001
        fx = volume_sampler(hit_point + vec3(eps, 0, 0)) - volume_sampler(hit_point - vec3(eps, 0, 0))
        fy = volume_sampler(hit_point + vec3(0, eps, 0)) - volume_sampler(hit_point - vec3(0, eps, 0))
        fz = volume_sampler(hit_point + vec3(0, 0, eps)) - volume_sampler(hit_point - vec3(0, 0, eps))
        N_raw = vec3(fx, fy, fz)
        
    N = normalize(N_raw)  # Normalize normal [S5, S6, unofficial]
    
    # 3. Calculate Vectors
    L = normalize(light_pos - hit_point)
    V = normalize(ray_origin - hit_point)
    R = normalize(2.0 * dot(N, L) * N - L)  # Reflection vector [S5, S11, unofficial]
    
    # 4. Lighting Components
    ambient = k_a * ambient_color  # Ambient [S11, unofficial]
    
    dot_LN = dot(L, N)
    if dot_LN < 0.0:
        diffuse = vec3(0.0)
        specular = vec3(0.0)
    else:
        diffuse = k_d * light_color * dot_LN  # Diffuse [S11, unofficial]
        dot_RV = dot(R, V)
        if dot_RV < 0.0:
            specular = vec3(0.0)
        else:
            specular = k_s * light_color * pow(clamp(dot_RV, 0.0, 1.0), shininess)  # Specular [S11, unofficial]
            
    # 5. Combine
    final_color = ambient + diffuse + specular
    
    # 6. Gamma Correction [S8, S11, unofficial]
    final_color = pow(final_color, vec3(1.0 / 2.2))
    
    return final_color
```

**Parameters with Typical Values:**
*   $k_a$ (Ambient coefficient): 0.2 [S11, unofficial].
*   $k_d$ (Diffuse coefficient): 0.7 [S11, unofficial].
*   $k_s$ (Specular coefficient): 1.0 [S11, unofficial].
*   $n$ (Shininess): 10.0 [S11, unofficial] or 60.0 [S8, unofficial]. Higher values produce sharper highlights [S5, unofficial].
*   Ambient Light Color: Often gray (0.5, 0.5, 0.5) [S11, unofficial].
*   Light Color: Often white (1.0, 1.0, 1.0) or slightly tinted (0.8, 0.8, 0.8) [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Shadowing:** The simplified model typically ignores self-shadowing (occlusion) because computing shadow rays for every volume sample is expensive and often unnecessary for volume visualization [S1, S8, unofficial].
*   **Precision:** Dot products should be clamped to [0, 1] before raising to the power of shininess to avoid numerical artifacts from slight negative values due to floating-point error [S5, S8, unofficial].
*   **Gradient Noise:** The quality of the shading is heavily dependent on the accuracy of the gradient estimation; noisy data leads to noisy lighting [S1, S15, unofficial].

## Subtopics

### [Specular Reflections via Polynomial Expansion](1172-specular-reflections-via-polynomial-expansion.md)
Extends the Fourier Projection-Slice technique to handle specular reflections by expanding the Phong specular term into a polynomial for analytical evaluation in the frequency domain.

### [Phong Shading Model for Volume Data](1353-phong-shading-model-for-volume-data.md)
A local illumination technique that explicitly computes reflection vectors based on the data gradient to simulate surface-like illumination, serving as a direct application of the simplified model to volume data.

### [Phong Shading](1853-phong-shading.md)
The general surface shading model that calculates ambient, diffuse, and specular components using the reflection vector, which the simplified model adapts for volumes.

### [Blinn-Phong Shading Model](2239-blinn-phong-shading-model.md)
Uses the half-vector for specular calculation instead of the reflection vector, offering a computationally cheaper and often visually smoother alternative.

### [Blinn-Phong Lighting with Depth Cueing](2448-blinn-phong-lighting-with-depth-cueing.md)
Integrates Blinn-Phong lighting directly into the volume compositing loop with depth-based color modulation to enhance depth perception.

### [Non-Lambertian Rendering of Spherical Harmonics](4373-non-lambertian-rendering-of-spherical-harmonics.md)
Approximates the Phong shading model using Spherical Harmonic lighting representations, replacing explicit light summation with SH domain operations.

### [Phong Reflection Model](22228-phong-reflection-model.md)
The foundational reflection model describing ambient, diffuse, and specular components, which the simplified model implements for volumetric gradients.

### Final Illumination and Texture Mapping
This variant integrates the Simplified Phong Lighting Model with texture mapping and advanced normal reconstruction [S14, unofficial]. It utilizes built-in trilinear texture interpolation to smoothly reconstruct normal vectors from attribute maps, ensuring continuous per-fragment normals for accurate Phong shading [S14, unofficial]. It further extends the model by implementing reflection and refraction using cube mapping, leveraging these continuous normals to compute final fragment colors by summing lighting, texture, reflectance, and refraction contributions [S14, unofficial].

### Phong Lighting Model
A specific implementation for medical imagery calculates the normal estimation $n(x, y, z)$ using central differences of opacity values $op(x, y, z)$ [S15, unofficial]. The formula is:
$$ n(x, y, z) = \frac{1}{2} \begin{pmatrix} op(x + 1, y, z) - op(x - 1, y, z) \\ op(x, y + 1, z) - op(x, y - 1, z) \\ op(x, y, z + 1) - op(x, y, z - 1) \end{pmatrix} $$
This normal is then used in the standard Phong lighting calculation to provide a more convincing volumetric appearance [S15, unofficial].

### Blinn-Phong Specular Highlight for Volumes
A variant applied at the first surface intersection found during raymarching [S16, unofficial]. It calculates the light direction $\mathbf{L}$ and view direction $\mathbf{V}$, then computes the halfway vector $\mathbf{H} = \text{normalize}(\mathbf{L} + \mathbf{V})$ [S16, unofficial]. The specular intensity is computed as $\max(0, \mathbf{H} \cdot \mathbf{N})^{\text{shininess}}$, with a hardcoded shininess of 9.0 [S16, unofficial].

### Cartoon Rendering (Decaudin)
A stylized variant that removes the diffuse reflection term from the Phong lighting model but retains specular highlights to convey surface type information [S17]. It makes extensive use of G-Buffers to achieve this non-photorealistic effect [S17].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of samples along the ray. [G]
*   The lighting calculation itself is $O(1)$ per sample, but only performed at the surface hit point in the simplified model. [G]
*   The primary cost is the raymarching loop and gradient estimation. [G]
*   **Performance:** Very fast for interactive rendering because it avoids complex light transport calculations like shadow rays or global illumination [S1, S8, unofficial].
*   **Strengths:** Provides strong shape cues and 3D perception for volume data. Simple to implement and efficient. Works well with scalar fields where a "surface" can be defined by a threshold or maximum intensity [S3, S6, unofficial].
*   **Limitations:** Does not account for self-shadowing or inter-reflection within the volume. The quality of the shading is heavily dependent on the accuracy of the gradient estimation; noisy data leads to noisy lighting [S1, S15, unofficial].
*   **When to use:** When real-time performance is required and the volume data has well-defined boundaries or high-contrast features. [G]
*   **When not to use:** For highly translucent or scattering media where light transport is complex. [G]

## Background
The Simplified Phong Lighting Model is a local illumination technique applied during Direct Volume Rendering (DVR) to provide three-dimensional shape cues [S3, S4, unofficial]. The simplification lies in applying the lighting model only at the first significant surface intersection or along the raymarched path, rather than integrating it through the entire volume [S2, S6, unofficial]. It is widely used in medical imaging and scientific visualization to enhance the perception of depth and structure in scalar fields [S15, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] rhnfzl/raycasting-volume-rendering, https://github.com/rhnfzl/raycasting-volume-rendering, fetched 2026-10-26 (unofficial)
[S3] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
[S4] AustinGoodman/non-linear-sphere-tracing, https://github.com/AustinGoodman/non-linear-sphere-tracing, fetched 2026-10-26 (unofficial)
[S5] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
[S6] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S7] Adam-Gleave/sdf-terrain, https://github.com/Adam-Gleave/sdf-terrain, fetched 2026-10-26 (unofficial)
[S8] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S9] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S10] HeartofTheForce/Isosurface, https://github.com/HeartofTheForce/Isosurface, fetched 2026-10-26 (unofficial)
[S11] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S12] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S13] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
[S14] Single-Pass High-Quality Splatting, http://nbn-resolving.de/urn:nbn:de:bsz:352-opus-22395, fetched 2026-10-26 (unofficial)
[S15] GPU-Based Volume Rendering for Medical Imagery, https://scholarly.org/pdf/display/gpu-based-volume-rendering-for-medical-imagery, fetched 2026-10-28 (unofficial)
[S16] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
[S17] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
