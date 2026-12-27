# Gradient Shading

Also called: CT Viewer Volume Render, Phong Illumination with Gradient Lighting, Ray Casting with Gradient Shading, Volume Rendering with Gradient Shading, vzTMGradientShader

## Overview
Gradient Shading is a direct volume ray casting technique that enhances classified volume rendering by applying Phong illumination models using per-voxel gradient information [S1, unofficial][S2]. It solves the problem of flat, unlit appearance in volume visualization by computing diffuse and specular lighting contributions based on surface normals derived from the scalar field's spatial derivatives [S2]. Unlike its sibling [Classified Volume Rendering](3590-classified-volume-rendering.md), which maps voxel values directly to color/opacity without geometric lighting cues, Gradient Shading introduces depth and shape perception through simulated light interaction [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume texture (scalar field), a lookup table (transfer function), lighting parameters (ambient, diffuse, specular, shininess, light source position), and an optional pre-computed gradient texture [S1, unofficial][S2]. On GPU systems supporting `ARB_fragment_program`, the gradient texture is optional as the shader computes it internally; on non-GPU systems, the application must compute and supply it [S2].
*   **Output:** A 2D image with color and opacity values modulated by Phong lighting [S2].

**Data Structures:**
*   **Volume Texture:** Standard 3D texture storing scalar voxel values [S2].
*   **Gradient Texture:** 3D texture storing RGB vectors. Each voxel's RGB values represent the $(a, b, c)$ coefficients of the gradient $\nabla f = (a, b, c)$ at that position [S2].
*   **Lookup Table:** Maps scalar values to RGBA color/opacity [S2].

**Parameters:**
*   `isGradient`: Boolean flag enabling/disabling gradient shading [S1, unofficial].
*   `isGradientInterpolation`: Boolean flag enabling/disabling gradient interpolation [S1, unofficial].
*   `gradient`: The gradient volume texture (`vzParameterVolumeTexture`) [S2].
*   `lightSourceX`: Integer position of the light source along the X axis [S1, unofficial].
*   `ambient`, `diffuse`, `specular`: `vzParameterVec3f` color vectors [S2].
*   `shininess`: `vzParameterVec3f` (used as a scalar exponent in practice) [S2].

**Steps:**
1.  **Gradient Computation:** If `gradient` is not specified and the system supports `ARB_fragment_program`, compute gradients internally using central differencing [S2]. Otherwise, the application must compute the gradient texture and attach it to the shape's appearance [S2].
2.  **Ray Casting Loop:** For each pixel $(x, y)$, cast a ray through the volume [S1, unofficial].
3.  **Voxel Sampling & Lighting:** For each step along the ray, sample the scalar value $v$. If `isGradient` is true, compute the surface normal $\mathbf{n}$ from the gradient $\mathbf{g}$ (normalized) [S1, unofficial][S2]. Compute the diffuse component $L_d$ using the Phong model [S2]. On GPU systems, compute the specular component $L_s$ if supported; on non-GPU systems (no `ARB_fragment_program`), specular and shininess parameters have no effect [S2]. On systems lacking `ARB_fragment_program` or `ATI_fragment_shader`, shading uses destination alpha to compute gradient lighting, requiring `ARB_imaging` extensions and `VZ_INTENSITYn` internal format for the gradient texture [S2].
4.  **Accumulation:** Map $v$ to color $\mathbf{c}$ and opacity $\alpha$ using the lookup table [S1, unofficial][S2]. Modulate $\mathbf{c}$ by the lighting factor $L$ [S1, unofficial][S2]. Accumulate color and opacity using front-to-back compositing [S1, unofficial]. Special case: In some implementations (e.g., CT Viewer), if a voxel exceeds a threshold (e.g., bone) and `isGradient` is true, compute lighting and potentially terminate the ray or mark a hit [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_gradient_shading(volume, gradient_texture, lookup_table, origin, direction, step, volume_dims, params, light_dir):
    width, height, depth = volume_dims
    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            alpha_accum = 1.0
            color_accum = (0.0, 0.0, 0.0)
            
            for k in range(depth):
                pos = (origin[0] + direction[0] * k * step,
                       origin[1] + direction[1] * k * step,
                       origin[2] + direction[2] * k * step)
                vx, vy, vz = int(pos[0]), int(pos[1]), int(pos[2])
                
                if not (0 <= vx < width and 0 <= vy < height and 0 <= vz < depth):
                    continue
                    
                voxel_val = volume.get(vx, vy, vz)
                
                lighting_factor = 1.0
                if params.isGradient:
                    if gradient_texture is not None:
                        grad = gradient_texture.get(vx, vy, vz)
                    else:
                        grad = compute_central_difference(volume, vx, vy, vz, width, height, depth)
                    
                    normal = normalize(grad)
                    diffuse_light = max(0.0, dot(normal, light_dir)) * params.diffuse
                    specular_light = 0.0
                    if params.specular is not None:
                        view_dir = normalize((0, 0, -1))
                        reflection = reflect(light_dir, normal)
                        specular_light = pow(max(0.0, dot(reflection, view_dir)), params.shininess) * params.specular
                    lighting_factor = params.ambient + diffuse_light + specular_light
                
                rgba = lookup_table.map(voxel_val)
                color = (rgba.r * lighting_factor, rgba.g * lighting_factor, rgba.b * lighting_factor)
                alpha = rgba.a
                
                alpha_accum *= (1.0 - alpha)
                color_accum = (
                    color_accum[0] + color[0] * alpha * alpha_accum,
                    color_accum[1] + color[1] * alpha * alpha_accum,
                    color_accum[2] + color[2] * alpha * alpha_accum
                )
                
                if alpha_accum < 0.01:
                    break
                
            image[y][x] = list(color_accum) + [1.0 - alpha_accum]
    return image

def compute_central_difference(volume, x, y, z, width, height, depth):
    dx = volume.get(min(x + 1, width - 1), y, z) - volume.get(max(x - 1, 0), y, z)
    dy = volume.get(x, min(y + 1, height - 1), z) - volume.get(x, max(y - 1, 0), z)
    dz = volume.get(x, y, min(z + 1, depth - 1)) - volume.get(x, y, max(z - 1, 0))
    return (dx, dy, dz)
```

**Edge Cases and Pitfalls:**
*   **Non-GPU Systems:** If `ARB_fragment_program` is unsupported, specular lighting is disabled [S2]. If `ATI_fragment_shader` is also unsupported, the system falls back to destination alpha-based lighting, requiring specific internal texture formats (`VZ_INTENSITYn`) and `ARB_imaging` extensions [S2].
*   **Memory Usage:** Using a separate gradient texture increases texture memory usage by a factor of two to four times the size of the original volume texture [S2].
*   **Bricking Artifacts:** Using a separate gradient texture avoids bricking artifacts associated with tangent space shading [S2].

## Subtopics

### Shader-based Volume Rendering with 1D Transfer Function
A shader-based technique using a 1D transfer function ('TransferFn1D') to map scalar values to color and alpha, rendered via a volume slicer or bounding box [S3, unofficial]. It uses an `IsoValue` float parameter for isosurface extraction or thresholding and a `ScaleFactor` (`D3DXVECTOR4`) to normalize coordinates or adjust sampling rates [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \times H \times D)$, where $W, H$ are image dimensions and $D$ is the ray depth [S1, unofficial].
*   **Memory Complexity:** Increases texture memory usage by a factor of two to four times the size of the original volume texture [S2].
*   **Performance:** GPU-based systems with `ARB_fragment_program` support the shader implementation and can compute gradients internally [S2]. Non-GPU systems lack specular effects [S2].
*   **Strengths:** Provides realistic lighting and depth cues; avoids bricking artifacts [S2].
*   **Limitations:** High memory consumption due to gradient texture; dependent on hardware extensions for full feature set [S2].
*   **When to Use:** When visual clarity and shape perception are critical and memory is sufficient [S2].
*   **When Not to Use:** When memory is constrained or hardware lacks required OpenGL extensions [S2].

## Background
Gradient Shading was introduced as part of the SGI OpenGL Volumizer toolkit, specifically the `vzTMGradientShader` [S2]. It implements the Phong illumination model for volumetric data, leveraging per-voxel gradients for accurate lighting [S2]. The technique is documented in the SGI manual "Chapter 4. Texture Mapping Render Action" [S2]. Implementation details for CT scan visualization are available in open-source repositories [S1, unofficial].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S3] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)
