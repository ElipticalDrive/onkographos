# 3D Gaussian Splatting via Instancing
Also called: Instanced 3D Gaussian Splatting

## Overview
This method renders sorted 2D Gaussians by submitting instanced quads to the standard hardware vertex/fragment pipeline, avoiding the memory overhead of tile-based rasterization [S1, unofficial]. It solves the problem of efficiently projecting these Gaussians onto the screen by dynamically sizing quads based on opacity cutoffs and evaluating the Gaussian decay function in the fragment shader [S1, S2, unofficial]. It sets itself apart from sibling instancing methods by computing the Gaussian function analytically in the fragment shader rather than relying on pre-baked textures or stochastic noise modulation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of $N$ Gaussians, each defined by a center position, peak opacity $\sigma$, color, and variance parameters [S1, S2, unofficial].
*   **Output:** A rendered 2D image or a 3D volume texture containing the accumulated Gaussian contributions [S1, S2, unofficial].

**Data Structures:**
*   **Volume (for 3D texture output):**
    *   `FboHandle`: `GLuint`, the Framebuffer Object handle [S2, unofficial].
    *   `TextureHandle`: `GLuint`, the 3D Texture handle [S2, unofficial].
*   **3D Texture Layout:**
    *   Format: `GL_RGB16F`
    *   Type: `GL_RGB`
    *   Data Type: `GL_HALF_FLOAT`
    *   Wrap Modes: `GL_CLAMP_TO_EDGE` for S, T, and R axes [S2, unofficial].

**Numbered Steps:**

1.  **Pre-processing (Culling):** Iterate through all Gaussians and discard any with peak opacity $\sigma < 1/255$ [S1, unofficial]. This threshold corresponds to the minimum quantization level for 8-bit display [S1, unofficial].
2.  **Volume Setup (Optional, for 3D texture output):** Generate a Framebuffer Object (FBO) and a 3D texture with dimensions $W \times H \times D$ [S2, unofficial]. Bind the 3D texture to the FBO's `GL_COLOR_ATTACHMENT0` using `glFramebufferTexture` [S2, unofficial]. Set texture parameters: `GL_TEXTURE_WRAP_S/T/R` to `GL_CLAMP_TO_EDGE`, `GL_TEXTURE_MIN/MAG_FILTER` to `GL_LINEAR` [S2, unofficial].
3.  **Instanced Draw Call:** Submit a single draw call for all $N$ Gaussians using instanced rendering [S1, S2, unofficial]. The geometry consists of a single quad (two triangles) per instance [S1, unofficial].
4.  **Vertex Shader Processing:** For each instance, compute the cutoff radius $r$ to determine the quad's screen-space size: $r = \sqrt{\ln(255 \cdot \sigma)}$ [S1, unofficial]. Scale the quad vertices by $r$ to tightly bound the significant contribution area [S1, unofficial]. Pass the scaled local coordinates and the instance ID to the next stage [S1, S2, unofficial].
5.  **Geometry Shader Processing (Optional, for 3D texture layering):** If rendering to a 3D texture, set `gl_Layer` to the instance ID to direct output to the correct slice [S2, unofficial]. Map the instance ID to the Z-coordinate in the 3D texture space: $gPosition.z = 1.0 - 2.0 \cdot vInstance[0] \cdot InverseSize$ [S2, unofficial]. Pass through the XY positions from the vertex shader [S2, unofficial].
6.  **Rasterization and Interpolation:** The hardware interpolates the local coordinates across the quad [S1, unofficial]. For a fragment with barycentric coordinates $(\alpha, \beta, \gamma)$ within a triangle defined by vertices $(v_0, v_1, v_2)$, the interpolated local coordinate $p$ is: $p = \alpha v_0 + \beta v_1 + \gamma v_2$ [S1, unofficial].
7.  **Fragment Shader Processing:** Compute the squared distance from the center: $r^2 = \text{dot}(p, p)$ [S1, S2, unofficial]. Compute the Gaussian contribution: $\text{FragColor} = \text{Color} \cdot \text{NormalizationConstant} \cdot e^{r^2 \cdot \text{InverseVariance}}$ [S2, unofficial]. Accumulate the result into the render target using standard hardware blending [G].

**Formulas:**
*   $r = \sqrt{\ln(255 \cdot \sigma)}$: Cutoff radius for quad scaling, where $\sigma$ is peak opacity [S1, unofficial].
*   $p = \alpha v_0 + \beta v_1 + \gamma v_2$: Interpolated local coordinate for a fragment, where $(\alpha, \beta, \gamma)$ are barycentric coordinates and $(v_0, v_1, v_2)$ are triangle vertices [S1, unofficial].
*   $r^2 = \text{dot}(p, p)$: Squared distance from the Gaussian center [S1, S2, unofficial].
*   $\text{FragColor} = \text{Color} \cdot \text{NormalizationConstant} \cdot e^{r^2 \cdot \text{InverseVariance}}$: Final fragment color, where `InverseVariance` is a negative scalar controlling spread and `NormalizationConstant` scales intensity [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_cutoff_radius(sigma):
    if sigma < 1.0 / 255.0:
        return None
    return math.sqrt(math.log(255.0 * sigma))

def vertex_stage(instance_id, sigma, quad_vertices):
    r = compute_cutoff_radius(sigma)
    if r is None:
        return None
    scaled_vertices = [(v[0] * r, v[1] * r) for v in quad_vertices]
    return {'local_coords': scaled_vertices, 'instance_id': instance_id}

def geometry_stage(vertices, instance_id, inverse_size):
    z = 1.0 - 2.0 * instance_id * inverse_size
    output = []
    for v in vertices:
        output.append((v[0], v[1], z))
    return output

def fragment_stage(interpolated_p, color, inverse_variance, normalization_constant):
    r2 = interpolated_p[0]**2 + interpolated_p[1]**2
    return color * normalization_constant * math.exp(r2 * inverse_variance)
```

**Parameters:**
*   `InverseSize`: Scales the instance ID to the texture depth for Z-coordinate mapping [S2, unofficial].
*   `InverseVariance`: Negative scalar controlling the Gaussian spread in the fragment shader [S2, unofficial].
*   `NormalizationConstant`: Scales the output intensity to match the target format [G].

**Edge Cases and Pitfalls:**
*   **Culling:** Gaussians with $\sigma < 1/255$ must be culled to avoid rendering negligible contributions [S1, unofficial].
*   **Boundary Conditions:** `GL_CLAMP_TO_EDGE` wrap mode prevents texture wrapping at the 3D volume boundaries [S2, unofficial].
*   **Exponent Decay:** `InverseVariance` must be negative to ensure exponential decay; a positive value causes divergence [G].

## Subtopics

### [Flowline Extrusion](1621-flowline-extrusion.md)
Flowline Extrusion is a technique to extrude a path of positions into a velocity field by looping over positions, computing velocity vectors, and splatting them using instanced rendering. It converts discrete path points into a continuous volumetric representation of flow, building on [3D Gaussian Splatting via Instancing](1586-3d-gaussian-splatting-via-instancing.md) [G].

### [Volumetric Spot Noise Rendering](2360-volumetric-spot-noise-rendering.md)
Volumetric Spot Noise Rendering is an interactive method for synthesizing procedural 3D shell textures (volumetric surface details like hair, grass, or fur) by projecting random impulse distributions onto arbitrary surfaces and rendering them as sums of anisotropic Gaussian kernels. It solves the problem of efficiently rendering millions of semi-transparent, oriented primitives without the performance penalty of per-frame depth sorting or the aliasing artifacts of simple geometry instancing. It sets itself apart from its parent [3D Gaussian Splatting via Instancing](1586-3d-gaussian-splatting-via-instancing.md) by using a hybrid pipeline that combines geometry instancing for depth/opacity with EWA splatting and Order Independent Transparency (OIT) for color, specifically addressing the "popping" and "halo" artifacts common in pure OIT or sorting-based approaches.

## Operating characteristics
*   **Time Complexity:** Linear in the number of Gaussians $N$, $O(N)$, as each Gaussian is processed in a single instanced draw call [S1, unofficial].
*   **Memory Complexity:** $O(N/WG)$ auxiliary storage, where $WG$ is the workgroup size, avoiding the heavy memory traffic of tile-based rasterizers [S1, unofficial].
*   **Performance:** Avoids the overhead of tile-based rasterizers, which build and sort large buffers of tile-splat pairs [S1, unofficial]. This makes it more scalable on heterogeneous devices like laptops and mobile phones with limited bandwidth [S1, unofficial].
*   **Strengths:** Efficient on standard hardware pipelines, scalable on web environments (WebGPU), avoids spin waiting across heterogeneous GPU schedulers [S1, unofficial].
*   **Limitations:** Requires careful culling of low-opacity Gaussians [S1, unofficial]. Relies on standard blending for accumulation, which may require careful ordering for correct transparency [G].

## Background
Originating from techniques for efficient Gaussian splatting in web browsers, this method was developed to enable cross-device efficient rendering using WebGPU [S1, unofficial]. It builds on the principles of volumetric splatting, adapting them for instanced rendering pipelines [S2, unofficial]. It is used in applications like WebSplatter for rendering Gaussian splatting scenes from PLY files [S1, unofficial].

## Sources
[S1] WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU, https://doi.org/10.48550/arxiv.2602.03207, fetched 2026-10-26 (unofficial)
[S2] Volumetric Splatting at The Little Grasshopper, https://prideout.net/blog/old/blog/index.html%40p%3D60.html, fetched 2026-10-28 (unofficial)
