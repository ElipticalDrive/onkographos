# Cloud Fragment Shader (3D Noise Volume Rendering)

Also called: Procedural Clouds via 3D Noise

## Overview
The Cloud Fragment Shader is a GPU-based technique for rendering volumetric clouds on a dome geometry by sampling a 3D noise volume texture [S1, unofficial]. It computes density and color blending within the fragment shader to produce dynamic, drifting cloud formations [S1, unofficial]. It differs from its parent [Procedural Noise Functions](1799-procedural-noise-functions.md) by operating on pre-computed 3D texture lookups rather than evaluating analytical noise functions per-fragment [S1, unofficial], and from its sibling [Alpha-Blended Cloud Rendering with Occlusion](20773-alpha-blended-cloud-rendering-with-occlusion.md) by lacking depth-aware occlusion mixing and multi-layer instancing, relying instead on simple alpha blending with the background sky [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `ModelPosition` (varying `vec3`): Scaled vertex position passed from the vertex shader [S1, unofficial].
    *   `Noise` (uniform `sampler3D`): 3D texture containing procedural noise data [S1, unofficial].
    *   `Offset` (uniform `vec3`): Dynamic offset for cloud drift and formation [S1, unofficial].
    *   `Cutoff` (uniform `float`): Threshold for cloud coverage [S1, unofficial].
    *   `Exponent` (uniform `float`): Controls dynamic range and edge sharpness [S1, unofficial].
    *   `CloudColor` (uniform `vec3`): RGB color of the cloud volume [S1, unofficial].
    *   `Bias` (uniform `float`): Intensity multiplier [S1, unofficial].
    *   `gl_Color.a` (built-in varying): Vertex alpha value [S1, unofficial].
*   **Output:**
    *   `gl_FragColor` (built-in output): Final fragment color with alpha [S1, unofficial].

**Data Structures:**
*   **3D Noise Texture:** A 3D texture where the alpha channel (`a`) stores the noise value [S1, unofficial].
*   **Uniforms:** Standard OpenGL uniform variables defined in the shader source [S1, unofficial].

**Steps:**
1.  **Receive Position:** The fragment shader receives the `ModelPosition` varying from the vertex shader, which is already scaled by the `Scale` uniform to match the noise texture dimensions [S1, unofficial].
2.  **Sample Noise:** Sample the 3D noise texture using coordinates `ModelPosition + Offset` and extract the alpha channel value [S1, unofficial].
3.  **Clamp Noise:** Apply a cutoff threshold. If the sampled noise is below `Cutoff`, set it to 0.0. Otherwise, subtract `Cutoff` to shift the range [S1, unofficial].
4.  **Exponentiate and Bias:** Apply exponential mapping to control density falloff and edge sharpness, then multiply by `Bias` [S1, unofficial].
5.  **Compute Final Color:** Combine `CloudColor` with the processed noise alpha and the vertex alpha (`gl_Color.a`) [S1, unofficial].
6.  **Output:** Write the result to `gl_FragColor` [S1, unofficial].

**Formulas:**
After clamping, the noise value is transformed as:
$$ n_{out} = B \times (1.0 - E^{n_{clamp}}) $$
where $n_{clamp} = \max(0.0, n_{sampled} - C)$, $B$ is `Bias`, $E$ is `Exponent`, and $C$ is `Cutoff` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cloud_fragment_shader(model_position, offset, cutoff, exponent, bias, cloud_color, vertex_alpha, sample_noise):
    """
    Translates the Cloud Fragment Shader GLSL logic to Python-like pseudocode.
    """
    # Sample 3D noise texture alpha channel at scaled position + offset
    n_sampled = sample_noise(model_position[0] + offset[0],
                             model_position[1] + offset[1],
                             model_position[2] + offset[2])
    # Clamp noise at cutoff threshold
    if n_sampled < cutoff:
        n_clamp = 0.0
    else:
        n_clamp = n_sampled - cutoff
    # Exponential density mapping and biasing
    n_out = bias * (1.0 - exponent ** n_clamp)
    # Combine with cloud color and vertex alpha
    final_color = [cloud_color[0], cloud_color[1], cloud_color[2], n_out * vertex_alpha]
    return final_color
```

**Parameters:**
*   `Scale` (uniform float): Scales the incoming vertex position relative to the noise texture size. Allows finer control of cloud size [S1, unofficial].
*   `Offset` (uniform vec3): Adds a per-frame offset to texture coordinates. The x-component simulates cloud drift, and the y-component controls formation [S1, unofficial].
*   `Cutoff` (uniform float): Threshold percentage for cloud coverage. Values below this are clamped to zero alpha [S1, unofficial].
*   `Exponent` (uniform float): Controls the dynamic range of the noise after clamping. Higher values sharpen edges and reduce density [S1, unofficial].
*   `CloudColor` (uniform vec3): RGB color of the cloud volume [S1, unofficial].
*   `Bias` (uniform float): Multiplier applied after exponentiation to adjust the final alpha/color intensity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Vertex Alpha Ignored:** The fixed-function `gl_FrontColor` is ignored when shaders are enabled. The vertex alpha must be preserved via `gl_Color.a` and explicitly multiplied with the computed noise alpha in the final output [S1, unofficial].
*   **Blending:** The final cloud color is blended with the background sky using `SRC_ALPHA` and `ONE_MINUS_SRC_ALPHA` factors [S1, unofficial].

## Subtopics

### [Alpha-Blended Cloud Rendering with Occlusion](20773-alpha-blended-cloud-rendering-with-occlusion.md)
A fragment-based cloud rendering technique that uses 3D noise sampling with alpha clipping to define volume boundaries, combined with a multi-term lighting model (diffuse, subsurface scattering approximation, view brightening, and shadows) for surface shading. It differs from its parent [Cloud Fragment Shader (3D Noise Volume Rendering)](16861-cloud-fragment-shader-3d-noise-volume-rendering.md) by replacing simple background blending with a depth-aware occlusion mixing system that allows clouds to interact with opaque scene geometry, and by using instanced rendering to stack multiple cloud layers with varying density thresholds.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Simple implementation, dynamic cloud movement via offset uniforms, and low CPU overhead [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Suitable for simple sky dome cloud rendering where performance is critical and complex volumetric interactions are not required [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The Cloud Fragment Shader was implemented in the OpenSceneGraph (OSG) library for the `CloudDome` class to render volumetric clouds on a dome geometry [S1, unofficial]. It utilizes GLSL (OpenGL Shading Language) and requires specific extensions (`GL_ARB_fragment_shader`, `GL_ARB_vertex_shader`, `GL_ARB_shader_objects`, `GL_ARB_shading_language_100`) to be supported [S1, unofficial]. The technique was described by George Tarantilis in a thesis on simulating clouds with procedural texturing techniques using the GPU [S1, unofficial].

## Sources
[S1] DTIC ADA427539: Simulating Clouds with Procedural Texturing Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
