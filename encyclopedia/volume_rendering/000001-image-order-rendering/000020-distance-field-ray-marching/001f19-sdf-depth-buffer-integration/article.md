# SDF Depth Buffer Integration

Also called: Depth Writing with Hit Detection, Raymarching with Depth Buffer Output, Sphere Tracing for Depth Output, Sphere Tracing with Depth Buffer Output

## Overview
SDF Depth Buffer Integration is a technique that explicitly writes the computed surface hit point's depth to the depth buffer (`SV_Depth`) during sphere tracing, ensuring that ray-marched Signed Distance Field (SDF) geometry correctly participates in depth testing and occludes other rasterized geometry [S1, unofficial][S2, unofficial][S3, unofficial]. Without this integration, the GPU's depth buffer records the depth of the proxy mesh face (e.g., a cube) used to invoke the fragment shader, rather than the actual ray-marched surface, leading to incorrect occlusion where rasterized objects behind the SDF surface appear in front, and vice versa [S2, unofficial][S3, unofficial]. It differs from [Raymarching with Depth Buffer Occlusion](1880-raymarching-with-depth-buffer-occlusion.md) by focusing on the explicit output of the hit depth value to the hardware depth buffer rather than using the depth buffer solely for early ray termination or occlusion queries [S3, unofficial].

## How it works
The method extends standard sphere tracing by adding a dual-output fragment shader and specific render queue settings to ensure the hit point's depth is written to the depth buffer [S2, unofficial].

**Inputs and Outputs:**
*   **Input:** Vertex position (for ray origin), camera position (for ray direction), SDF scene function.
*   **Output:** Color (`SV_TARGET`) and Depth (`SV_Depth`).

**Data Structures:**
The vertex shader output struct (`v2f`) layout is:
*   `position` (`SV_POSITION`): Clip-space vertex position for rasterization.
*   `localPosition` (`TEXCOORD0`): Object-space position, used as the ray origin.
*   `viewDirection` (`TEXCOORD1`): Object-space view vector (un-normalized) from camera to vertex.

**Parameters:**
*   `MAX_STEPS`: Maximum ray march iterations. Typical value: 32 [S2, unofficial][S3, unofficial].
*   `THICKNESS`: SDF value threshold for hit detection. Typical value: 0.001 [S2, unofficial][S3, unofficial].
*   `NORMAL_EPSILON`: Offset for finite difference normal estimation. Typical value: 0.01 [S2, unofficial][S3, unofficial].
*   `Render Queue`: Set to `Geometry+1` to render after standard opaque geometry [S1, unofficial][S2, unofficial][S3, unofficial].
*   `DisableBatching`: Set to `True` to preserve object-to-world transforms required for ray setup [S2, unofficial][S3, unofficial].
*   `IgnoreProjector`: Set to `True` to avoid projector interference [S1, unofficial][S2, unofficial][S3, unofficial].

**Steps:**
1.  **Vertex Shader Setup:**
    *   Calculate clip-space position: `o.position = UnityObjectToClipPos(v.vertex)` [S3, unofficial].
    *   Store object-space position as ray origin: `o.localPosition = v.vertex` [S3, unofficial].
    *   Calculate object-space camera position: `objectSpaceCameraPos = mul(unity_WorldToObject, float4(_WorldSpaceCameraPos, 1))` [S3, unofficial].
    *   Calculate un-normalized view direction: `o.viewDirection = v.vertex - objectSpaceCameraPos` [S3, unofficial].

2.  **Fragment Shader Initialization:**
    *   Extract ray origin: `pos = i.localPosition` [S3, unofficial].
    *   Normalize view direction: `dir = normalize(i.viewDirection.xyz)` [S3, unofficial].
    *   Initialize accumulated distance: `progress = 0` [S3, unofficial].
    *   Initialize hit flag: `hitsurface = false` [S3, unofficial].
    *   Initialize sample point: `samplePoint = 0` [S3, unofficial].

3.  **Sphere Tracing Loop:**
    *   Iterate `iter` from 0 to `MAX_STEPS - 1` [S3, unofficial].
    *   Calculate current sample point: `samplePoint = pos + dir * progress` [S3, unofficial].
    *   Evaluate SDF: `distance = scene(samplePoint)` [S3, unofficial].
    *   **Hit Check:** If `distance < THICKNESS`:
        *   Set `hitsurface = true`.
        *   Break loop.
    *   **Step:** Advance ray: `progress = progress + distance`.

4.  **Hit/Miss Handling:**
    *   If `!hitsurface`: Execute `discard` instruction. This prevents writing to `SV_TARGET` or `SV_Depth` and avoids driver differences associated with `clip(-1)` [S2, unofficial][S3, unofficial].
    *   If `hitsurface`: Proceed to shading and depth calculation [S3, unofficial].

5.  **Shading:**
    *   Compute surface color using `samplePoint` (normal estimation via finite differences, lighting calculation) [S3, unofficial].

6.  **Depth Calculation:**
    *   Transform object-space hit point to clip space: `tracedClipPos = UnityObjectToClipPos(float4(samplePoint, 1.0))` [S1, unofficial].
    *   Compute NDC depth: `depth = tracedClipPos.z / tracedClipPos.w` [S1, unofficial].
    *   Write to depth buffer via `out float depth : SV_Depth` [S1, unofficial][S2, unofficial][S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader
def vertex_shader(vertex):
    clip_pos = model_view_projection_matrix * vec4(vertex, 1.0)
    local_pos = vertex
    cam_pos_local = inverse_model_matrix * vec4(camera_world_pos, 1.0)
    view_dir = vertex - cam_pos_local
    return clip_pos, local_pos, view_dir

# Fragment Shader
def fragment_shader(local_pos, view_dir):
    ray_origin = local_pos
    ray_dir = normalize(view_dir)
    progress = 0.0
    sample_point = vec3(0.0)
    hit_surface = False

    for _ in range(MAX_STEPS):
        sample_point = ray_origin + ray_dir * progress
        distance = scene_sdf(sample_point)
        if distance < THICKNESS:
            hit_surface = True
            break
        progress += distance

    if not hit_surface:
        return None, None  # Discard pixel

    color = compute_surface_color(sample_point)
    hit_clip_pos = model_view_projection_matrix * vec4(sample_point, 1.0)
    depth = hit_clip_pos.z / hit_clip_pos.w
    return color, depth
```

**Edge Cases and Pitfalls:**
*   **Incorrect Occlusion:** Without explicit depth output, the depth buffer records the proxy mesh face depth, causing incorrect occlusion relationships [S2, unofficial][S3, unofficial].
*   **Early-Z Disable:** Writing `SV_Depth` disables the GPU's early-Z optimization for affected pixels because the hardware cannot know the depth before the fragment shader runs [S2, unofficial].
*   **Discard vs Clip:** Using `clip(-1)` can cause issues with depth buffering or sorting; `discard` is the semantically correct instruction [S2, unofficial][S3, unofficial].
*   **Precision Loss:** The view direction is stored un-normalized in `TEXCOORD1` and normalized in the fragment shader to avoid precision loss during interpolation [S3, unofficial].
*   **Batching:** Batching must be disabled (`DisableBatching=True`) because it breaks the object-to-world transform used for ray setup [S2, unofficial][S3, unofficial].

## Subtopics

### [Deferred SDF Rendering](13554-deferred-sdf-rendering.md)
Deferred SDF Rendering is a technique that decouples Signed Distance Field (SDF) geometry generation from lighting calculations by rendering SDFs to a G-buffer during a pre-pass. This approach allows SDF geometry to participate in standard deferred post-processing effects such as screen-space reflections, ambient occlusion, and bloom, while reducing shader cost and register pressure compared to integrated forward rendering. It differs from integrated SDF rendering by sacrificing high-quality, SDF-specific reflections and shadows in exchange for compatibility with the existing deferred lighting pipeline.

### [Depth Buffering Setup](16770-depth-buffering-setup.md)
Depth Buffering Setup configures the graphics pipeline's depth state so that ray-marched Signed Distance Field (SDF) surfaces correctly participate in the depth buffer and occlude other geometry [G]. This setup aligns with the `SV_Depth` output used in image-order rendering [G]. It differs from [Deferred SDF Rendering](13554-deferred-sdf-rendering.md) by focusing on immediate depth buffer integration rather than deferred shading passes [G].

### Near-Far Depth Extraction
Near-Far Depth Extraction is a pixel shader technique to extract the near and far depth values of active cells for ray marching [S5, unofficial]. It uses alpha blending to simultaneously store the smallest depth in the RGB channels and the largest depth in the Alpha channel [S5, unofficial]. The view space Z component (`input.projPos.w`) is output to the Red channel for the smallest depth and to the Alpha channel for the largest depth [S5, unofficial]. The hardware's output merger keeps the smallest value for color components (RGB) and the largest value for the alpha component when blending, allowing extraction of both near and far depths in a single pass [S5, unofficial].

### Viewport Clipping for Screen-Space Rays
Viewport Clipping for Screen-Space Rays clips the ray segment to the viewport boundaries to avoid accessing out-of-bounds depth buffer texels [S6, unofficial]. Viewport bounds are defined as `xMax=csZBufferSize.x-0.5`, `xMin=0.5`, `yMax=csZBufferSize.y-0.5`, `yMin=0.5` [S6, unofficial]. Alpha for Y clipping is calculated as `(P1.y - ((P1.y > yMax) ? yMax : yMin)) / (P1.y - P0.y)` if `P1.y` is out of bounds, and similarly for X clipping [S6, unofficial]. Endpoints are interpolated to the clipped position using `P1 = lerp(P1, P0, alpha)` [S6, unofficial]. `P0` is assumed to be in the viewport, and `P1-P0` is never zero when clipping is required, avoiding division by zero [S6, unofficial].

### Depth Composition Integration
Depth Composition Integration integrates ray-casting into incrementally rendered scenes using the depth buffer for early termination of rays, and outputs depth from the ray casting shader if necessary, e.g., for transparent geometry rendering or deferred shading [S7].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of sphere tracing steps (`MAX_STEPS`) per pixel [S2, unofficial][S3, unofficial].
*   **Memory Complexity:** Constant per pixel for the fragment shader state [S2, unofficial].
*   **Performance Impact:** Writing `SV_Depth` disables early-Z optimization for affected pixels, potentially increasing fill rate costs [S2, unofficial].
*   **Strengths:** Ensures correct occlusion between ray-marched SDF geometry and rasterized geometry [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Limitations:** Requires disabling batching for correct ray setup [S2, unofficial][S3, unofficial]. Disables early-Z optimization [S2, unofficial].
*   **When to Use:** When SDF geometry needs to interact with standard rasterized geometry in the depth buffer [S1, unofficial][S2, unofficial][S3, unofficial].
*   **When Not to Use:** When early-Z optimization is critical and SDF geometry does not need to occlude other geometry, or when using deferred rendering pipelines that handle depth differently [S2, unofficial].

## Background
SDF Depth Buffer Integration was introduced as an extension to sphere tracing tutorials to address the limitation of incorrect occlusion when mixing ray-marched geometry with rasterized geometry [S1, unofficial][S2, unofficial]. It is documented in Tutorial 045 of the Ronja Tutorials series [S1, unofficial][S2, unofficial][S3, unofficial]. The technique relies on the `SV_Depth` semantic in HLSL/CG to explicitly write the computed hit depth to the depth buffer [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] Sphere Tracing and Ray Marching, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5-sphere-tracing-and-ray-marching, fetched 2026-10-27 (unofficial)
[S2] Sphere Tracing with Depth Buffer Output, https://deepwiki.com/ronja-tutorials/ShaderTutorials/5.3-sphere-tracing-with-depth-buffer-output, fetched 2026-10-27 (unofficial)
[S3] Assets/045_SphereTracingDepth/SphereTracingDepth.shader, https://github.com/ronja-tutorials/ShaderTutorials/blob/31899f7b/Assets/045_SphereTracingDepth/SphereTracingDepth.shader, fetched 2026-10-27 (unofficial)
[S4] GitHub - mlavik1/UnityVolumeRendering: Volume rendering, implemented in ..., https://github.com/mlavik1/UnityVolumeRendering, fetched 2026-10-28 (unofficial)
[S5] pengliu916/DynamicVolumeRayCasting, https://github.com/pengliu916/DynamicVolumeRayCasting, fetched 2026-10-26 (unofficial)
[S6] Efficient GPU screen-space ray tracing, https://jcgt.org/published/0003/04/04/paper.pdf, fetched 2026-10-25 (unofficial)
[S7] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
