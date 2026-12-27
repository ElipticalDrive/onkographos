# Deferred SDF Rendering

Also called: Deferred Signed Distance Field rendering, SDF G-buffer pre-pass

## Overview
Deferred SDF Rendering is a technique that decouples Signed Distance Field (SDF) geometry generation from lighting calculations by rendering SDFs to a G-buffer during a pre-pass [S1, unofficial]. This approach allows SDF geometry to participate in standard deferred post-processing effects such as screen-space reflections, ambient occlusion, and bloom, while reducing shader cost and register pressure compared to integrated forward rendering [S1, unofficial]. It differs from integrated SDF rendering by sacrificing high-quality, SDF-specific reflections and shadows in exchange for compatibility with the existing deferred lighting pipeline [S1, unofficial].

## How it works
The method renders SDFs using a full-screen triangle pass during the G-buffer pre-pass, utilizing a modified standard shader [S1, unofficial]. The core challenge is generating correct ray directions for ray marching and outputting depth values that correctly sort against existing polygonal geometry in the depth buffer [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Vertex position and texture coordinates from a full-screen triangle [S1, unofficial]. Camera parameters including `_WorldSpaceCameraPos` (eye position), `InverseViewProjectionMatrix` (inverse view-projection matrix), and `UNITY_MATRIX_VP` (view-projection matrix) [S1, unofficial].
*   **Outputs:** G-buffer data (albedo, normal, roughness, etc.) as defined by the modified standard shader [S1, unofficial]. Depth value (`outDepth`) written to the depth buffer [S1, unofficial].

### Data Structures
*   **Vertex Input:** Standard vertex structure containing position and UVs [S1, unofficial].
*   **Vertex Output:** Structure containing clip-space position (`pos`) and texture coordinates (`tex`) [S1, unofficial].
*   **Ray Data:** `eye` (`float3` world-space camera position), `worldPos` (`float3` world-space position on the far plane), `worldDir` (`float3` normalized ray direction) [S1, unofficial].

### Steps
1.  **Vertex Shader (Pass-through):** The vertex shader passes the input vertex position and texture coordinates to the fragment shader without modification [S1, unofficial].
    $$o.pos = v.vertex$$
    $$o.tex = v.texcoord$$
2.  **Fragment Shader: Ray Origin and Direction:** Calculate the ray origin as the world-space camera position [S1, unofficial].
    $$eye = \text{_WorldSpaceCameraPos}$$
    Transform the screen-space texture coordinates (ranging from $[0, 1]$) to clip-space coordinates (ranging from $[-1, 1]$), setting $z=1.0$ (far plane) and $w=1.0$ [S1, unofficial]. The $y$-component must be flipped to match the coordinate system convention [S1, unofficial].
    $$clipPos = (2.0 \cdot i.tex.xy - 1.0, 1.0, 1.0)$$
    $$clipPos.y = -clipPos.y$$
    Transform the clip-space position to world space using the inverse view-projection matrix, then apply a perspective divide to obtain the world position on the far plane [S1, unofficial].
    $$worldPos = \text{InverseViewProjectionMatrix} \times clipPos$$
    $$worldPos.xyz = \frac{worldPos.xyz}{worldPos.w}$$
    Compute the ray direction by normalizing the vector from the eye to the world position [S1, unofficial].
    $$worldDir = \text{normalize}(worldPos.xyz - eye)$$
3.  **Ray Marching:** Perform standard SDF ray marching using `eye` and `worldDir` to find the hit position (`hitPos`) on the SDF surface [S1, unofficial].
4.  **Depth Output:** To ensure the SDF geometry correctly occludes other geometry and is occluded by it, project the `hitPos` to Normalized Device Coordinates (NDC) using the view-projection matrix and output the depth [S1, unofficial].
    $$clipPos = UNITY\_MATRIX\_VP \times (hitPos, 1.0)$$
    $$outDepth = \frac{clipPos.z}{clipPos.w}$$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(4)) for i in range(4)]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/length, v[1]/length, v[2]/length]

def vertSDFDeferred(v_vertex, v_texcoord):
    return v_vertex, v_texcoord

def fragSDFDeferred(i_tex):
    eye = _WorldSpaceCameraPos
    clipPos = [i_tex[0] * 2.0 - 1.0, -(i_tex[1] * 2.0 - 1.0), 1.0, 1.0]
    worldPos = mat_mul(InverseViewProjectionMatrix, clipPos)
    worldPos = [worldPos[0]/worldPos[3], worldPos[1]/worldPos[3], worldPos[2]/worldPos[3]]
    worldDir = normalize([worldPos[0] - eye[0], worldPos[1] - eye[1], worldPos[2] - eye[2]])
    # Sources do not provide the SDF ray marching algorithm; assume hitPos is computed.
    hitPos = [0.0, 0.0, 0.0]  # Computed by SDF ray march
    clipHitPos = mat_mul(UNITY_MATRIX_VP, [hitPos[0], hitPos[1], hitPos[2], 1.0])
    outDepth = clipHitPos[2] / clipHitPos[3]
    return outDepth, gbuffer_data
```

### Parameters and Edge Cases
*   **Far Plane:** The ray direction calculation assumes a far plane depth of $1.0$ in clip space [S1, unofficial].
*   **Coordinate System:** The $y$-flip in clip space is critical [S1, unofficial].
*   **Depth Precision:** Writing depth for ray-marched surfaces requires careful handling of floating-point precision, especially for thin SDF features or very close/far distances [G].

### Pitfalls
*   **Lighting Quality:** Decoupling lighting from SDF rendering prevents the production of high-quality reflections and shadows specific to the SDF geometry [S1, unofficial].
*   **Shadow Cost:** Rendering SDFs into shadowmaps is possible but significantly increases shadow cost [S1, unofficial].
*   **Material Control:** Using the standard material system applies settings (roughness, emissive) uniformly to all SDFs rendered with that material, lacking fine-grained control per SDF instance [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The pre-pass adds a full-screen triangle draw call [S1, unofficial]. The fragment shader cost is dominated by the SDF ray marching loops and branches [S1, unofficial]. Decoupling lighting reduces overall register pressure and shader complexity [S1, unofficial].
*   **Memory Complexity:** Requires standard G-buffer storage [S1, unofficial]. No additional memory for SDF-specific lighting data is needed in the deferred pipeline [S1, unofficial].
*   **Strengths:** Integrates SDFs into existing deferred post-processing effects (SSR, SSAO, Bloom) [S1, unofficial]. Reduces shader register pressure by separating geometry generation from lighting [S1, unofficial]. Correctly sorts SDFs against polygonal geometry via depth buffer integration [S1, unofficial].
*   **Limitations:** Lacks high-quality, SDF-specific reflections and shadows [S1, unofficial]. Shadow map rendering for SDFs is expensive and non-trivial [S1, unofficial]. Limited material control granularity when using standard shaders [S1, unofficial].
*   **When to Use:** When SDFs are used for environmental geometry or effects that benefit from screen-space post-processing, and high-fidelity SDF-specific lighting is not required [S1, unofficial].
*   **When Not to Use:** When high-quality reflections or shadows on SDF geometry are critical, or when fine-grained material control per SDF instance is needed [S1, unofficial].

## Background
This technique was demonstrated in December 2017 using Unity 2017.2 [S1, unofficial]. It was developed as an experiment to integrate SDFs into an actual rendering engine context, leveraging Unity's material system and deferred rendering pipeline [S1, unofficial]. The approach was described as a "fun exercise" and "hacky" but functional for integrating SDFs with post-processing effects [S1, unofficial].

## Sources
[S1] Deferred Signed Distance Field rendering – Interplay of Light, https://interplayoflight.wordpress.com/2017/12/12/deferred-signed-distance-field-rendering/, fetched 2026-10-30 (unofficial)
