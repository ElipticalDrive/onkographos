# Custom Pass Rendering

Also called: DemoRenderer pipeline, Multi-pass Octree Rendering Pipeline, NanoVolume Custom Pass Rendering, SSVDAG rendering passes

## Overview
Custom Pass Rendering is a multi-pass, screen-space rendering architecture that decouples volumetric traversal and shading from the standard graphics pipeline by using a sequence of full-screen quad passes [S1, unofficial][S2, unofficial]. It solves the problem of rendering complex, sparse volumetric data (such as octrees or DAGs) in real-time by first computing geometric hit information (position, normal, depth) via GPU-accelerated ray traversal, and then applying post-processing effects (SSAO, shadows, material lookup) and final shading in subsequent passes [S1, unofficial][S2, unofficial]. It is distinct from direct ray-marching methods by separating the expensive traversal step into a dedicated "primary rays" pass that writes to intermediate framebuffers, allowing standard rasterization techniques to handle lighting and compositing [S1, unofficial][S2, unofficial]. It builds on [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset represented as an octree or DAG structure, camera parameters (view/projection matrices, FOV, screen resolution), and scene lights [S1, unofficial][S2, unofficial].
*   **Output:** A final 2D image with RGB color [S1, unofficial][S2, unofficial].

**Data Structures:**
The method relies on a series of Frame Buffer Objects (FBOs) or render targets, each with specific attachments [S1, unofficial]:
*   **FBO[0] (Primary Rays):**
    *   Attachment 0: `_glTexDepth` (GL_TEXTURE_2D, GL_RGBA32F, screen resolution, GL_LINEAR) [S1, unofficial].
*   **FBO[1] (Hit Pos/Norm):**
    *   Attachment 0: `_glTexHitPos` (GL_TEXTURE_2D, GL_RGB32F, screen resolution, GL_NEAREST) [S1, unofficial].
    *   Attachment 1: `_glTexHitNorm` (GL_TEXTURE_2D, GL_RGB32F, screen resolution, GL_NEAREST) [S1, unofficial].
*   **FBO[2] (Materials, optional):**
    *   Attachment 0: `_glTexHitMaterial` (GL_TEXTURE_2D, GL_R8UI, screen resolution, GL_NEAREST) [S1, unofficial].
*   **FBO[3] (Normal Filtering):**
    *   Attachment 0: `_glTexHitNormFiltered` (GL_TEXTURE_2D, GL_RGB32F, screen resolution, GL_NEAREST) [S1, unofficial].
*   **FBO[4] (Shadows):**
    *   Attachment 0: `_glTexShadows` (GL_TEXTURE_2D, GL_R32F, screen resolution, GL_NEAREST) [S1, unofficial].
*   **FBO[5] (AO):**
    *   Attachment 0: `_glTexAO` (GL_TEXTURE_2D, GL_R32F, screen resolution, GL_NEAREST) [S1, unofficial].
*   **FBO[6] (AO Blurred):**
    *   Attachment 0: `_glTexAOBlurred` (GL_TEXTURE_2D, GL_R32F, screen resolution, GL_NEAREST) [S1, unofficial].

**Parameters:**
*   `_sigma`: 4.0f. Smoothing parameter for normal filtering or SSAO [S1, unofficial].
*   `_bsigma`: 0.4f. Smoothing parameter for normal filtering or SSAO [S1, unofficial].
*   `_msize`: 10. Kernel size for normal filtering (`MSIZE` define in shader) [S1, unofficial].
*   `_ssaoRadius`: `eo->getHalfSide(eo->getNLevels()) * 100.0f`. Radius for SSAO sample generation [S1, unofficial].
*   `_ssaoNSamples`: 32. Number of samples for SSAO [S1, unofficial].
*   `_ssaoNoiseTexSide`: 64. Side length of the SSAO noise texture [S1, unofficial].
*   `_renderMode`: 0. Render mode selector [S1, unofficial].
*   `_useDif`: true. Enable diffuse shading [S1, unofficial].
*   `_filterNormals`: true. Enable normal filtering pass [S1, unofficial].
*   `_doSSAO`: true. Enable SSAO pass [S1, unofficial].
*   `_doShadows`: true. Enable shadow pass [S1, unofficial].
*   `_useMaterials`: false. Enable material lookup pass [S1, unofficial].
*   FOV: 60 degrees [S1, unofficial].

**Steps:**

1.  **Initialization:** Create `NUM_PASSES` RendererMonitor instances and start them [S1, unofficial]. Initialize the volumetric data on the GPU using a compute buffer [S2, unofficial].
2.  **Projection Factor Calculation:** Calculate `projectionFactor` to normalize depth derivatives for normal estimation [S1, unofficial]:
    $$ \text{projectionFactor} = \frac{\text{inv\_2tan\_half\_fovy}}{\text{screen\_tolerance}} $$
    Where:
    $$ \text{inv\_2tan\_half\_fovy} = \frac{1.0}{2.0 \cdot \tan(0.5 \cdot \text{fovy})} $$
    $$ \text{screen\_tolerance} = \frac{1.0}{\text{screenRes}[1]} $$
    With fovy = 60 degrees ($60 \cdot \pi / 180$) [S1, unofficial].
3.  **Primary Rays Pass (Traverse & Hit):**
    *   Setup a full-screen quad pass with `#pragma target 5.0` and `#pragma use_dxc` [S2, unofficial].
    *   Compile and link the vertex shader (from `_sqr.getDefaultVertexProgram()`) and fragment shader (`SHADER_POS_NORM_FILE`) [S1, unofficial].
    *   Bind uniforms: `screenRes` (vec2), `depth` (int, TEX_NUM_DEPTH), `projectionFactor` (float) [S1, unofficial].
    *   If `_materialOctree` is not NULL, compile and link the Material finding pass using `SHADER_MATERIAL_FILE` [S1, unofficial]. Bind uniforms: `matOctree` (int, TEX_NUM_MATOCTREE), `screenRes` (vec2), `depth` (int, TEX_NUM_DEPTH), `matOctreehalfSide` (float), `matOctreeCenter` (vec3), `matOctreeLevels` (int) [S1, unofficial]. Create a `GL_TEXTURE_BUFFER` backed by a GL buffer containing the material octree's encoded data, bound to `TEX_NUM_MATOCTREE` [S1, unofficial].
    *   In the fragment shader, for each pixel:
        1.  Load depth from `depthTex` at `gl_FragCoord.xy` [S1, unofficial].
        2.  If depth is invalid (<=0), discard [S1, unofficial].
        3.  Compute screen coordinates: `screenCoords = (gl_FragCoord.xy / screenRes) * 2.0 - 1.0` [S1, unofficial].
        4.  Compute camera ray direction `r.d` using inverse projection and view matrices [S1, unofficial].
        5.  Compute hit position: `hitPosition = r.o + depth * r.d` [S1, unofficial].
        6.  Compute diffuse factor `dif` for normal estimation:
            $$ \text{dif} = \max(0.001, \frac{2.0 \cdot (\text{val}.y \cdot \text{projectionFactor})}{\text{val}.x}) $$
            Apply mixing if `dif > MINK` (5.0):
            $$ \text{dif} = \text{mix}(\text{dif}, 1.0, \frac{\min(\text{dif}-\text{MINK}, \text{MAXK}-\text{MINK})}{\text{MAXK}-\text{MINK}}) $$
            where `MAXK` = 20.0 [S1, unofficial].
        7.  Calculate normal `hitNormal` using the derivative-based method `calcNormal(r.d, dif)` [S1, unofficial].
        8.  Write `hitPosition` to `_glTexHitPos` and `hitNormal` to `_glTexHitNorm` [S1, unofficial].
4.  **Normal Filtering Pass:**
    *   Compile and link `SHADER_NORMAL_FILTER_FILE` [S1, unofficial].
    *   Define `MSIZE` as `_msize` (default 10) [S1, unofficial].
    *   Set uniform: `inputTex` (int, TEX_NUM_HITNORM) [S1, unofficial].
    *   Apply filtering to `_glTexHitNorm` to produce `_glTexHitNormFiltered` [S1, unofficial].
5.  **SSAO Pass:**
    *   Compile and link `SHADER_SSAO_FILE` [S1, unofficial].
    *   Define `NUM_SAMPLES` as `_ssaoNSamples` (32) and `SIDE_NOISE_TEX` as `_ssaoNoiseTexSide` (64) [S1, unofficial].
    *   Set uniforms: `hitPosTex` (int, TEX_NUM_HITPOS), `hitNormTex` (int, TEX_NUM_HITNORMFILTERED), `depthTex` (int, TEX_NUM_DEPTH), `noiseTex` (int, TEX_NUM_AONOISE) [S1, unofficial].
    *   Generate `NUM_SAMPLES` 3D samples via `generateSSAOSamples` and upload to `samples` uniform [S1, unofficial].
    *   Generate a noise texture of size `_ssaoNoiseTexSide` x `_ssaoNoiseTexSide` via `generateNoiseTex` and bind to `TEX_NUM_AONOISE` [S1, unofficial].
    *   In the fragment shader:
        1.  Load `hitPos`, `hitNorm`, and `hitDepth_cellSize` from textures [S1, unofficial].
        2.  Offset `hitPos` along normal: `hitPos += hitNorm * hitDepth_cellSize.y / 5.0` [S1, unofficial].
        3.  Generate TBN matrix using noise texture for tangent space rotation [S1, unofficial].
        4.  For each sample `i`:
            *   Transform sample to world space: `samp = hitPos + (tbn * samples[i]) * radius` [S1, unofficial].
            *   Project to clip space and normalize to [0,1] [S1, unofficial].
            *   Check if sample is within radius and closer to camera than the hit point [S1, unofficial].
            *   Accumulate occlusion [S1, unofficial].
        5.  Output visibility: `1.0 - occlusion / count` to `_glTexAO` [S1, unofficial].
6.  **Blur Pass:**
    *   Compile and link `SHADER_BLUR_FILE` [S1, unofficial].
    *   Set uniform: `inputTex` (int, TEX_NUM_AO) [S1, unofficial].
    *   Apply blur to `_glTexAO` to produce `_glTexAOBlurred` [S1, unofficial].
7.  **Shading Pass:**
    *   Compile and link `SHADER_SHADING_FILE` [S1, unofficial].
    *   If `_materialOctree` is not NULL, define `USE_MATERIALS` and `NUM_MATERIALS` [S1, unofficial].
    *   Set uniforms: `screenRes` (vec2), `hitPosTex` (int, TEX_NUM_HITPOS), `hitNormTex` (int, TEX_NUM_HITNORMFILTERED), `shadowsTex` (int, TEX_NUM_SHADOW), `aoTex` (int, TEX_NUM_AOBLURRED), `depthTex` (int, TEX_NUM_DEPTH), `materialTex` (int, TEX_NUM_MATERIAL) [S1, unofficial].
    *   If materials are used, upload material colors to `materials` uniform [S1, unofficial].
    *   In the fragment shader:
        1.  Load `hitPos`, `hitNorm`, `shadow`, `ao`, and `materialID` from textures [S1, unofficial].
        2.  If `hitPos` is zero, return sky color [S1, unofficial].
        3.  Determine diffuse color: default (`vec3(0.8, 0.8, 0.8)`) or from `materials[matID]` if `USE_MATERIALS` is enabled [S1, unofficial].
        4.  Compute final color using lighting model (diffuse, ambient, shadows, AO) [S1, unofficial].
        5.  Return `float4(color.rgb, color.a)` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Depth values are stored in `GL_RGBA32F`, providing high precision for hit position calculation [S1, unofficial].
*   **Boundaries:** The SSAO pass checks range limits using `hitDepth_cellSize` to avoid artifacts at depth discontinuities [S1, unofficial].
*   **Degenerate Input:** If `_materialOctree` is NULL, the material pass is not compiled or linked, and the `USE_MATERIALS` define is not set in the Shading pass, causing the shading logic to fall back to a default diffuse color (`vec3(0.8, 0.8, 0.8)`) [S1, unofficial].

## Subtopics

### [ShaderPass](18946-shaderpass.md)
A ShaderPass is a post-processing rendering pass that applies a custom vertex and fragment shader to a full-screen quad. It operates by rendering a single quad that covers the viewport to process screen-space data [G].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of pixels (screen resolution) and the number of passes. The traversal pass complexity depends on the depth of the octree/DAG structure.
*   **Memory Complexity:** Proportional to the screen resolution times the number of passes (FBOs). Each FBO stores depth, position, normal, AO, etc., at full or reduced resolution [S1, unofficial].
*   **Performance:** Enables real-time rendering of large volumetric datasets by offloading traversal to specialized shaders and leveraging hardware rasterization for lighting [S1, unofficial][S2, unofficial].
*   **Strengths:** Modular pipeline allows enabling/disabling features (SSAO, shadows, materials) independently [S1, unofficial]. High-quality normals and lighting via screen-space techniques.
*   **Limitations:** Requires multiple render passes, increasing overhead. Screen-space techniques (SSAO, shadows) may have artifacts at depth edges or occlusions not visible in the primary ray pass.
*   **When to use:** Real-time visualization of sparse volumetric data (e.g., medical imaging, fluid simulations) where interactive frame rates are required [S1, unofficial][S2, unofficial].
*   **When not to use:** Scenes requiring global illumination beyond screen-space approximations, or when memory bandwidth is severely constrained due to multiple FBOs.

## Background
The method is implemented in the SSVDAG and NanoVolume projects for real-time rendering of sparse volumetric data structures [S1, unofficial][S2, unofficial]. It was developed to provide a flexible, multi-pass rendering pipeline that could handle complex traversal and shading requirements within modern graphics APIs like DirectX and Unity's HDRenderPipeline [S1, unofficial][S2, unofficial].

## Sources
[S1] ajaspe/ssvdag, https://github.com/ajaspe/ssvdag, fetched 2026-10-24 (unofficial)
[S2] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
