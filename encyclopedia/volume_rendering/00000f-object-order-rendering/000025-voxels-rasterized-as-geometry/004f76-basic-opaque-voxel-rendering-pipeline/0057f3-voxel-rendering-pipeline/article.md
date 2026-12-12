# Voxel Rendering Pipeline

Also called: GPU Voxel Rendering Pipeline, Sparkle Voxel Engine Architecture

## Overview
The Voxel Rendering Pipeline renders voxel-based geometry by decoupling the construction of voxel data from the final rasterization pass, utilizing either GPU-based ray tracing or CPU/GPU hybrid batched rendering [S1, unofficial][S2]. It solves the problem of efficiently displaying large, dynamic voxel worlds by avoiding the overhead of traditional triangle mesh generation for every frame [S1, unofficial][S2]. Unlike standard polygonal rendering, it treats voxels as volumetric primitives, either by ray-marching them in screen space or by batching them into instanced draw calls after a synchronous baking step [S1, unofficial][S2].

## How it works
The pipeline supports two distinct implementation strategies found in the sources: a GPU-centric ray-tracing approach and a CPU/GPU hybrid batched approach.

### Strategy A: GPU Ray-Tracing Pipeline [S1, unofficial]
This strategy uses OpenGL to render voxels by treating the screen as a grid of rays [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A voxel volume stored in a Shader Storage Buffer Object (SSBO) [S1, unofficial]. The SSBO must contain at least 128 MB of data [S1, unofficial]. Camera position and model data are passed as uniforms or buffers [S1, unofficial].
*   **Output:** A final color image displayed on the screen [S1, unofficial].

**Data Structures:**
*   **SSBO:** Stores the voxel grid data [S1, unofficial].
*   **Intermediate Textures:** Two floating-point textures associated with a Frame Buffer Object (FBO) [S1, unofficial].
    *   Texture 1: Stores the color of the hit voxel [S1, unofficial].
    *   Texture 2: Stores the 3D intersection position of the ray with the voxel [S1, unofficial].

**Steps:**
1.  **Vertex Shader Execution:** The vertex shader outputs a single full-screen triangle (two triangles forming a quad) that covers the entire viewport [S1, unofficial]. No actual voxel geometry is drawn as primitives [S1, unofficial].
2.  **First Fragment Shader (Ray Tracing):** For each pixel, a ray is generated from the camera through the pixel's screen coordinates [S1, unofficial]. The ray traverses the voxel volume stored in the SSBO [S1, unofficial]. The shader determines the first opaque voxel intersected by the ray [S1, unofficial]. The color of this voxel and the 3D intersection point are written to the two intermediate floating-point textures [S1, unofficial].
3.  **Second Fragment Shader (Lighting):** Reads the color and intersection position from the intermediate textures [S1, unofficial]. Calculates lighting [S1, unofficial]. A common challenge is computing the surface normal for a voxel [S1, unofficial]. The sources note that calculating normals per-voxel during construction is a common strategy, but an approximate solution was developed for this pipeline [S1, unofficial]. Generates the final pixel color and writes it to the screen buffer [S1, unofficial].

**Pseudocode (CPU Reference for Parallelization Strategy):**
While the final implementation uses GPU shaders, the source provides a CPU reference implementation using OpenMP to illustrate the parallelization strategy for ray iteration [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# OpenMP equivalent: schedule(dynamic, 1024) collapse(2)
# Parallelize over pixel coordinates (i, j)
def render_voxel_pipeline(width, height, voxel_grid, camera_pos, light_dir):
    pixels = [[None] * height for _ in range(width)]
    
    for i in range(width):
        for j in range(height):
            # 1. Generate ray from camera through pixel (i, j)
            ray_origin = camera_pos
            ray_dir = normalize(pixel_to_world(i, j, camera_pos) - ray_origin)
            
            # 2. Trace ray through voxel volume
            t = 0.0
            hit_color = (0.0, 0.0, 0.0)
            hit_pos = ray_origin
            while t < MAX_DISTANCE:
                # Direct 3D array access [G]
                cell = voxel_grid[i][j][int(t)]
                if cell is not None:
                    hit_color = cell.color
                    hit_pos = ray_origin + ray_dir * t
                    break
                t += 1.0
            pixels[i][j] = (hit_color, hit_pos)
            
    # 3. Second pass: Lighting
    for i in range(width):
        for j in range(height):
            color, position = pixels[i][j]
            # Approximate lighting calculation [S1, unofficial]
            normal = compute_normal_approx(position, voxel_grid) # Standard [G]
            intensity = max(dot(normal, light_dir), 0.0)
            pixels[i][j] = (color * (0.5 + 0.5 * intensity), position)
            
    return pixels
```

**Parameters:**
*   **OpenMP Chunk Size:** 1024. This value is used in the CPU implementation to reduce scheduling overhead, as ray iteration counts vary per pixel [S1, unofficial].

### Strategy B: Sparkle Hybrid Batched Pipeline [S2]
This strategy, used in the Sparkle engine, separates volume construction from rendering, using instanced draw calls [S2].

**Inputs and Outputs:**
*   **Input:** A `Voxel::Volume` constructed by the game logic, containing cells with specific `Definition`s and orientations [S2].
*   **Output:** Rendered geometry on screen via instanced draw commands [S2].

**Data Structures:**
*   **Voxel::Volume:** A mutable container built via `Voxel::Volume::Builder` [S2].
*   **Voxel::Model:** An immutable mesh representation of the volume, containing opaque and transparent meshes, generated synchronously by the `VoxelMesher` [S2].
*   **Voxel::Assembly:** A copyable container that composes multiple `Model`s, applying local transforms, with state invalidated when transforms change [S2].
*   **AssemblyRenderingComponent:** Attached to an `Entity3D`, binding an assembly without owning it [S2].
*   **SSBO (per bucket):** A new SSBO is created for each non-empty bucket of geometry every frame [S2].

**Steps:**
1.  **Volume Construction:** The game constructs a `Voxel::Volume` using a builder, setting cells with specific definitions and orientations [S2].
2.  **Meshing:** The `VoxelMesher` synchronously bakes the `Volume` into an immutable `Model` containing opaque and transparent meshes [S2].
3.  **Assembly Composition:** The game composes `Model`s into a copyable `Assembly`, applying local transforms [S2].
4.  **Entity Attachment:** An `AssemblyRenderingComponent` is attached to an `Entity3D`, binding the assembly [S2].
5.  **Batch Reconstruction:** The `VoxelRenderingSystem` collects these components via the Registry and reconstructs compact batches every frame [S2].
6.  **Buffer Creation:** A new SSBO is created for each non-empty bucket of geometry [S2].
7.  **Rendering:** The system emits instanced draw commands, with no per-instance update commands used [S2].

**Edge Cases and Pitfalls:**
*   **Transform Changes:** The assembly state must be invalidated and rebuilt when local transforms change to ensure correct rendering [S2].
*   **Synchronous Baking:** The meshing step is synchronous, which may impact performance if the volume changes frequently [S2].

## Subtopics

### [WorldRenderer Multi-Pass Pipeline](17202-worldrenderer-multi-pass-pipeline.md)
The WorldRenderer is the GPU rendering engine for VoxelKit, implemented as a multi-pass Metal pipeline that draws five distinct world layers (Structure, Object, Zone, IoT, Agent) into a single `MTKView`-backed drawable. It is designed specifically for Apple Silicon hardware (e.g., M1 Pro 16-core GPU) and distinguishes itself through CPU-side frustum culling, hardware-aware quality presets, and instanced rendering of voxel geometry. Unlike generic voxel renderers, it integrates specific application logic such as zone triangulation, IoT billboard sprites, and agent trajectory lines within a unified Metal command buffer.

### [Two-Pass Voxel Shading Pipeline](18311-two-pass-voxel-shading-pipeline.md)
The Two-Pass Voxel Shading Pipeline is a rendering technique for voxel meshes that separates solid (opaque) geometry from porous (translucent) geometry to handle alpha blending correctly. It builds on [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md) by explicitly dividing draw calls into two phases: opaque surfaces use an ambient occlusion (AO) shader, while translucent surfaces use a custom model shader with blending enabled. This separation prevents translucent blocks from incorrectly occluding or blending with opaque blocks behind them due to depth buffer ordering.

### [Teardown Voxel Rendering Pipeline](23379-teardown-voxel-rendering-pipeline.md)
The Teardown Voxel Rendering Pipeline is a custom rendering architecture that avoids a single massive axis-aligned volume by organizing scene geometry into thousands of smaller, internally axis-aligned voxel volumes. This structure enables real-time environmental destruction and volumetric rendering without relying on traditional polygon-based meshes, except for specific surface types like water and power lines. It differs from traditional destruction games by making destruction the central mechanic, leveraging voxels' ease of use for destructive physics.

### GigaVoxels OpenGL Integration Pipeline
#### Definition
A specific pipeline implementation designed to integrate GigaVoxels into an OpenGL scene, handling all OpenGL interfacing including depth buffer copying to PBO and output to texture [S3, unofficial].

#### Parameters
The draw method accepts a model matrix parameter, defaulting to the identity matrix if not provided [S3, unofficial].

#### Pitfalls
When attaching the output texture to a textured quad for display, lighting must be disabled to avoid incorrect shading [S3, unofficial].

#### Comparison
Unlike the previous renderer limited to `cudaGraphicsResource` (linear buffers only), this pipeline supports PBOs, textures, and render buffers, allowing mixing of storage types [S3, unofficial].

## Operating characteristics
*   **Time Complexity:**
    *   **GPU Ray-Tracing:** Depends on the number of voxels traversed per ray, with iteration counts varying per pixel justifying dynamic scheduling in CPU implementations [S1, unofficial].
    *   **Sparkle Hybrid:** Depends on the number of assemblies and buckets, with batches reconstructed every frame and new SSBOs created for non-empty buckets [S2].
*   **Memory Complexity:**
    *   **GPU Ray-Tracing:** Requires an SSBO of at least 128 MB for the voxel volume, plus two intermediate floating-point textures for the FBO [S1, unofficial].
    *   **Sparkle Hybrid:** Requires memory for `Volume`, `Model`, `Assembly`, and per-frame SSBOs for each bucket [S2].
*   **Performance:**
    *   The GPU ray-tracing approach is portable across different GPU vendors, unlike CUDA-only solutions [S1, unofficial].
    *   The GigaVoxels OpenGL pipeline offers very good performances and is less constraining for the user by allowing flexible storage types (PBOs, textures, render buffers) [S3, unofficial].
*   **Strengths:**
    *   Avoids per-frame triangle mesh generation for static geometry (Sparkle) or leverages GPU parallelism for ray casting (OpenGL) [S1, unofficial][S2].
    *   Supports dynamic voxel destruction and modification (Teardown) [S1, unofficial].
*   **Limitations:**
    *   Lighting calculation for voxels is challenging due to normal estimation [S1, unofficial].
    *   Synchronous meshing in the Sparkle pipeline may introduce latency if volumes change frequently [S2].

## Background
The Voxel Rendering Pipeline encompasses several distinct implementations. The OpenGL-based GPU ray-tracing pipeline was developed as part of a thesis from the Federal University of Santa Catarina, aiming for a portable solution using OpenGL instead of CUDA [S1, unofficial]. The Sparkle Voxel Engine Architecture is part of the Sparkle game engine, designed for efficient voxel rendering with a focus on entity-component system integration [S2]. The GigaVoxels OpenGL Integration Pipeline was developed to facilitate the integration of the GigaVoxels level-of-detail technique into OpenGL scenes, improving interoperability with CUDA resources [S3, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
[S3] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
