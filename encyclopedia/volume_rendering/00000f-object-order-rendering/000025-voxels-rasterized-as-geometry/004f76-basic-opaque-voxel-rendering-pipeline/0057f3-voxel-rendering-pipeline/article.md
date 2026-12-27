# Voxel Rendering Pipeline

Also called: GPU Voxel Rendering Pipeline, Sparkle Voxel Engine Architecture

## Overview
The Voxel Rendering Pipeline renders voxel-based geometry by decoupling data construction from rasterization, utilizing either GPU-based screen-space ray tracing or CPU/GPU hybrid batched rendering [S1, unofficial][S2]. It solves the performance bottleneck of traditional per-frame triangle mesh generation for dynamic voxel worlds [S1, unofficial][S2]. Unlike standard polygonal rendering, it treats voxels as volumetric primitives, either by ray-marching them in screen space or by batching them into instanced draw calls after a synchronous baking step [S1, unofficial][S2].

## How it works
The pipeline supports two distinct implementation strategies found in the sources: a GPU-centric ray-tracing approach and a CPU/GPU hybrid batched approach.

### Strategy A: GPU Ray-Tracing Pipeline [S1, unofficial]
This strategy uses OpenGL to render voxels by treating the screen as a grid of rays [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Voxel model data transferred to the GPU via a Shader Storage Buffer Object (SSBO), which must be at least 128 MB [S1, unofficial]. Camera position is passed as an input to the first fragment shader [S1, unofficial].
*   **Output:** A final color image displayed on the screen [S1, unofficial].

**Data Structures:**
*   **SSBO:** Stores the voxel grid data [S1, unofficial].
*   **Intermediate Textures:** Two floating-point textures associated with a Frame Buffer Object (FBO) [S1, unofficial].
    *   Texture 1: Stores the color of the hit voxel [S1, unofficial].
    *   Texture 2: Stores the 3D intersection position of the ray with the voxel [S1, unofficial].

**Steps:**
1.  **Vertex Shader Execution:** The vertex shader outputs a single full-screen triangle covering the viewport; no actual voxel geometry is drawn as primitives [S1, unofficial].
2.  **First Fragment Shader (Ray Tracing):** For each pixel, a ray is generated from the camera through the pixel's screen coordinates [S1, unofficial]. The shader traces the ray through the SSBO data and outputs the color of the hit voxel and the 3D intersection position to the two intermediate floating-point textures [S1, unofficial].
3.  **Second Fragment Shader (Lighting):** Reads the color and intersection position from the intermediate textures [S1, unofficial]. Calculates lighting using an approximate normal estimation since computing per-voxel surface normals is challenging [S1, unofficial]. Generates the final pixel color and writes it to the screen buffer [S1, unofficial].

**Pseudocode (CPU Reference for Parallelization Strategy):**
While the final implementation uses GPU shaders, the source provides a CPU reference implementation using OpenMP to illustrate the parallelization strategy for ray iteration [S1, unofficial]. The following self-contained Python-like pseudocode implements correct DDA ray marching to handle zero/negative directions, boundary conditions, and off-by-one indexing [G]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def radians(deg):
    return deg * 3.141592653589793 / 180.0

def render_voxel_pipeline(width, height, voxel_grid, bounds, camera_pos, camera_target, light_dir, max_steps=1000):
    # bounds: [min_x, min_y, min_z, max_x, max_y, max_z]
    pixels = [[None] * height for _ in range(width)]
    view_dir = normalize(camera_target - camera_pos)
    right = normalize(cross(view_dir, [0, 1, 0]))
    up = cross(right, view_dir)
    fov_scale = math.tan(radians(60.0) / 2.0)

    for i in range(width):
        for j in range(height):
            ndc_x = (2.0 * (i + 0.5) / width) - 1.0
            ndc_y = 1.0 - (2.0 * (j + 0.5) / height)
            ray_dir = normalize(right * (ndc_x * fov_scale) + up * (ndc_y * fov_scale) + view_dir)
            hit = march_dda(camera_pos, ray_dir, voxel_grid, bounds)
            pixels[i][j] = hit

    for i in range(width):
        for j in range(height):
            hit = pixels[i][j]
            if hit is not None:
                color, position = hit
                normal = compute_normal_approx(position, voxel_grid)
                intensity = max(dot(normal, light_dir), 0.0)
                pixels[i][j] = (color * (0.5 + 0.5 * intensity), position)
            else:
                pixels[i][j] = ((0.0, 0.0, 0.0), camera_pos)
    return pixels

def march_dda(origin, direction, grid, bounds):
    # Initialize current cell and step direction
    curr = [math.floor(origin[0]), math.floor(origin[1]), math.floor(origin[2])]
    step = [1 if d >= 0 else -1 for d in direction]
    # Check initial cell
    if not (bounds[0] <= curr[0] < bounds[3] and bounds[1] <= curr[1] < bounds[4] and bounds[2] <= curr[2] < bounds[5]):
        return None
    if grid[curr[0], curr[1], curr[2]] is not None:
        return (grid[curr[0], curr[1], curr[2]].color, origin)
    # Compute t_max to next boundary for each axis
    t_max = [0.0, 0.0, 0.0]
    for i in range(3):
        if direction[i] != 0:
            t_max[i] = ((curr[i] + (1.0 if step[i] > 0 else 0.0)) - origin[i]) / direction[i]
        else:
            t_max[i] = float('inf')
    # DDA traversal
    for _ in range(10000):
        axis = 0
        if t_max[1] < t_max[axis]: axis = 1
        if t_max[2] < t_max[axis]: axis = 2
        t = t_max[axis]
        curr[axis] += step[axis]
        if not (bounds[0] <= curr[0] < bounds[3] and bounds[1] <= curr[1] < bounds[4] and bounds[2] <= curr[2] < bounds[5]):
            return None
        if grid[curr[0], curr[1], curr[2]] is not None:
            return (grid[curr[0], curr[1], curr[2]].color, origin + direction * t)
        if direction[axis] != 0:
            t_max[axis] += 1.0 / abs(direction[axis])
    return None

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0, 0, 0)

def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def compute_normal_approx(pos, grid):
    dx = (1 if grid[math.floor(pos[0])+1, math.floor(pos[1]), math.floor(pos[2])] is not None else 0) - (1 if grid[math.floor(pos[0])-1, math.floor(pos[1]), math.floor(pos[2])] is not None else 0)
    dy = (1 if grid[math.floor(pos[0]), math.floor(pos[1])+1, math.floor(pos[2])] is not None else 0) - (1 if grid[math.floor(pos[0]), math.floor(pos[1])-1, math.floor(pos[2])] is not None else 0)
    dz = (1 if grid[math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])+1] is not None else 0) - (1 if grid[math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])-1] is not None else 0)
    return normalize((dx, dy, dz))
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
*   **Limitations:**
    *   Lighting calculation for voxels is challenging due to normal estimation [S1, unofficial].
    *   Synchronous meshing in the Sparkle pipeline may introduce latency if volumes change frequently [S2].

## Background
The Voxel Rendering Pipeline encompasses several distinct implementations [S1, unofficial][S2][S3, unofficial]. The OpenGL-based GPU ray-tracing pipeline was developed as part of a thesis from the Federal University of Santa Catarina, aiming for a portable solution using OpenGL instead of CUDA [S1, unofficial]. The Sparkle Voxel Engine Architecture is part of the Sparkle game engine, designed for efficient voxel rendering with a focus on entity-component system integration [S2]. The GigaVoxels OpenGL Integration Pipeline was developed to facilitate the integration of the GigaVoxels level-of-detail technique into OpenGL scenes, improving interoperability with CUDA resources [S3, unofficial].

## Sources
[S1] UNIVERSIDADE FEDERAL DE SANTA CATARINA, https://repositorio.ufsc.br/bitstream/handle/123456789/202673/TCC.pdf?sequence=1&isAllowed=y, fetched 2026-10-24 (unofficial)
[S2] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
[S3] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
