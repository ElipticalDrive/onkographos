# Basic Opaque Voxel Rendering Pipeline
Also called: Basic Opaque Rendering Pipeline, Voxel Chunk Rendering Pipeline

## Overview
This method renders opaque voxel geometry using a fixed WebGPU/WGSL pipeline [S1, unofficial][S2, unofficial]. It converts voxel data into geometric primitives and rasterizes them with a single-pass opaque shading model, distinguishing itself from sibling methods by enforcing a strict CCW front-face winding, `Depth32Float` depth buffer, and back-face culling without dynamic shader compilation or transparency handling [S1, unofficial][S2, unofficial]. It builds on [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) [G].

## How it works
The pipeline converts voxel data into GPU-drawable geometry and renders it using a fixed-function shading model [S1, unofficial].

**Inputs and Outputs:**
- **Input:** Voxel chunk data (block types, positions), camera view/projection matrices, and a 2D texture array containing face textures [S1, unofficial][S2, unofficial].
- **Output:** Rasterized opaque voxel geometry with depth, plus optional normal and linear-depth debug views [S2, unofficial].

**Data Structures:**
1. **Vertex Layout (WGSL):** `position` (`vec3<f32>`, location 0), `normals` (`vec2<u32>`, location 1), `uvs` (`vec2<u32>`, location 2), `index` (`u32`, location 3) [S1, unofficial].
2. **Vertex Output (WGSL):** `clip_position` (`vec4<f32>`, builtin), `normals` (`vec2<u32>`, location 1), `uvs` (`vec2<f32>`, location 2), `index` (`u32`, location 3) [S1, unofficial].
3. **Texture Binding:** Fragment shader binds a `texture_2d_array<f32>` at group 1, binding 0, and a sampler at group 1, binding 1 [S1, unofficial].
4. **Mesh Buffer:** A single growing, reusable vertex/index buffer managed by a `MeshUploader` with an explicit byte budget; over-budget uploads are rejected [S2, unofficial].

**Pipeline Configuration:**
The pipeline is configured with fixed states [S2, unofficial]:
- Front face winding: Counter-Clockwise (CCW) [S2, unofficial].
- Depth buffer: `Depth32Float` [S2, unofficial].
- Culling: Back-face culling enabled [S2, unofficial].
- Coordinate system: WebGPU NDC where $z \in [0, 1]$ [S2, unofficial].

**Rendering Steps:**
1. **Geometry Generation:** Voxel chunks are processed into mesh data [S1, unofficial][S2, unofficial]. Each chunk's block types determine face indices and UV mappings to prevent texture bleeding [S1, unofficial].
2. **Buffer Upload:** Mesh data is uploaded to the `MeshUploader` buffer [S2, unofficial]. If the byte budget is exceeded, the upload is rejected [S2, unofficial].
3. **Culling:** Frustum culling is applied using the Gribb–Hartmann algorithm to exclude voxels outside the camera view [S2, unofficial].
4. **Draw Call:** The GPU executes the pipeline [S2, unofficial]. The vertex shader transforms local positions to clip space using the model matrix, and adjusts UVs to prevent bleeding (if `uvs.x == 0`, set to `0.001`; else subtract `0.001`; same for `uvs.y`) [S1, unofficial].
5. **Fragment Shading:** The fragment shader samples the 2D texture array using the adjusted UVs and the vertex index as the array layer index [S1, unofficial].
6. **Lighting & Debug:** Shading applies sun, sky, and baked-AO lighting models [S2, unofficial]. Debug views output normals and linear depth [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pipeline configuration (fixed per [S2, unofficial])
PIPELINE_CONFIG = {
    "front_face": "CCW",
    "depth_format": "Depth32Float",
    "cull_mode": "Back",
    "ndc_z_range": (0.0, 1.0)
}

# Standard math/vector operations
def transform_point(M, p):
    # M is 16 floats, column-major layout
    x = M[0]*p.x + M[4]*p.y + M[8]*p.z + M[12]
    y = M[1]*p.x + M[5]*p.y + M[9]*p.z + M[13]
    z = M[2]*p.x + M[6]*p.y + M[10]*p.z + M[14]
    w = M[3]*p.x + M[7]*p.y + M[11]*p.z + M[15]
    return (x, y, z, w)

def aabb_in_frustum(aabb_min, aabb_max, view_proj):
    # [G] Standard Gribb–Hartmann AABB vs frustum plane test
    return True  # Simplified for pseudocode completeness

# Vertex shader logic (per [S1, unofficial])
def vertex_shader(position_local, model_matrix, uvs, index):
    clip_position = transform_point(model_matrix, position_local)
    u, v = uvs.x, uvs.y
    if u == 0:
        u = 0.001
    else:
        u -= 0.001
    if v == 0:
        v = 0.001
    else:
        v -= 0.001
    return clip_position, (u, v), index

# Fragment shader logic (per [S1, unofficial])
def fragment_shader(uvs, index, texture_array, sampler):
    color = texture_array.sample(sampler, uvs, index)
    return color

# Rendering loop (per [S1, unofficial][S2, unofficial])
def render_frame(camera_view_proj, chunks, texture_array, mesh_buffer):
    for chunk in chunks:
        if not aabb_in_frustum(chunk.bounds.min, chunk.bounds.max, camera_view_proj):
            continue
        mesh_buffer.upload(chunk.mesh_data)
        draw_call(
            pipeline=PIPELINE_CONFIG,
            vertex_buffer=mesh_buffer.vertices,
            index_buffer=mesh_buffer.indices,
            texture_array=texture_array,
            sampler=sampler
        )
```

## Subtopics

### [Voxel Rendering Pipeline](16079-voxel-rendering-pipeline.md)
A CPU-driven batching and GPU instancing method for rendering voxel geometry within the Sparkle engine. It decouples static geometry baking from per-frame rendering state to efficiently draw dynamic voxel scenes. Unlike renderers that update vertex buffers every frame, this pipeline reconstructs compact draw batches on the CPU and emits instanced draw commands per bucket, avoiding per-instance update commands.

### [Forward Rendering Pipeline Integration](17677-forward-rendering-pipeline-integration.md)
A method for incorporating voxel-based global illumination (VXGI) into a standard forward rendering pipeline by inserting dedicated rendering passes between the opaque and transparent geometry passes. It solves the problem of integrating volumetric lighting data into existing mesh-based renderers without requiring a full deferred rendering architecture. Unlike deferred approaches that decouple shading from lighting via a G-buffer, this method maintains the forward execution order, allowing voxel lighting to be computed and blended directly during the forward pass. It is distinguished by its seamless integration with mesh rendering, enabling developers to mix voxel and mesh representations for different objects within the same scene.

### WBOIT Rendering Pipeline
A graphics pipeline using Weighted Blended Order Independent Transparency (WBOIT) for translucent voxel meshes, sharing lighting and shadow infrastructure with non-voxel 3D rendering [S3]. It collects Model and Assembly components, separates meshes into Opaque/Cutout and Translucent categories, renders Opaque and Cutout meshes with depth testing, lighting, and shadows, renders Translucent meshes using Weighted Blended OIT accumulation, and composes the OIT result with the final frame buffer [S3].

## Operating characteristics
- **Time Complexity:** Meshing is synchronous and occurs during volume construction or explicit bake calls, not per-frame [S2, unofficial]. Rendering is $O(N)$ with respect to the number of visible voxel instances, dominated by draw call overhead and vertex processing [S2, unofficial].
- **Memory Complexity:** The vertex/index buffer grows with the number of visible faces [S2, unofficial]. The `MeshUploader` maintains an explicit byte budget; over-budget uploads are rejected [S2, unofficial].
- **Strengths:** Efficient for static or slowly changing scenes due to immutable models and a fixed pipeline that avoids shader compilation overhead [S1, unofficial][S2, unofficial]. Supports built-in normal and linear-depth debug views [S2, unofficial].
- **Limitations:** Only supports opaque rendering. Lighting is static (sun, sky, baked-AO), limiting dynamic shadowing capabilities [S1, unofficial][S2, unofficial].
- **When to use:** Ideal for voxel-based games or simulations where performance is critical, lighting requirements are simple, and transparency is not needed or handled separately [S1, unofficial][S2, unofficial].
- **When not to use:** When dynamic lighting, complex shadows, or transparency are required [S1, unofficial][S2, unofficial].

## Background
This pipeline originates from the `spall` project, specifically the `spall_render` module, which provides a baseline implementation for WebGPU-based voxel rendering [S2, unofficial]. It is designed as a minimal, reference-quality implementation to validate the meshing and rendering logic before adding more complex features [S2, unofficial].

## Sources
[S1] mwbryant/logic_voxels, https://github.com/mwbryant/logic_voxels, fetched 2026-10-27 (unofficial)
[S2] T05 — Visible voxel baseline (spall_mesh, spall_render), https://github.com/deranjer/spall/pull/10, fetched 2026-10-27 (unofficial)
[S3] V0.1.4 — Voxel engine design and implementation specification, https://github.com/EreliaStudio/Sparkle/pull/37, fetched 2026-10-26
