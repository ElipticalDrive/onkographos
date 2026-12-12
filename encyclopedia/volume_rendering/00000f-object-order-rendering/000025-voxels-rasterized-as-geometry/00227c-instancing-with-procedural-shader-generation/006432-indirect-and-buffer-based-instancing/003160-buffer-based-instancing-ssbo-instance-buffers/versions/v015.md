# Buffer-Based Instancing (SSBO/Instance Buffers)
## Overview
Buffer-Based Instancing is a rendering technique that leverages GPU-accessible buffers (such as SSBOs, StructuredBuffers, or Uniform Buffers) to store per-instance data, allowing a single draw call to render many instances of a base geometry by dynamically looking up attributes in the vertex shader [G]. It solves the problem of managing large numbers of dynamic objects (like voxels) without the CPU overhead of generating unique geometry or issuing thousands of draw calls [G]. It differs from standard hardware instancing by using dynamic indexing into a buffer via `gl_InstanceID` (or `SV_InstanceID`) rather than relying on the fixed-function vertex attribute divisor mechanism, which allows for arbitrary data complexity but incurs higher latency due to the inability of the driver to inline or pre-fetch instance data [Hardware Instancing (Instance ID Lookup)](11005-hardware-instancing-instance-id-lookup.md).

## Shared principles
Builds on [Indirect and Buffer-Based Instancing](19066-indirect-and-buffer-based-instancing.md).

## Subtopics

### [Procedural Instancing for Voxel Blocks](1637-procedural-instancing-for-voxel-blocks.md)
Procedural instancing for voxel blocks replaces baked mesh geometry with a compact instance record per voxel, resolving position, color, and occlusion in the vertex shader using a shared cube template. It differs from standard hardware instancing by computing per-instance transformations and visibility flags dynamically within the vertex shader, allowing custom setup logic without CPU-side mesh generation. This method significantly reduces memory usage compared to baked geometries but increases vertex workload for dense layouts because it submits whole cubes and discards hidden faces in the shader.

### [Cube Rasterization via SSBO](2267-cube-rasterization-via-ssbo.md)
This method renders $N$ voxels as instances of a base unit cube geometry using a single draw call, where each instance is transformed by an offset and colored via a palette texture lookup. It rasterizes 3 faces of each cube per voxel using a large index buffer and a large SSBO containing voxel data. It is distinguished from point-sprite or ray-traced voxel methods by using explicit triangle geometry for exact cube shapes and procedural face culling based on camera orientation.

### [Instanced Voxel Renderer](4102-instanced-voxel-renderer.md)
The Instanced Voxel Renderer is a GPU-driven technique that packs shape instances into large Shader Storage Buffer Objects (SSBOs), groups them into spatial chunks, and renders them via instanced drawing with per-chunk frustum culling. It builds on [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md) by reconstructing geometry procedurally in the vertex shader from packed bit-fields rather than relying on standard vertex attributes. Unlike [Procedural Instancing for Voxel Blocks](1637-procedural-instancing-for-voxel-blocks.md), this method condenses irregular shapes into fixed-size arrays and uses indirect draw calls to manage variable face counts per chunk.

### [Hardware Instancing (Instance ID Lookup)](11005-hardware-instancing-instance-id-lookup.md)
Hardware Instancing is a rendering technique that draws many instances of a base geometry using a single draw call by utilizing a system-provided Instance ID to look up instance-specific data (such as transformation matrices) from a buffer within the vertex shader. Builds on [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md), this method relies on dynamic indexing into a buffer (Uniform Buffer, Texture Buffer, or regular vertex buffer) using the instance identifier rather than a second vertex buffer. It sets itself apart from Geometry Shader-based instancing by avoiding programmatic template descriptions and allowing arbitrary geometry complexity, while differing from standard instancing by incurring higher latency due to the inability of the driver to inline or pre-fetch instance data.

### [Per-Instance Attribute Buffering](12563-per-instance-attribute-buffering.md)
Per-Instance Attribute Buffering is a family of techniques for exposing per-instance data to the vertex program using three distinct hardware mechanisms. It differs from [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md) by utilizing dedicated GPU buffer types or vertex attribute divisors rather than dynamic SSBO lookups indexed by `gl_InstanceID` [G].

### [Voxel Instance Rendering with Structured Buffer](21207-voxel-instance-rendering-with-structured-buffer.md)
Voxel Instance Rendering with Structured Buffer renders dynamic voxel grids by treating individual voxels as instanced geometry, controlling visibility by setting instance scale to zero instead of rebuilding geometry buffers. It differs from per-voxel rendering by issuing a single draw call, trading off vertex shader overhead for reduced draw call frequency.

### Render to Vertex Buffer (R2VB) with PBO
- **Definition:** A technique using Vertex Buffer Objects (VBO) and the Render to Vertex Buffer (R2VB) extension, combined with Pixel Buffer Object (PBO) to load 2D texture values into VBOs, keeping data flow entirely on the GPU [S1, unofficial].
- **Usage:** Used in Buckets Texture construction and for the rendering stage [S1, unofficial].

## Background
The technique is rooted in the evolution of GPU-driven rendering, where the CPU offloads data management to the GPU [G]. The specific use of R2VB with PBO for keeping data flow on the GPU is described in the context of Buckets Texture construction and the rendering stage [S1, unofficial].

## Sources
[S1] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
