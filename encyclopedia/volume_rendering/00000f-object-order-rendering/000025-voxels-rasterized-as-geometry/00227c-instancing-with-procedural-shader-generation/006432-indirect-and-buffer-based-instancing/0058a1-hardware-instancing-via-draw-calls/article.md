# Hardware Instancing via Draw Calls


## Overview
Hardware instancing renders multiple copies of a base geometry (such as a voxel cube) with distinct per-instance attributes (position, scale, color, or transformation matrices) using a single draw call [G]. It solves the high CPU overhead and state-change costs associated with rendering thousands of static objects individually by batching geometry and attribute updates [G]. It sets itself apart from standard object-order rendering by eliminating per-object draw calls, and from indirect instancing by relying on explicit draw calls with a fixed instance count provided by the CPU rather than compute-driven dispatch [G].

## Shared principles
The family relies on the GPU's ability to iterate over a base geometry and apply per-instance attributes defined in a buffer [G]. The core mechanism involves:
1. **Base Geometry:** A single mesh (e.g., a voxel cube) is defined with vertices and indices [G].
2. **Instance Data Buffer:** A GPU-accessible buffer (e.g., `StructuredBuffer`, `SSBO`, or VBO) stores per-instance parameters [G].
3. **Instanced Draw Call:** A specific API call (e.g., `gl.drawElementsInstanced`, `Graphics.DrawMeshInstancedIndirect`) is used [G]. This call takes the base geometry, the instance buffer, and an instance count [G].
4. **Vertex Shader Processing:** The vertex shader accesses the instance data using a built-in instance ID (e.g., `gl_InstanceID` or `unity_InstanceID`) to transform the base vertex position into world space [G].

## Subtopics

### [GPU Instancing with Indirect Draw Calls](2205-gpu-instancing-with-indirect-draw-calls.md)
Renders large numbers of identical meshes by issuing a single draw call that reads instance counts and parameters from a GPU-accessible buffer, allowing the GPU to generate draw commands itself. This offloads command generation from the CPU, reducing overhead and enabling millions of instances in a single API call.

### [WebGL 2 Hardware Instancing](3152-webgl-2-hardware-instancing.md)
Sends a single primitive to the GPU and executes `gl.drawElementsInstanced` to render hundreds of thousands of copies simultaneously. It bypasses CPU bottlenecks by packing translation, scaling, and color data into flat `Float32Arrays` and uploading them to the GPU, allowing the vertex shader to apply per-instance transformations. It sets itself apart from standard instancing by often utilizing specific attribute layouts for voxel-like data (e.g., separate scale and position attributes) rather than full transformation matrices, and differs from indirect draw calls by relying on a fixed instance count provided directly by the CPU.

### [Instanced Rendering](13354-instanced-rendering.md)
Draws multiple copies of a base geometry with different per-instance attributes using a single draw call. It solves the high CPU overhead and state change costs associated with rendering thousands of static objects individually. It sets itself apart from standard object-order rendering by batching geometry and attribute updates, and from indirect instancing by relying on explicit draw calls rather than compute-driven dispatch.

### [GPU Instancing with Layered Offset for Volume Clouds](20778-gpu-instancing-with-layered-offset-for-volume-clouds.md)
Renders volumetric cloud appearance by using GPU instancing to draw multiple vertically offset layers of a base mesh, where each layer uses distinct noise sampling parameters to simulate depth and thickness. It differs from ray-marching or parallax mapping by relying on discrete geometric layers with per-instance shader property variations to create a 3D noise-based volume effect.

### GPU Instancing for Horizon Entities
- **Definition:** A technique to reduce CPU overhead from entity management by using true GPU instancing with an instance buffer and compute shader for frustum, occlusion, and distance tests [S1, unofficial].
- **Step:** In flight: one mesh per region tile per stage [S1, unofficial].
- **Number:** Measured on the chain merge before batching: 88k horizon entities gave 5 fps at 4.5 M triangles and 16 fps at 240 k triangles, showing per-entity CPU work (visibility ranges, transform propagation, extraction) was the bound, not triangles [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Simplify cached fine chunks far from the camera into a mid-detail surface, https://github.com/aaronsb/dwarf-eye/issues/10, fetched 2026-10-26 (unofficial)
