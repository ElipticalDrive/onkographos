# Indirect and Buffer-Based Instancing


## Overview
This family decouples the definition of instance data and the issuance of draw commands from the CPU, allowing the GPU to manage large numbers of dynamic objects (such as voxels) efficiently [G]. It solves the high CPU overhead and driver latency associated with issuing thousands of individual draw calls [S1, unofficial]. Unlike standard hardware instancing which relies on CPU-provided instance counts and fixed divisors, this approach uses GPU-accessible buffers for data and indirect commands for execution, enabling compute-driven or dynamic batching [G].

## Shared principles
The family relies on the GPU's ability to iterate over a base geometry and apply per-instance attributes defined in a buffer [G]. The core mechanism involves:
1. **Base Geometry:** A single mesh (e.g., a voxel cube) is defined with vertices and indices [G].
2. **Instance Data Buffer:** A GPU-accessible buffer (e.g., `StructuredBuffer`, `SSBO`, or VBO) stores per-instance parameters [G].
3. **Instanced Draw Call:** A specific API call (e.g., `gl.drawElementsInstanced`, `Graphics.DrawMeshInstancedIndirect`) is used [G]. This call takes the base geometry, the instance buffer, and an instance count [G].
4. **Vertex Shader Processing:** The vertex shader accesses the instance data using a built-in instance ID (e.g., `gl_InstanceID` or `unity_InstanceID`) to transform the base vertex position into world space [G].

## Subtopics

### [Indirect Draw Argument Setting](2418-indirect-draw-argument-setting.md)
Indirect Draw Argument Setting decouples draw call issuance from the CPU by storing command parameters in a GPU-accessible buffer, allowing the GPU to execute multiple draw operations in a single API call. It solves the problem of high driver overhead and CPU bottlenecks associated with issuing thousands of individual draw calls for fragmented geometry, such as voxel chunks. Unlike standard hardware instancing which applies per-instance attributes to a base mesh, this method manages a pool of fixed-size vertex buckets and uses indirect commands to batch them, reducing state changes and simplifying memory management for procedural meshing. See [Indirect Draw Argument Setting](2418-indirect-draw-argument-setting.md).

### [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md)
Buffer-Based Instancing leverages GPU-accessible buffers (such as SSBOs, StructuredBuffers, or Uniform Buffers) to store per-instance data, allowing a single draw call to render many instances of a base geometry by dynamically looking up attributes in the vertex shader. It solves the problem of managing large numbers of dynamic objects (like voxels) without the CPU overhead of generating unique geometry or issuing thousands of draw calls. It differs from standard hardware instancing by using dynamic indexing into a buffer via `gl_InstanceID` (or `SV_InstanceID`) rather than relying on the fixed-function vertex attribute divisor mechanism, which allows for arbitrary data complexity but incurs higher latency due to the inability of the driver to inline or pre-fetch instance data [Hardware Instancing (Instance ID Lookup)](11005-hardware-instancing-instance-id-lookup.md). See [Buffer-Based Instancing (SSBO/Instance Buffers)](6501-buffer-based-instancing-ssbo-instance-buffers.md).

### [Hardware Instancing via Draw Calls](16221-hardware-instancing-via-draw-calls.md)
Hardware instancing renders multiple copies of a base geometry (such as a voxel cube) with distinct per-instance attributes (position, scale, color, or transformation matrices) using a single draw call. It solves the high CPU overhead and state-change costs associated with rendering thousands of static objects individually by batching geometry and attribute updates. It sets itself apart from standard object-order rendering by eliminating per-object draw calls, and from indirect instancing by relying on explicit draw calls with a fixed instance count provided by the CPU rather than compute-driven dispatch. See [Hardware Instancing via Draw Calls](16221-hardware-instancing-via-draw-calls.md).

### Shader Constant Instancing
- **Definition:** A batching technique using shader instancing to render multiple trile instances efficiently, chosen because it is the common baseline for all Shader Model 2 and above GPUs [S1, unofficial].
- **Step:** Each level has a trile set containing a restricted number of different trile templates. Level indexes integer 3D grid positions with elements of that trile set [S1, unofficial]. Every instance of a template trile shares geometry, texture and collision information [S1, unofficial].
- **Parameter:** Maximum instances per batch: 237 [S1, unofficial].
- **Layout:** Instance information (rotation, offset) is stored as vertex shader constants [S1, unofficial].

## Background
The technique originated from the development of *Fez*, where standard indexed primitive rendering proved unplayable due to draw call overhead [S1, unofficial]. The developers identified that fewer, bigger draw calls were key to 3D performance, leading to the adoption of shader instancing as the common baseline for Shader Model 2 and above GPUs [S1, unofficial]. This approach provided excellent performance on older hardware, current-gen GPUs, and consoles [S1, unofficial].

## Sources
[S1] Behind Fez : Trixels (part two) – The Instruction Limit, https://theinstructionlimit.com/behind-fez-trixels-part-two, fetched 2026-10-28 (unofficial)
