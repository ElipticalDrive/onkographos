# Global Uniform Data Layout

Also called: App State Buffer, GlobalUniformData

## Overview
The Global Uniform Data Layout defines the memory layout for a GPU uniform buffer that transmits global rendering state—such as camera matrices, lighting parameters, and volume texture size—from the CPU to shaders [S1, unofficial]. It differs from sibling layouts like the [Camera Uniform Layout](3619-camera-uniform-layout.md) by aggregating lighting and material settings alongside camera data, and from the [Instance Data Layout](3992-instance-data-layout.md) by focusing on global frame state rather than per-object transforms [G].

## How it works
**Inputs and Outputs:**
- **Input:** CPU-side rendering parameters (camera pose, light positions, volume texture size, lighting flags).
- **Output:** A GPU-accessible memory buffer containing the packed data.

**Data Structures:**
The layout inherits a `Settings` struct, followed by `PointLight pointLights[MAX_LIGHTS]` (where `MAX_LIGHTS=1`), `int numberOfLights`, `glm::mat4 V` (view matrix), `glm::mat4 P` (projection matrix), `vec3 cameraPosition`, `uint32_t voxelTextureSize`, `int32_t state`, and `uint32_t padding[3]` [S1, unofficial].
- `Settings` fields: `indirectSpecularLight` (`bool`), `indirectDiffuseLight` (`bool`), `directLight` (`bool`), `shadows` (`bool`) [S1, unofficial].
- `PointLight` fields: `position` (`packed_float3`), `color` (`packed_float3`) [S1, unofficial].

**Numbered Steps:**
1. Pack CPU-side parameters into the contiguous memory layout defined above [G].
2. Upload the packed buffer to a GPU Uniform Buffer Object (UBO) or Shader Storage Buffer Object (SSBO) [G].
3. Bind the buffer to the appropriate shader stage (compute or fragment) for sampling [G].

**Formulas:**
Memory offsets for each field follow platform-specific alignment rules (e.g., `std140` in Vulkan/GLSL or Metal buffer blocks) [G]. The total buffer size $S_{\text{total}}$ is the sum of field sizes plus required padding: $S_{\text{total}} = \sum_{i} S_i + P$, where $S_i$ is the size of field $i$ and $P$ is alignment padding [G].

**Parameters:**
- `MAX_LIGHTS`: Integer, default 1 [S1, unofficial].
- `voxelTextureSize`: Unsigned 32-bit integer, representing the side length of the cubic volume texture.

**Edge Cases and Pitfalls:**
- **Alignment Mismatch:** If the CPU-side struct packing does not match the GPU shader's alignment rules, data will be read incorrectly. Explicit padding fields (like `padding[3]`) are often required to satisfy alignment constraints [G].
- **Matrix Transposition:** GLM matrices are column-major by default. If the shader expects row-major, transposition is required [G].
- **Light Count Bounds:** If `numberOfLights` exceeds `MAX_LIGHTS`, the shader must guard against out-of-bounds array access [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
MAX_LIGHTS = 1

def pack_global_uniform_data(settings_flags, point_lights, number_of_lights, view_matrix, proj_matrix, camera_pos, voxel_texture_size, state):
    # settings_flags: tuple of 4 bools
    # point_lights: list of (position_bytes, color_bytes)
    # view_matrix, proj_matrix: 4x4 column-major matrices (64 bytes each)
    # camera_pos: 3 floats (12 bytes)
    # Returns: bytes object representing the packed buffer
    buffer = bytearray()
    # 1. Settings (4 bools -> 4 bytes)
    buffer.extend(bytes(1 if f else 0 for f in settings_flags))
    # 2. PointLights array (MAX_LIGHTS=1)
    for pos, col in point_lights[:MAX_LIGHTS]:
        buffer.extend(pos if isinstance(pos, bytes) else bytes(pos)) # 12 bytes
        buffer.extend(col if isinstance(col, bytes) else bytes(col)) # 12 bytes
    # 3. numberOfLights
    buffer.extend(number_of_lights.to_bytes(4, 'little'))
    # 4. V (View matrix)
    buffer.extend(view_matrix if isinstance(view_matrix, bytes) else bytes(view_matrix)) # 64 bytes
    # 5. P (Projection matrix)
    buffer.extend(proj_matrix if isinstance(proj_matrix, bytes) else bytes(proj_matrix)) # 64 bytes
    # 6. cameraPosition
    buffer.extend(camera_pos if isinstance(camera_pos, bytes) else bytes(camera_pos)) # 12 bytes
    # 7. voxelTextureSize
    buffer.extend(voxel_texture_size.to_bytes(4, 'little'))
    # 8. state
    buffer.extend(state.to_bytes(4, 'little'))
    # 9. padding
    buffer.extend(b'\x00' * 12)
    return bytes(buffer)
```

## Subtopics

### [Camera Uniform Layout](3619-camera-uniform-layout.md)
The Camera Uniform Layout defines the memory layout and update protocol for the `CameraUniform` GPU buffer structure, which transmits camera pose, temporal state, and lighting parameters from the CPU to the volume rendering and shading shaders. It solves the problem of maintaining consistent reprojection history for temporal anti-aliasing (TAA) and lighting caches across frame boundaries, ensuring that cached shadow and ambient occlusion values can be correctly mapped from the previous frame to the current frame even when the camera moves or the world origin shifts. It is distinguished from generic camera matrices by its inclusion of explicit previous-frame basis vectors, world-voxel origin offsets, and specific flags controlling the validity of reprojection caches.

### [Instance Data Layout](3992-instance-data-layout.md)
Instance Data Layout is a tightly packed data structure used to pass instance-specific metadata (position, texture, tint, shape ID, orientation) to the GPU for instanced rendering of voxel shapes. It solves the problem of efficiently transferring per-instance attributes for dense grid rendering by minimizing padding and enabling direct memory mapping.

### [Appearance Frame Uniform Layout](12147-appearance-frame-uniform-layout.md)
The Appearance Frame Uniform Layout is a specific `std140` uniform buffer structure used in Vulkan-based voxel rendering to pass camera, lighting, and brush state data to fragment shaders. It solves the problem of efficiently packing heterogeneous uniform data (matrices, vectors, and large arrays) into a single buffer for per-frame updates [G]. It differs from sibling layouts like the [Camera Uniform Layout](3619-camera-uniform-layout.md) by including lighting and brush-specific fields, and from the [Instance Data Layout](3992-instance-data-layout.md) by focusing on global frame state rather than per-object transforms [G].

### [Uniform Buffer Object (UBO)](20844-uniform-buffer-object-ubo.md)
A Uniform Buffer Object (UBO) batches uniform data, such as matrices and vectors, into aligned memory blocks to reduce state change overhead. It differs from Shader Storage Buffer Objects (SSBOs) by having stricter storage limits and less flexible memory access patterns.

### WebGPU Uniform Buffer Packing
A variant layout for WebGPU/WGSL, using a `Float32Array` of size 64 (256 bytes). Indices: 0=width, 1=height, 2=time, 3=coverage, 4=cloudBottom, 5=cloudTop, 6=densityMultiplier, 7=maxSteps (via `Uint32View`), 8=lightSteps (via `Uint32View`), 9=stepSize, 10-11=padding, 12-14=sunDirection, 15=padding, 16-18=camPos, 19=padding, 20-35=invProj matrix, 36-51=invView matrix [S2, unofficial].

### ImageState Buffer Layout
A struct containing pointers to device memory. Fields: `accum_alpha` (`float*`, size $N=\text{width} \times \text{height}$), `n_contrib` (`uint32_t*`, size $N$), `ranges` (`uint2*`, size $N$) [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for buffer upload, assuming the buffer size is fixed and small [G].
- **Memory Complexity:** $O(1)$ relative to scene complexity, as it stores global state only [G].
- **Strengths:** Minimal CPU-GPU synchronization overhead; single draw call or dispatch can access all global parameters [G].
- **Limitations:** Limited by UBO size limits (e.g., 64 KB in Vulkan, but practical limits are much lower for frequent updates); not suitable for large per-voxel data [G].
- **When to use:** For global rendering parameters that change per-frame but are constant across all voxels/pixels [G].
- **When not to use:** For per-voxel data (use [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) or [Sparse Voxel Data Structures](21071-sparse-voxel-data-structures.md)) [G].

## Background
The layout is used in real-time voxel rendering pipelines, notably in Metal-based implementations like the VoxelConeTracingMetal repository [S1, unofficial]. It reflects standard GPU programming practices for passing shader constants via uniform buffers [G]. The layout reflects the requirements of a real-time renderer that needs to pass camera matrices, lighting data, and volume texture size to compute and fragment shaders [G].

## Sources
[S1] kakashidinho/VoxelConeTracingMetal, https://github.com/kakashidinho/VoxelConeTracingMetal, fetched 2026-10-26 (unofficial)
[S2] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S3] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
