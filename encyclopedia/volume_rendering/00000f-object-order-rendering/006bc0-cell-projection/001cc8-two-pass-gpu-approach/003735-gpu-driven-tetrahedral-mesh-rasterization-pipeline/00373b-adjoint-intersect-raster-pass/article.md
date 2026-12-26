# Adjoint Intersect Raster Pass

Also called: Backward Intersect Raster Pass

## Overview
The Adjoint Intersect Raster Pass is a backward pass that computes gradients for the forward tetrahedral rasterization to enable differentiable volume rendering [S1, unofficial]. It operates in a fragment shader with interlock mechanisms to safely accumulate gradient contributions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Geometric and camera data buffers: `UniformDataBuffer`, `TriangleKeyValueBuffer`, `TriangleCounterBuffer` (optional), `TriangleVertexPositionBuffer`, `TriangleTetIndexBuffer`, `TetIndexBuffer`, `TetVertexPositionBuffer`, and either `TetVertexColorBuffer` or `TetCellColorBuffer` [S1, unofficial].
- **Outputs:** Gradient buffers for tetrahedral cell or vertex colors, updated via atomic additions [S1, unofficial].

**Data Structures:**
The `DrawIndirectBuffer` contains a single `VkDrawIndirectCommand` structure with a size of `sizeof(VkDrawIndirectCommand)` and an indirect draw count of 1 [S1, unofficial].

**Steps:**
1. **Extension Check:** Verify that the device supports `VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME`; throw an error if unsupported [S1, unofficial].
2. **Shader Configuration:** Load shaders with preprocessor defines `BACKWARD_PASS`, `PI_SQRT`, and `INV_PI_SQRT` [S1, unofficial].
3. **Atomic Support Check:** If the hardware feature `shaderBufferFloat32AtomicAdd` is supported, add the define `SUPPORT_BUFFER_FLOAT_ATOMIC_ADD` and set the GLSL extension string to `"GL_EXT_shader_atomic_float;GL_EXT_control_flow_attributes"` [S1, unofficial].
4. **Buffer Binding:** Bind the static buffers listed in Inputs [S1, unofficial].
5. **Pipeline Configuration:** Disable culling, set front face to Counter-Clockwise (CCW), disable color write, disable depth write and depth test, and set blend mode to OVERWRITE [S1, unofficial].
6. **Execution:** Issue an indirect draw call using the `DrawIndirectBuffer` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adjoint_intersect_raster_pass(device_extensions, device_features, buffers):
    # Step 1: Check extension support
    if "VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME" not in device_extensions:
        raise RuntimeError("VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME is required")

    # Step 2 & 3: Configure shader defines and extensions
    defines = ["BACKWARD_PASS", "PI_SQRT", "INV_PI_SQRT"]
    glsl_extensions = ""
    if device_features.shader_buffer_float32_atomic_add:
        defines.append("SUPPORT_BUFFER_FLOAT_ATOMIC_ADD")
        glsl_extensions = "GL_EXT_shader_atomic_float;GL_EXT_control_flow_attributes"

    # Step 4: Bind static buffers
    # Binds UniformDataBuffer, TriangleKeyValueBuffer, TriangleCounterBuffer (optional),
    # TriangleVertexPositionBuffer, TriangleTetIndexBuffer, TetIndexBuffer,
    # TetVertexPositionBuffer, TetVertexColorBuffer or TetCellColorBuffer
    # Source does not specify exact descriptor set binding logic
    for buf in buffers:
        pass

    # Step 5: Configure pipeline state
    pipeline_state = {
        "culling": False,
        "front_face": "CCW",
        "color_write": False,
        "depth_write": False,
        "depth_test": False,
        "blend_mode": "OVERWRITE"
    }
    # Source does not specify exact pipeline creation logic
    pass

    # Step 6: Set indirect draw buffer and execute
    # VkDrawIndirectCommand is 20 bytes on standard Vulkan implementations
    INDIRECT_COMMAND_SIZE = 20
    draw_indirect_buffer = allocate_buffer(size=INDIRECT_COMMAND_SIZE, count=1)
    # Source does not specify exact indirect draw invocation logic
    pass

def allocate_buffer(size, count):
    return {"data": bytearray(size * count), "size": size, "count": count}
```

**Parameters:**
- `VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME`: Required for fragment shader interlock to safely handle concurrent writes in the adjoint pass [S1, unofficial].
- `shaderBufferFloat32AtomicAdd`: Hardware feature flag that enables `SUPPORT_BUFFER_FLOAT_ATOMIC_ADD` and `GL_EXT_shader_atomic_float` extension for atomic float operations in the backward pass [S1, unofficial].

**Edge Cases and Pitfalls:**
- Missing `VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME` causes a runtime error [S1, unofficial].
- If `shaderBufferFloat32AtomicAdd` is not supported, the atomic float extensions are not enabled, which may prevent gradient accumulation [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** The pass binds multiple static buffers for geometry and color data (`UniformDataBuffer`, `TriangleKeyValueBuffer`, `TriangleCounterBuffer`, `TriangleVertexPositionBuffer`, `TriangleTetIndexBuffer`, `TetIndexBuffer`, `TetVertexPositionBuffer`, `TetVertexColorBuffer` or `TetCellColorBuffer`) and uses a `DrawIndirectBuffer` sized to `sizeof(VkDrawIndirectCommand)` with a count of 1 [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Enables differentiable volume rendering by computing gradients for the forward pass [S1, unofficial].
- **Limitations:** Requires specific Vulkan extensions (`VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME`) and hardware features (`shaderBufferFloat32AtomicAdd`) [S1, unofficial].
- **When to use:** When implementing differentiable volume rendering with tetrahedral meshes [S1, unofficial].
- **When not to use:** When hardware does not support the required Vulkan extensions or atomic float operations [S1, unofficial].

## Background
The pass is implemented in a Vulkan-based differentiable volume renderer [S1, unofficial]. It was developed to enable gradient computation through the rasterization process, allowing for optimization of volume rendering parameters [S1, unofficial].

## Sources
[S1] GitHub - chrismile/DiffTetVR: Differentiable volume renderer for ..., https://github.com/chrismile/DiffTetVR, fetched 2026-10-28 (unofficial)
