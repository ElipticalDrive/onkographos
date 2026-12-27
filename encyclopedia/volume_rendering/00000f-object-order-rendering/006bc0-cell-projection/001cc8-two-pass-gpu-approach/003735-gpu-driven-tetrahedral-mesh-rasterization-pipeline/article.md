# GPU-Driven Tetrahedral Mesh Rasterization Pipeline

Also called: Differentiable Tetrahedral Volume Rasterization, TetMeshRendererIntersection

## Overview
This method manages the rendering of tetrahedral meshes on the GPU by handling sorting algorithms, buffer creation for triangles and tetrahedra, and indirect draw/dispatch command setup [S1, unofficial]. It serves as the execution engine for the forward intersect raster pass, projecting tetrahedral mesh cells into triangles, sorting them back-to-front, and rasterizing them with back-to-front blending to compute volume color and opacity [S1, unofficial].

## How it works
**Inputs and Outputs:**
* **Input:** A tetrahedral mesh defined by vertices and cell connectivity [G].
* **Output:** A rendered image with accumulated color and opacity [G].

**Data Structures:**
The pipeline relies on several GPU buffers managed via Vulkan Memory Allocator (VMA) with `VMA_MEMORY_USAGE_GPU_ONLY` [S1, unofficial].
1. **UniformDataBuffer:** Created with usage `VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT` [S1, unofficial].
2. **TriangleCounterBuffer:** Created with usage `VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`; adds `VK_BUFFER_USAGE_TRANSFER_SRC_BIT` if `sortingAlgorithm` is `CPU_STD_SORT` [S1, unofficial].
3. **TriangleVertexPositionBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial]. Size: `maxNumVertices * sizeof(glm::vec4)`, where `maxNumVertices = maxNumTriangles * 3` [S1, unofficial].
4. **TriangleTetIndexBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial]. Size: `maxNumTriangles * sizeof(uint32_t)` [S1, unofficial].
5. **TetIndexBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial].
6. **TetVertexPositionBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial].
7. **DrawIndirectCommandBuffer / DispatchIndirectCommandBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT` [S1, unofficial].
8. **TriangleKeyValueBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial].
9. **TriangleVertexColorBuffer:** Created with usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def execute_pipeline(num_cells: int, block_size: int = 256) -> None:
    # 1. Triangle Generation Compute Pass
    clear_buffer(triangle_counter_buffer, 0)
    barrier(triangle_counter_buffer, 
            src_access=VK_ACCESS_TRANSFER_WRITE_BIT, 
            dst_access=VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            src_stage=VK_PIPELINE_STAGE_TRANSFER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    dispatch(triangle_gen_shader, workgroups_x=ceil(num_cells / block_size), workgroups_y=1, workgroups_z=1)
    barrier(triangle_vertex_position_buffer, 
            src_access=VK_ACCESS_SHADER_WRITE_BIT, 
            dst_access=VK_ACCESS_SHADER_READ_BIT,
            src_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    barrier(triangle_tet_index_buffer, 
            src_access=VK_ACCESS_SHADER_WRITE_BIT, 
            dst_access=VK_ACCESS_SHADER_READ_BIT,
            src_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)

    # 2. Indirect Command Initialization
    dispatch(init_indirect_cmd_shader, workgroups_x=1, workgroups_y=1, workgroups_z=1)
    barrier(draw_indirect_cmd_buffer, 
            src_access=VK_ACCESS_SHADER_WRITE_BIT, 
            dst_access=VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            src_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)
    barrier(dispatch_indirect_cmd_buffer, 
            src_access=VK_ACCESS_SHADER_WRITE_BIT, 
            dst_access=VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            src_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)

    # 3. Triangle Depth Computation Pass
    execute_indirect_dispatch(dispatch_indirect_cmd_buffer)
    barrier(triangle_key_value_buffer, 
            src_access=VK_ACCESS_SHADER_WRITE_BIT, 
            dst_access=VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            src_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 
            dst_stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)

    # 4. Rasterization Pass
    configure_graphics_pipeline(culling=False, front_face=CCW, color_write=True, depth_write=False, depth_test=False, blend_mode=BACK_TO_FRONT_PREMUL_ALPHA)
    bind_shaders(PI_SQRT, INV_PI_SQRT, SHOW_TET_QUALITY, USE_SHADING, BACK_TO_FRONT_BLENDING)
    bind_static_buffers(UniformDataBuffer, TriangleKeyValueBuffer, TriangleCounterBuffer, TriangleVertexPositionBuffer, TriangleTetIndexBuffer, TetIndexBuffer, TetVertexPositionBuffer)
    set_indirect_draw_buffer(DrawIndirectBuffer, sizeof(VkDrawIndirectCommand), indirect_draw_count=1)
    execute_indirect_draw()
```

**Parameters:**
* `BLOCK_SIZE`: 256 threads per workgroup [S1, unofficial].
* `sortingAlgorithm`: Enum determining sorting method; defaults to `CPU_STD_SORT` if `FUCHSIA_RADIX_SORT` is unavailable [S1, unofficial].
* `radixSortVkTarget`: Auto-detected target for `FUCHSIA_RADIX_SORT` based on physical device and subgroup properties [S1, unofficial].
* `blendMode`: `BACK_TO_FRONT_PREMUL_ALPHA` [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Boundaries:** The maximum number of triangles and vertices is pre-allocated based on the maximum possible count (`numCells * 3`) [S1, unofficial].
* **Precision:** The use of `glm::vec4` for vertex positions suggests 32-bit floating point precision [G]. Ensure depth computation handles potential precision issues near tetrahedron boundaries [G].
* **Degenerate Input:** If `tetMesh->getNumCells()` is zero, the pipeline should handle empty dispatches gracefully [G].

## Subtopics

### [Adjoint Intersect Raster Pass](7927-adjoint-intersect-raster-pass.md)
A backward pass that computes gradients for the forward tetrahedral rasterization to enable differentiable volume rendering. It sets apart from the forward pass by operating in a fragment shader with interlock mechanisms to safely accumulate gradient contributions, whereas the forward pass computes color accumulation. Choose it when gradients with respect to input parameters are required for differentiable training [G].

## Operating characteristics
Not given in the sources.

## Background
The implementation is based on a Vulkan-based renderer for tetrahedral meshes [S1, unofficial]. It leverages Vulkan for low-level GPU control and utilizes libraries like OpenVolumeMesh for mesh handling and Fuchsia Radix Sort for efficient sorting [S1, unofficial].

## Sources
[S1] GitHub - chrismile/DiffTetVR: Differentiable volume renderer for ..., https://github.com/chrismile/DiffTetVR, fetched 2026-10-28 (unofficial)
