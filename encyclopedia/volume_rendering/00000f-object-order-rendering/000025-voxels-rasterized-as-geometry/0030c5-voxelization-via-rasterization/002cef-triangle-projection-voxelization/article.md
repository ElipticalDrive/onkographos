# Triangle Projection Voxelization
Also called: Union-based Voxelization, VoxelizationByUnionPass

## Overview
Triangle Projection Voxelization renders triangle meshes into a voxel grid using a union-based approach to resolve coverage overlaps [S1, unofficial]. It differs from sibling rasterization methods by binding a dedicated pipeline layout and using a fixed `instanceCount` of 3 per triangle during the draw call to populate the voxel unordered access views (UAVs) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Triangle mesh index count (`m_numIndices`), voxel grid dimensions, and a boolean `depthPeel` flag [S1, unofficial].
*   Output: A voxel grid stored in a UAV array [S1, unofficial].

**Data Structures:**
The method uses a pipeline layout `PASS_VOXELIZE_UNION` with three descriptor ranges [S1, unofficial]. Range 0 is a Constant Buffer View (CBV) with count 1, offset 0, and flags `DATA_STATIC` [S1, unofficial]. Range 1 is a CBV with count 1, offset 0, and flags `DATA_STATIC` [S1, unofficial]. Range 2 is a UAV array with count `numUAVs`, offset 0, and flags `DATA_STATIC_WHILE_SET_AT_EXECUTE` [S1, unofficial]. Shader stages are bound as 0:VS, 1:PS, 2:PS [S1, unofficial].

**Steps:**
1.  Reset the command allocator and command list for the current frame [S1, unofficial].
2.  Bind the descriptor heap containing CBV/SRV/UAV descriptors [S1, unofficial].
3.  Transition the render target resource to the `RENDER_TARGET` state using a resource barrier [S1, unofficial].
4.  Clear the render target view (if not in solid mode) and the depth stencil view [S1, unofficial].
5.  Select the pipeline configuration based on the voxelization method and `depthPeel` flag: set layout index to `PASS_VOXELIZE_UNION`, set pipeline index to `PASS_VOXELIZE_UNION_SOLID` if `depthPeel` is true, otherwise `PASS_VOXELIZE_UNION`, and set `instanceCount` to 3 [S1, unofficial].
6.  Bind the pipeline state using vertex shader `VS_TRI_PROJ_UNION` and pixel shader `PS_TRI_PROJ_UNION` [S1, unofficial].
7.  Execute `DrawIndexed(m_numIndices, instanceCount, 0, 0, 0)` to rasterize triangles into the voxel grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants from source
TRI_PROJ_UNION = 0
PASS_VOXELIZE_UNION = 0
PASS_VOXELIZE_UNION_SOLID = 1
CBV_SRV_UAV_HEAP = 0
CLEAR_COLOR = 0.0
VS_TRI_PROJ_UNION = "VS_TRI_PROJ_UNION"
PS_TRI_PROJ_UNION = "PS_TRI_PROJ_UNION"

def setup_frame(command_list, frame_index):
    allocator = get_command_allocator(frame_index)
    allocator.reset()
    command_list.reset(allocator, None)
    descriptor_heap = get_descriptor_heap(CBV_SRV_UAV_HEAP)
    command_list.set_descriptor_heaps([descriptor_heap])
    render_target = get_render_target(frame_index)
    barriers = render_target.create_resource_barrier(state="RENDER_TARGET")
    command_list.apply_barriers(barriers)
    if not solid:
        command_list.clear_render_target(render_target.rtv, [CLEAR_COLOR, 0.0])
    command_list.clear_depth_stencil(render_target.dsv, 1.0)

def configure_tri_proj_union_pass(vox_method, depth_peel):
    if vox_method == TRI_PROJ_UNION:
        layout_idx = PASS_VOXELIZE_UNION
        pipe_idx = PASS_VOXELIZE_UNION_SOLID if depth_peel else PASS_VOXELIZE_UNION
        instance_count = 3
        return layout_idx, pipe_idx, instance_count
    return None, None, None

def execute_voxelization(command_list, voxelizer, solid, vox_method, frame_index):
    setup_frame(command_list, frame_index)
    layout_idx, pipe_idx, instance_count = configure_tri_proj_union_pass(vox_method, True)
    command_list.bind_pipeline_state(pipe_idx, VS_TRI_PROJ_UNION, PS_TRI_PROJ_UNION)
    command_list.draw_indexed(m_numIndices, instance_count, 0, 0, 0)
```

**Parameters:**
*   `instanceCount`: Fixed at 3 for this method [S1, unofficial].
*   `m_numIndices`: The number of indices in the triangle mesh [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources [S1, unofficial].

## Subtopics

### [Axis-Aligned Projection via Face Normal](5925-axis-aligned-projection-via-face-normal.md)
Projects triangles onto the 2D plane aligned with the world axis most perpendicular to the face normal to minimize distortion. Chooses the optimal axis per triangle rather than a fixed global axis. Use when minimizing projection artifacts is critical.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method originates from the VoxelizerX12 project, a DirectX 12 voxelization implementation [S1, unofficial]. The specific implementation details are derived directly from the project's source code [S1, unofficial].

## Sources
[S1] StarsX/VoxelizerX12, https://github.com/StarsX/VoxelizerX12, fetched 2026-10-27 (unofficial)
