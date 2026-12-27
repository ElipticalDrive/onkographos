# Tessellation-based Voxelization
Also called: VoxelizationByTessellationPass

## Overview
Tessellation-based Voxelization generates a 3D voxel grid from a triangle mesh by routing geometry through the hardware tessellation pipeline before rasterization [S1, unofficial]. It differs from fixed-function or CPU-based voxelizers by enabling adaptive triangle subdivision and displacement mapping during the generation phase [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A triangle mesh defined by an index buffer and vertex data [S1, unofficial].
- **Output:** A 3D voxel grid stored in a Unordered Access View (UAV) [S1, unofficial].

**Data Structures:**
The method relies on a Direct3D 12 pipeline layout named `PASS_VOXELIZE_TESS` [S1, unofficial]. The descriptor ranges are defined as follows:
- **Range 0:** Constant Buffer View (CBV), count 1, offset 0, flags `DATA_STATIC` [S1, unofficial].
- **Range 1:** Constant Buffer View (CBV), count 1, offset 0, flags `DATA_STATIC` [S1, unofficial].
- **Range 2:** Unordered Access View (UAV), count `numUAVs`, offset 0, flags `DATA_STATIC_WHILE_SET_AT_EXECUTE` [S1, unofficial].
- **Range 3:** Constant Buffer View (CBV), count 1, offset 0, flags `DATA_STATIC` [S1, unofficial].

**Numbered Steps:**
1. Bind the pipeline layout `PASS_VOXELIZE_TESS` with the descriptor ranges specified above [S1, unofficial].
2. Bind the pipeline state object configured with the vertex, hull, domain, and pixel shaders [S1, unofficial].
3. Set the primitive topology type to `CONTROL_POINT3_PATCHLIST` [S1, unofficial].
4. Force the instance count to 1 [S1, unofficial].
5. Execute the draw call `DrawIndexed(m_numIndices, instanceCount, 0, 0, 0)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def set_pipeline_layout(layout_name, ranges):
    # Binds the descriptor table for the given layout name
    pass

def set_shader(stage, shader_name):
    # Assigns the compiled shader bytecode to the specified pipeline stage
    pass

def set_primitive_topology(topology_type):
    # Configures the input assembler to interpret input data as the specified primitive type
    pass

def draw_indexed(index_count, instance_count, start_index, base_vertex, start_instance):
    # Dispatches the draw command to the GPU with the given parameters
    pass

def execute_tessellation_voxelization(num_indices, num_uavs):
    # 1. Bind pipeline layout with descriptor ranges
    ranges = {
        0: {"type": "CBV", "count": 1, "offset": 0, "flags": "DATA_STATIC"},
        1: {"type": "CBV", "count": 1, "offset": 0, "flags": "DATA_STATIC"},
        2: {"type": "UAV", "count": num_uavs, "offset": 0, "flags": "DATA_STATIC_WHILE_SET_AT_EXECUTE"},
        3: {"type": "CBV", "count": 1, "offset": 0, "flags": "DATA_STATIC"}
    }
    set_pipeline_layout("PASS_VOXELIZE_TESS", ranges)
    
    # 2. Bind shader stages
    set_shader("VS", "VS_TRI_PROJ_TESS")
    set_shader("HS", "HS_TRI_PROJ")
    set_shader("DS", "DS_TRI_PROJ")
    set_shader("PS", "PS_TRI_PROJ")
    
    # 3. Set primitive topology
    set_primitive_topology("CONTROL_POINT3_PATCHLIST")
    
    # 4. Force instance count to 1
    instance_count = 1
    
    # 5. Execute draw call
    draw_indexed(index_count=num_indices, instance_count=instance_count, start_index=0, base_vertex=0, start_instance=0)
```

**Parameters and Edge Cases:**
- `m_numIndices`: The index count passed to the draw call [S1, unofficial].
- `numUAVs`: The count of UAV descriptors in the pipeline layout range 2 [S1, unofficial].
- **Edge Cases:** The method requires the underlying graphics API to support patch-based primitive topologies and tessellation stages [S1, unofficial]. Precision issues may arise if the tessellation factor is not appropriately scaled to the target voxel grid resolution [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Enables adaptive density and displacement mapping during generation [S1, unofficial].
- **Limitations:** Not given in the sources.

## Background
The method is implemented in the `VoxelizerX` project, an unofficial Direct3D 12 voxelization sample [S1, unofficial].

## Sources
[S1] StarsX/VoxelizerX12, https://github.com/StarsX/VoxelizerX12, fetched 2026-10-27 (unofficial)
