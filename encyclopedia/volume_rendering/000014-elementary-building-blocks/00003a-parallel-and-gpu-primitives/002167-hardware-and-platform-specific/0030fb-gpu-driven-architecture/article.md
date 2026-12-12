# GPU-Driven Architecture

Also called: Compute shader driven rendering, GPU-Driven Rendering, GPU-Driven Rendering Pipeline, GPU-driven pipeline

## Overview
GPU-Driven Architecture is a rendering paradigm where visibility culling, command buffer generation, and the residency data structures are fully implemented on the GPU via compute shaders, minimizing CPU-GPU synchronization and CPU-side draw call overhead [S2, unofficial]. The CPU handles only high-level orchestration such as data streaming, memory management, and shader dispatch [S1, unofficial][S2, unofficial]. Unlike sibling methods that may rely on CPU-side culling or fixed-function pipelines, this approach shifts the decision logic of what to render to the GPU, allowing the CPU to avoid per-chunk frustum intersection checks and uniform uploads for every visible chunk [S2, unofficial].

## How it works
The method separates the rendering pipeline into two distinct phases: a GPU-driven visibility determination phase and a GPU-driven rendering phase, with the CPU acting as a dispatcher [S2, unofficial].

**Inputs and Outputs:**
*   **Input:** Scene data (chunks, bricks, octree nodes), camera parameters, and a list of visible/updated chunks [G].
*   **Output:** A command buffer containing indirect draw parameters and a rendered image [G].

**Data Structures:**
The architecture relies on specific buffers managed by the GPU [S2, unofficial]:
1.  **Culled Chunks Buffer:** Stores metadata for chunks determined to be visible [S2, unofficial]. Fields include:
    *   `data_ptr_offset`: Offset to the vertex/texture data in global memory [S2, unofficial].
    *   `scale`: Scaling factor for the chunk [S2, unofficial].
    *   `x, y, z`: Spatial coordinates of the chunk [S2, unofficial].
    *   `dominant_count`: Metadata for rendering logic (e.g., number of dominant voxels) [S2, unofficial].
2.  **Indirect Command Buffer:** Stores parameters for `glDrawArraysIndirect` or equivalent calls [S2, unofficial]. Fields include:
    *   `vertex_count`: Number of vertices to draw (e.g., $36$ or $18$ depending on pass index) [S2, unofficial].
    *   `instance_count`: Typically $1$ [S2, unofficial].
    *   `first_vertex`: Starting vertex index (e.g., `octant_id`) [S2, unofficial].
    *   `first_instance`: Starting instance index (typically $0$) [S2, unofficial].

**Steps:**
1.  **Culling:** Perform frustum culling and potentially HiZ (Hierarchical Z) culling to determine a boolean flag `should_draw` for every chunk [S2, unofficial].
2.  **Command Generation (Compute Shader):** For each chunk where `should_draw` is true, a compute shader writes the chunk metadata and indirect draw command parameters into the respective buffers [S2, unofficial]. The index $i$ for these buffers is calculated as $i = \text{base\_v} + p\_v$, where $\text{base\_v}$ is the base index and $p\_v$ is the parallel invocation index [S2, unofficial].
3.  **Dispatch:** The CPU dispatches the rendering shaders using the generated indirect command buffer [S1, unofficial][S2, unofficial]. The CPU does not perform per-chunk frustum intersection checks or uniform uploads for every visible chunk [S2, unofficial].
4.  **Rendering (Vertex Shader):** During rendering, the vertex shader retrieves chunk data using `gl_DrawID` (or equivalent) to access the metadata written in step 2 [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures matching the compute shader buffers [S2, unofficial]
class ChunkMetadata:
    data_ptr_offset: int
    scale: float
    x: int
    y: int
    z: int
    dominant_count: int

class IndirectCommand:
    vertex_count: int
    instance_count: int
    first_vertex: int
    first_instance: int

def generate_commands(chunks, base_v, pass_index):
    culled_chunks_voxels = [ChunkMetadata() for _ in range(len(chunks))]
    indirect_cmds = [IndirectCommand() for _ in range(len(chunks))]

    for p_v, chunk in enumerate(chunks):
        if chunk.should_draw:
            i = base_v + p_v

            culled_chunks_voxels[i].data_ptr_offset = chunk.draw_offset
            culled_chunks_voxels[i].scale = chunk.scale
            culled_chunks_voxels[i].x = chunk.x
            culled_chunks_voxels[i].y = chunk.y
            culled_chunks_voxels[i].z = chunk.z
            culled_chunks_voxels[i].dominant_count = chunk.dominant_count

            verts_per_block = 36 if pass_index == 2 else 18
            draw_count = 1

            indirect_cmds[i].vertex_count = draw_count * verts_per_block
            indirect_cmds[i].instance_count = 1
            indirect_cmds[i].first_vertex = chunk.octant_id
            indirect_cmds[i].first_instance = 0

    return culled_chunks_voxels, indirect_cmds

def cpu_orchestration(chunks_to_upload, chunks_to_remove, indirect_cmds):
    # The sources do not specify the exact API for data transfer or shader dispatch [G]
    for chunk in chunks_to_upload:
        pass
    for chunk in chunks_to_remove:
        pass
    # dispatch_compute_shader()
    # dispatch_render_shader_indirect(indirect_cmds)
```

**Parameters:**
*   **Global Cache Miss Limit:** A global limit on the number of recorded cache misses per frame is specified to keep buffer copies from the GPU to the CPU small [S1, unofficial].

**Edge Cases:**
*   **Empty Visible List:** If no chunks are visible, the indirect command buffer should be empty or contain zero-count commands to avoid unnecessary draw calls [G].
*   **Buffer Synchronization:** Care must be taken to ensure the CPU does not read the indirect command buffer before the compute shader has finished writing to it [G].

## Subtopics

### [CUDA Raymarching Pipeline](6713-cuda-raymarching-pipeline.md)
Fully implements residency octree and renderer on GPU, eliminating CPU-GPU transfer bottlenecks. Chosen when discrete GPU performance drops from CPU-to-GPU transfers and excessive draw calls are critical.

### [Custom GPU Architecture for Sphere Tracing](7147-custom-gpu-architecture-for-sphere-tracing.md)
Uses independent cores and a global double-ended queue instead of warp-based scheduling. Chosen when arbitrary thread spawning and termination are required over traditional SIMD lockstepping.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Minimizes CPU-GPU synchronization and CPU-side draw call overhead [S2, unofficial].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The specific implementation described in [S1, unofficial] integrates this architecture with a residency octree and mixed-resolution multi-volume renderer, emphasizing ray-guided data streaming. The approach in [S2, unofficial] demonstrates practical application in voxel-based rendering, utilizing compute shaders for visibility culling and indirect draw commands.

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Voxel rendering improvements, https://github.com/Doodle-Studios/limonite-client/issues/1, fetched 2026-10-26 (unofficial)
