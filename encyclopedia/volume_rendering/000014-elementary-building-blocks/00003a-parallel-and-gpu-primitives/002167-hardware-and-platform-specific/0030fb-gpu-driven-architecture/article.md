# GPU-Driven Architecture

Also called: Compute shader driven rendering, GPU-Driven Rendering, GPU-Driven Rendering Pipeline, GPU-driven pipeline

## Overview
GPU-Driven Architecture is a rendering paradigm where visibility culling and command buffer generation are performed on the GPU via compute shaders, minimizing CPU-GPU synchronization and CPU-side draw call overhead [S2, unofficial]. It solves the performance bottlenecks of traditional raster engines where the host CPU controls data assembly via draw calls [S1, unofficial]. The architecture fully implements the residency octree and renderer on the GPU, while the CPU handles high-level orchestration [S1, unofficial].

## How it works
The CPU handles high-level orchestration and data streaming, while the GPU handles visibility determination and command generation [S1, unofficial][S2, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Chunk data, camera state, culling results (`should_draw`), base vertex/index offsets (`base_v`, `p_v`), and pass configuration [S2, unofficial][G].
*   **Outputs:** Updated GPU buffers containing chunk metadata and indirect draw commands, dispatched to the graphics driver [S2, unofficial].

**Data Structures:**
The GPU maintains two primary buffers [S2, unofficial]:
1.  **Culled Chunks Buffer:** Stores per-chunk metadata [S2, unofficial]. Fields include `data_ptr_offset` (offset to the vertex/data buffer), `scale`, `x`, `y`, `z` (chunk coordinates), and `dominant_count` [S2, unofficial].
2.  **Indirect Commands Buffer:** Stores parameters for indirect draw calls [S2, unofficial]. Fields include `vertex_count`, `instance_count`, `first_vertex`, and `first_instance` [S2, unofficial].

**Steps:**
1.  **Culling:** Perform frustum culling and HiZ culling beforehand to determine a boolean flag `should_draw` for every chunk [S2, unofficial].
2.  **Command Generation (Compute Shader):** Iterate through chunks [S2, unofficial]. If `should_draw` is true, write chunk metadata and indirect draw command parameters into buffers indexed by `i = base_v + p_v` [S2, unofficial]. Calculate `vertex_count` based on the pass index (e.g., 36 vertices for pass 2, 18 for others) multiplied by the draw count [S2, unofficial].
3.  **Dispatch:** The CPU dispatches the indirect draw commands using the generated command buffer [S2, unofficial].
4.  **Rendering (Vertex Shader):** The vertex shader retrieves chunk data using `gl_DrawID` (or equivalent) to access the metadata written in step 2 [S2, unofficial]. The shader uses this metadata (e.g., offset, scale) to transform vertices and fetch texture data [S2, unofficial].
5.  **CPU Orchestration:** The CPU handles high-level tasks: dispatches rendering and memory management commands to the GPU, forwards brick requests to the server, and uploads received bricks to the GPU [S1, unofficial]. It avoids per-chunk CPU-side frustum intersection checks and uniform uploads for every visible chunk [S2, unofficial].

**Parameters:**
*   **Global limit on cache misses per frame:** Specified to keep buffer copies from GPU to CPU small [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_commands(chunks, base_v, pass_index, draw_count, octant_id):
    culled_chunks_voxels = []
    indirect_cmds = []
    p_v = 0
    for chunk in chunks:
        if chunk.should_draw:
            i = base_v + p_v
            culled_chunks_voxels.append({
                'data_ptr_offset': chunk.draw_offset,
                'scale': chunk.scale,
                'x': chunk.request.x,
                'y': chunk.request.y,
                'z': chunk.request.z,
                'dominant_count': chunk.request.dominant_count
            })
            verts_per_block = 36 if pass_index == 2 else 18
            indirect_cmds.append({
                'vertex_count': draw_count * verts_per_block,
                'instance_count': 1,
                'first_vertex': octant_id,
                'first_instance': 0
            })
            p_v += 1
    return culled_chunks_voxels, indirect_cmds
```

**Edge Cases and Pitfalls:**
*   **Cache Miss Limits:** If the global limit on cache misses per frame is not enforced, excessive buffer copies from GPU to CPU can occur, negating performance gains [S1, unofficial].
*   **Synchronization:** Minimizing CPU-GPU synchronization is critical. The CPU should only upload/remove data and dispatch shaders, avoiding per-chunk checks [S2, unofficial].

## Subtopics

### [CUDA Raymarching Pipeline](6713-cuda-raymarching-pipeline.md)
Fully implements residency octree and renderer on GPU, with CPU handling only high-level orchestration. Addresses performance drops on discrete GPUs by executing pre-processing tasks concurrently on the GPU.

### [Custom GPU Architecture for Sphere Tracing](7147-custom-gpu-architecture-for-sphere-tracing.md)
Uses independent cores and a global double-ended queue managed by a storage manager, replacing warp-based scheduling for arbitrary thread spawning and termination.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial]. Culling and command generation are parallelized on the GPU, reducing CPU overhead [S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial]. Requires buffers for chunk metadata and indirect commands [S2, unofficial]. Cache miss limits help control GPU-to-CPU buffer copy sizes [S1, unofficial].
*   **Strengths:** Minimizes CPU-GPU synchronization, reduces draw call overhead, and allows for efficient parallel culling and command generation [S2, unofficial].
*   **Limitations:** Requires careful management of GPU memory and command buffers. Performance can degrade if cache misses are not controlled [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
The architecture is described in a thesis on scalable web-based volume rendering of large biomedical datasets, where it fully implements the residency octree and renderer on the GPU while the CPU handles high-level orchestration [S1, unofficial]. Practical implementation details for voxel rendering pipelines are documented in a client-side rendering improvement project, demonstrating compute shader-driven command generation and indirect draw dispatch [S2, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Voxel rendering improvements, https://github.com/Doodle-Studios/limonite-client/issues/1, fetched 2026-10-26 (unofficial)
