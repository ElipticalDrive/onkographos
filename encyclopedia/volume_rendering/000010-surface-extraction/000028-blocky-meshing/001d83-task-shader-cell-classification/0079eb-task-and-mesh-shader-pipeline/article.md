# Task and Mesh Shader Pipeline

Also called: Mesh Shader Pipeline, TMS Pipeline, Task Shader Pipeline

## Overview
The Task and Mesh Shader Pipeline is a programmable graphics architecture introduced with NVIDIA Turing hardware that replaces the classic fixed-function geometry pipeline (vertex, geometry, and tessellation shaders) [S1, S2]. It solves the problem of rigid geometry generation by allowing a launched Task Shader to emit a variable number of Mesh Shader workgroups, which in turn generate a variable number of geometric primitives passed directly to rasterization hardware [S1, S2]. It builds on [Task Shader Cell Classification](1535-task-shader-cell-classification.md) for block processing, while the pipeline itself handles the dynamic emission and primitive generation stages [S1, S2].

## How it works
The pipeline operates as a sequence of programmable stages that replace traditional geometry processing [S1, S2].

**Inputs and Outputs:**
*   **Input:** The pipeline is launched by the application, which dispatches an initial set of Task Shader invocations [S1, S2].
*   **Output:** Geometric primitives (triangles, lines, points) are passed directly to the rasterization hardware [S1, S2].

**Data Structures:**
*   **Workgroup:** Both Task and Mesh shaders operate in workgroups, similar to Compute Shaders [S1, S2]. A workgroup consists of multiple threads, each executing one invocation of the shader program [S1, S2].
*   **Memory Interface Block:** A shared memory interface exists between a Task Shader workgroup and the Mesh Shader workgroups it emits [S1, S2]. This block is used to pass data (e.g., lists of occupied cells) to increase warp/wavefront occupancy [S1, S2].
*   **Output Limits:** Unlike Compute Shaders, Task and Mesh shaders have limited output sizes to conform with optimal memory allocation schemes [S1, S2].

**Parameters:**
*   **Workgroup Size:** The size of a workgroup is limited to 32 threads [S1, S2].

**Steps:**
1.  **Launch Task Shaders:** The application launches a number of Task Shader invocations [S1, S2].
2.  **Emit Mesh Shaders:** Each Task Shader workgroup analyzes its input and emits a variable number of Mesh Shader workgroups [S1, S2]. Data required by the Mesh Shaders is passed via the Memory Interface Block [S2].
3.  **Generate Primitives:** Each emitted Mesh Shader workgroup executes in parallel [S1, S2]. Threads within the workgroup communicate to perform operations such as parallel reductions (useful for stream compaction/expansion) and generate a variable number of geometric primitives [S1, S2].
4.  **Rasterization:** The generated primitives are passed directly to the rasterization hardware for rendering [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Task and Mesh Shader Pipeline Pseudocode
def launch_task_shaders(num_task_groups):
    for i in range(num_task_groups):
        task_shader_workgroup(i)

def task_shader_workgroup(group_id):
    # 1. Process input data (e.g., classify volume blocks)
    # Not given in the sources.
    occupied_count = parallel_reduce_count(group_id.input_data)
    
    # 2. Determine number of mesh shader workgroups to emit
    # Not given in the sources.
    num_mesh_groups = (occupied_count + MAX_PRIMITIVES_PER_GROUP - 1) // MAX_PRIMITIVES_PER_GROUP
    
    # 3. Pass data to emitted mesh groups via Memory Interface Block
    # Not given in the sources.
    write_to_memory_interface_block(group_id, occupied_cells)
    
    # 4. Emit mesh shader workgroups
    for j in range(num_mesh_groups):
        mesh_shader_workgroup(j)

def mesh_shader_workgroup(group_id):
    # 1. Read data from Memory Interface Block
    # Not given in the sources.
    cell_data = read_from_memory_interface_block(group_id)
    
    # 2. Generate geometric primitives
    # Not given in the sources.
    primitives = generate_surface_primitives(cell_data)
    
    # 3. Output primitives to rasterization hardware
    # Not given in the sources.
    output_to_rasterizer(primitives[:MAX_OUTPUT_SIZE])
```

**Edge Cases and Pitfalls:**
*   **Hardware Terminology:** The term "warp" is NVIDIA-specific [S1, S2]. For AMD hardware, it must be replaced with "wavefront," which are executed as larger workgroups with more than 32 threads [S1, S2].
*   **API Mapping:** The term "task shader" maps to "amplification shader" in Vulkan and DirectX12 [S1, S2].
*   **Output Limits:** Developers must account for limited output sizes to conform with optimal memory allocation schemes [S1, S2].

## Subtopics

### [Task Shader Cell Classification](1535-task-shader-cell-classification.md)
A task shader workgroup processes one volume block to identify occupied cells, create a compact list of those cells, and emit mesh shader workgroups. This minimizes mesh shader invocations by acting only on occupied cells. Choose it when block-level occupancy filtering is required before mesh generation.

### [Task Shader Block-wise Stream Compaction](1540-task-shader-block-wise-stream-compaction.md)
A method for compacting data within the task shader stage using parallel reductions. Choose it when memory bandwidth optimization is needed for intermediate data structures.

### [Mesh Shader: Transient Isosurface Extraction](1543-mesh-shader-transient-isosurface-extraction.md)
A mesh shader implementation for extracting isosurfaces, leveraging the parallel nature of mesh shader workgroups. Choose it when direct rasterization of extracted surfaces is required without intermediate mesh buffers.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Limited output sizes constrain memory usage, conforming to optimal allocation schemes [S1, S2].
*   **Performance:** The architecture improves GPU utilization by allowing parallel reductions for stream compaction and expansion operations within workgroups [S1, S2].
*   **Strengths:** Flexibility over the classic geometry pipeline; dynamic emission of workgroups; efficient parallel processing within workgroups [S1, S2].
*   **Limitations:** Hardware-specific workgroup size limits (32 threads for NVIDIA); requires careful management of output sizes [S1, S2].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Task and mesh shaders were introduced with the Turing generation of NVIDIA graphics hardware [S1, S2]. They were designed to provide graphics programmers with more flexibility than the classic geometry pipeline consisting of vertex, geometry, and tessellation shaders [S1, S2]. The concept builds upon earlier work in GPU-based geometry processing, such as the use of parallel reductions for stream compaction [S1, S2]. The terminology and implementation details described in the primary sources are specific to NVIDIA's hardware and software stack and the OpenGL graphics API, but the method is applicable to similar graphics cards from other manufacturers and can be mapped to other graphics APIs like Vulkan or DirectX12 [S1, S2].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://doi.org/10.1111/cgf.14670, fetched 2026-10-27
[S2] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
