# Task Shader Cell Classification

Also called: Task Shader: Cell Classification and Task Generation

## Overview
Task Shader Cell Classification is a GPU-driven preprocessing stage for blocky meshing that identifies occupied cells within a volume block and generates compact workgroup lists for subsequent mesh shader execution [S1, S2]. It solves the performance bottleneck of processing empty or occluded volume data by minimizing mesh shader invocations, ensuring that geometry extraction only occurs for cells containing isosurface geometry [S1, S2]. Unlike its siblings, which may process full blocks or rely on hierarchical culling, this method operates on a flat list of fixed-size blocks, using the task shader to classify cells and emit dynamic task counts for the mesh shader pipeline [S1, S2].

## How it works
The method processes a single block of volume data at a time [S1, S2]. The task shader workgroup identifies occupied cells, compacts their indices, and divides them into lists suitable for mesh shader workgroups [S2].

### Inputs and Outputs
**Inputs:**
*   A block of $N=256$ cells from the input volume [S1, S2].
*   The Marching Cubes (MC) lookup table for cell state determination [G].

**Outputs (Memory Interface Block):**
*   `dense_occupancy_index`: A buffer containing a compact list of indices of occupied cells within the block [S2].
*   `occupied_cell_list_offset`: An array of size 32 storing the start offset (in `dense_occupancy_index`) for each mesh shader workgroup's list [S2].
*   `occupied_list_length`: An array of size 32 storing the number of cells in each mesh shader workgroup's list [S2].
*   `gl_TaskCountNV`: An output variable indicating the total number of mesh shader workgroups emitted [S2].

### Data Structures
The memory interface block fields are defined as follows [S2]:
*   `dense_occupancy_index`: Buffer of 8-bit integers (cell indices). Size is at most 256.
*   `occupied_cell_list_offset`: Array of 32 32-bit integers.
*   `occupied_list_length`: Array of 32 32-bit integers.

### Parameters
*   **Block size**: 256 cells. This allows indexing all cells within a block with a single 8-bit integer, reducing interface block memory overhead [S1, S2].
*   **Mesh shader workgroup size**: 32 threads. Each thread processes a single cell [S1, S2].
*   **Maximum output vertices per mesh shader workgroup**: 96. This is the empirically determined locally optimal limit for the test data sets [S1, S2].
*   **Minimum cells per mesh shader workgroup**: 8. This ensures that even if every cell produces 4 disconnected triangles (12 vertices), the workgroup does not exceed the 96-vertex limit ($8 \times 12 = 96$) [S1, S2].
*   **Maximum number of lists per block**: 32. Calculated as $256 \text{ total cells} / 8 \text{ cells per list}$ [S1, S2].

### Steps

1.  **Individual Cell Classification and Vertex Count Generation**:
    The task shader workgroup, consisting of 32 threads, processes a block of 256 cells [S1, S2]. Each thread handles several cells [S1, S2].
    *   Each thread samples the required voxels to determine the state of its assigned cells [S1, S2].
    *   Each thread looks up the cell state in the MC lookup table within the task shader to determine occupancy and vertex count [S1, S2].
    *   Each thread stores an occupancy flag for each cell [S1, S2].
    *   Each thread writes the number of vertices required for the isosurface in each cell to a shared memory buffer [S1, S2].
    *   **Note**: The task shader stops the MC algorithm after determining the per-cell vertex count. It does not extract primitives to avoid the high memory cost of sending indexed vertex buffers (which would require capacity for 12 vertices per cell) [S1, S2].

2.  **Stream Compaction (Reduction)**:
    A reduction is performed to create a compact list of occupied cells in `dense_occupancy_index` [S1, S2].
    *   The 32 threads perform a reduction to obtain the offset of each occupied cell's index in the dense set of indices [S1, S2].
    *   Each group of 32 cells is processed in successive iterations [S1, S2].
    *   From each iteration, a cell obtains a local offset within its group of 32 cells [S1, S2].
    *   The last thread in the workgroup shares the total number of occupied cells within each group, allowing each thread to calculate a global offset for all cells within the block [S1, S2].
    *   Expensive atomic operations are omitted; offsets are shared via `subgroupBroadcast` operations [S1, S2].

3.  **Task Generation**:
    A single thread traverses the compacted occupied cell buffer to divide cells into lists for mesh shader workgroups [S1, S2].
    *   The thread accumulates the number of vertices for each occupied cell [S1, S2].
    *   A list ends when it comprises 32 cells or if the maximum 96 vertices would be exceeded [S1, S2].
    *   The start offset and length for each completed list are stored in `occupied_cell_list_offset` and `occupied_list_length` buffers, respectively [S1, S2].
    *   One thread writes the number of mesh shader workgroups created into `gl_TaskCountNV` [S1, S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Shared memory buffers within the task shader workgroup
occupancy = [False] * 256
v_counts = [0] * 256
local_offsets = [0] * 256
group_counts = [0] * 8
cumulative_offset = 0

# Global buffers (written to interface block)
dense_occupancy_index = [0] * 256
occupied_cell_list_offset = [0] * 32
occupied_list_length = [0] * 32
gl_TaskCountNV = 0

# Parameters
BLOCK_SIZE = 256
WORKGROUP_SIZE = 32
MAX_VERTICES_PER_WORKGROUP = 96
MIN_CELLS_PER_WORKGROUP = 8
MAX_LISTS = 32

# Standard MC lookup determines occupancy and vertex count [G]
def mc_lookup(cell_voxels):
    # Returns (is_occupied: bool, vertex_count: int)
    pass

# Standard barrier for shared memory synchronization [G]
def barrier():
    pass

# Thread identifier within the workgroup [G]
def get_thread_id():
    pass

# Standard subgroup broadcast operation [G]
def subgroup_broadcast(value):
    pass

tid = get_thread_id()

# Step 1: Individual Cell Classification
cells_per_thread = BLOCK_SIZE // WORKGROUP_SIZE  # 8
for i in range(cells_per_thread):
    cell_idx = tid * cells_per_thread + i
    is_occ, vc = mc_lookup(volume[cell_idx])
    occupancy[cell_idx] = is_occ
    v_counts[cell_idx] = vc if is_occ else 0
barrier()

# Step 2: Stream Compaction (Reduction)
# Process 8 groups of 32 cells in successive iterations
for g in range(8):
    start = g * WORKGROUP_SIZE
    # Each thread handles one cell in this group
    cell = start + tid
    is_occ = occupancy[cell]

    # Reduction: count occupied cells in this group
    group_count = sum(occupancy[start + t] for t in range(WORKGROUP_SIZE))
    group_counts[g] = group_count
    barrier()

    # Last thread shares total occupied cells in group via subgroupBroadcast [G]
    if tid == WORKGROUP_SIZE - 1:
        group_count = group_counts[g]
    group_count = subgroup_broadcast(group_count)
    barrier()

    # Calculate local offset within group
    local_idx = sum(occupancy[start + t] for t in range(tid))
    if is_occ:
        local_offsets[cell] = local_idx
    barrier()

    # Calculate global offset for this group
    cumulative_offset = sum(group_counts[:g])
    barrier()

    # Write compacted index
    if is_occ:
        dense_occupancy_index[cumulative_offset + local_offsets[cell]] = cell
barrier()

# Step 3: Task Generation
if tid == 0:
    list_count = 0
    current_v_sum = 0
    current_c_count = 0
    current_start = 0

    num_occ = sum(occupancy)
    for i in range(num_occ):
        cell_idx = dense_occupancy_index[i]
        vc = v_counts[cell_idx]
        current_v_sum += vc
        current_c_count += 1

        if current_c_count == 32 or current_v_sum >= MAX_VERTICES_PER_WORKGROUP:
            occupied_cell_list_offset[list_count] = i
            occupied_list_length[list_count] = current_c_count
            list_count += 1
            current_start = i + 1
            current_v_sum = 0
            current_c_count = 0

    if current_c_count > 0:
        occupied_cell_list_offset[list_count] = current_start
        occupied_list_length[list_count] = current_c_count
        list_count += 1

    gl_TaskCountNV = list_count
```

### Edge Cases and Pitfalls
*   **Memory Efficiency**: The task shader stops the MC algorithm after determining the per-cell vertex count. Extracting primitives in the task shader would drastically increase interface block memory requirements (capacity for 12 vertices per cell), reducing performance [S1, S2].
*   **Atomic Operations**: Expensive atomic operations are omitted for offset calculation. Offsets are shared efficiently among all threads through `subgroupBroadcast` operations [S1, S2].
*   **Vertex Limit**: The maximum output vertices per mesh shader workgroup is 96. Assigning 32 cells to each workgroup would often exceed this limit because cell vertex counts vary between 3 and 12. Therefore, a dynamic number of cells (minimum 8) is assigned per workgroup [S1, S2].

## Subtopics

### [Task Shader Block-wise Stream Compaction](1540-task-shader-block-wise-stream-compaction.md)
A GPU-driven visibility determination technique that identifies volume blocks containing isosurface geometry and generates a compact list of those blocks to drive subsequent mesh shader workgroups. It solves the problem of high draw times in scenes with high depth complexity by avoiding the extraction and rendering of geometry for blocks that are occluded by closer volume data. Unlike its siblings, it operates on a flat list of fixed-size blocks rather than a hierarchical structure, using a custom task and mesh shader pipeline to detect occupancy before generating proxy geometry.

### [Mesh Shader: Transient Isosurface Extraction](1543-mesh-shader-transient-isosurface-extraction.md)
Transient isosurface extraction is a rasterization-based method that extracts isosurface geometry "on the fly" using task and mesh shader pipelines, passing primitives directly to the rasterizer without intermediate explicit mesh storage. It solves the high memory bandwidth and storage costs of indirect methods (like standard Marching Cubes) and the resolution-dependent performance penalties of ray marching. Unlike its parent method, [Task Shader Cell Classification](1535-task-shader-cell-classification.md), which only classifies cells and emits workgroups, this method performs the actual geometry extraction and projection within the mesh shader stage.

### [Task and Mesh Shader Pipeline](24329-task-and-mesh-shader-pipeline.md)
The Task and Mesh Shader Pipeline is a programmable graphics architecture introduced with NVIDIA Turing hardware that replaces the classic fixed-function geometry pipeline (vertex, geometry, and tessellation shaders). It solves the problem of rigid geometry generation by allowing a launched Task Shader to emit a variable number of Mesh Shader workgroups, which in turn generate a variable number of geometric primitives passed directly to rasterization hardware. It builds on [Task Shader Cell Classification](1535-task-shader-cell-classification.md) for block processing, while the pipeline itself handles the dynamic emission and primitive generation stages.

## Operating characteristics
*   **Performance**: The method minimizes mesh shader invocations by acting only on occupied cells, which has a significant positive effect on performance [S1, S2]. The use of `subgroupBroadcast` operations avoids expensive atomic operations, improving efficiency [S1, S2].
*   **Memory Complexity**: The interface block memory is minimized by using 8-bit indices for cell IDs and limiting the number of lists to 32. The memory overhead is significantly lower than sending indexed vertex buffers [S1, S2].
*   **Strengths**: High performance in scenes with sparse geometry; efficient use of GPU resources by minimizing workgroup launches; low memory bandwidth usage for interface data [S1, S2].
*   **Limitations**: Requires NVIDIA Turing hardware or later for task and mesh shader support; performance is dependent on the sparsity of the volume data; the fixed block size of 256 cells may not be optimal for all data distributions [S1, S2].
*   **Time Complexity**: Not given in the sources.

## Background
The method was introduced in the paper "Efficient Direct Isosurface Rasterization of Scalar Volumes" [S1, S2]. It leverages the task and mesh shader pipeline introduced with NVIDIA Turing hardware to optimize the extraction of isosurfaces from scalar volumes [S1, S2]. The approach builds on the principles of blocky meshing, specifically focusing on efficient task generation for mesh shaders [S1, S2].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://doi.org/10.1111/cgf.14670, fetched 2026-10-27
[S2] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
