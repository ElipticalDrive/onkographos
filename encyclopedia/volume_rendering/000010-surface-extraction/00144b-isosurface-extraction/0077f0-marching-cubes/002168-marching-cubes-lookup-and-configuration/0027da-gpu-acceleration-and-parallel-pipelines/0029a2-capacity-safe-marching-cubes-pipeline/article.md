# Capacity-Safe Marching Cubes Pipeline

Also called: Proposed Framework, Two-pass exact-allocation strategy

## Overview
The Capacity-Safe Marching Cubes Pipeline is a GPU-based isosurface extraction method that prevents buffer overflow by determining the exact vertex count before geometry generation [S1]. It solves the problem of fixed-capacity single-pass buffers failing at high resolutions (e.g., $512^3$) where output exceeds available memory, causing overwritten or missing vertex data [S1]. Unlike fixed-capacity baselines, this method uses a two-pass approach: first computing counts and offsets, then allocating exact buffers and generating triangles [S1]. It builds on [GPU Acceleration and Parallel Pipelines](4136-gpu-acceleration-and-parallel-pipelines.md) [G].

## How it works
The extraction process consists of four sequential stages: cell classification, prefix-sum computation, exact VBO (Vertex Buffer Object) allocation, and triangle generation [S1].

**Inputs and Outputs:**
*   **Input:** A 3D scalar volume grid. Scalar values are normalized to the range $[0, 1]$ using the minimum and maximum values of the dataset [S1]. An isovalue $\tau$ is specified within this normalized range [S1].
*   **Output:** A Vertex Buffer Object (VBO) containing position and normal data for the extracted isosurface [S1].

**Data Structures:**
1.  **Active Voxel Flags:** A boolean array indicating which voxels contain the isosurface [G].
2.  **Triangle Counts:** An integer array storing the number of triangles generated per active voxel [S1, G].
3.  **Count/Offset Buffers:** Intermediate buffers used during the prefix-sum computation to store the number of vertices generated per voxel and the global offsets for vertex placement [S1].

**Numbered Steps:**
1.  **Cell Classification:** For each voxel in the grid, compute the 8-bit case index $C$ based on the scalar field values $V$ at the 8 vertices $v_i$ relative to the isovalue $\tau$ [G]. If $V(v_i) < \tau$, bit $i$ is set to 1; otherwise 0 [G]. Determine if the voxel is active (contains the isosurface) using the `triangleTable` [G].
2.  **Prefix-Sum Computation:** Perform an exclusive prefix sum (scan) on the active voxel triangle counts to compute the exact number of vertices to be generated and their starting offsets in the output buffer [S1]. This step determines the exact capacity required for the output VBO [S1].
3.  **Exact VBO Allocation:** Allocate the output vertex and normal buffers with the exact size determined by the prefix sum [S1]. This prevents the buffer overflow issues associated with fixed-capacity buffers [S1].
4.  **Triangle Generation:** Process each active voxel in parallel [G]. For each voxel, use the `triangleTable` to identify the edges intersected by the isosurface [G]. Interpolate the intersection points along the edges using the scalar field values [G]. Write the generated triangle vertices into the exact-sized VBO at the offsets computed in Step 2 [S1].

**Formulas:**
*   **Case Index:** $C = \sum_{i=0}^{7} b_i 2^i$, where $b_i = 1$ if $V(v_i) < \tau$, else $0$ [G].
*   **Vertex Offset:** $Offset(v) = \sum_{j=0}^{v-1} Active(j) \times T_j \times 3$, where $Active(j)$ is 1 if voxel $j$ is active, $T_j$ is the number of triangles for case $C_j$ [S1, G].

**Parameters:**
*   **Isovalue ($\tau$):** Specified in the normalized scalar range $[0, 1]$ [S1]. Typical tested values are 0.35, 0.50, and 0.65 [S1].

**Edge Cases and Pitfalls:**
*   **Buffer Overflow:** Using a fixed-capacity single-pass output buffer causes failure at high resolutions (e.g., $512^3$) because the generated output exceeds available buffer capacity, resulting in overwritten or missing vertex data and incomplete geometry [S1].
*   **Ambiguity:** Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous [G]. The standard LUT uses a fixed triangulation for these, which can cause cracks or holes if adjacent voxels resolve the ambiguity differently [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard Marching Cubes lookup tables (256 entries)
# TRIANGLE_TABLE: 256 x 16 array, -1 terminated triplets of edge indices
# EDGE_TABLE: 256 integers, 12-bit bitmask of intersected edges
def compute_case_index(vertices, isovalue):
    case_index = 0
    for i in range(8):
        if vertices[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def interpolate_edge(vertex_a, vertex_b, value_a, value_b, isovalue):
    t = (isovalue - value_a) / (value_b - value_a)
    return vertex_a + t * (vertex_b - vertex_a)

def classify_cells(volume, isovalue, triangle_table, edge_table):
    active_flags = []
    triangle_counts = []
    for voxel in volume:
        case_index = compute_case_index(voxel.vertices, isovalue)
        tri_indices = triangle_table[case_index]
        count = 0
        for j in range(0, 16, 3):
            if tri_indices[j] == -1:
                break
            count += 1
        active_flags.append(count > 0)
        triangle_counts.append(count)
    return active_flags, triangle_counts

def compute_offsets(active_flags, triangle_counts):
    offsets = [0] * len(active_flags)
    current_sum = 0
    for i in range(len(active_flags)):
        if active_flags[i]:
            offsets[i] = current_sum
            current_sum += triangle_counts[i] * 3
        else:
            offsets[i] = current_sum
    return offsets

def generate_triangles(volume, isovalue, triangle_table, edge_table, active_flags, offsets):
    # Exact allocation based on prefix sum [S1]
    total_vertices = sum(t * 3 for t, active in zip(triangle_counts, active_flags) if active)
    output_buffer = [None] * total_vertices
    
    for i, voxel in enumerate(volume):
        if not active_flags[i]:
            continue
        case_index = compute_case_index(voxel.vertices, isovalue)
        tri_indices = triangle_table[case_index]
        edge_intersections = []
        for edge_idx in range(12):
            if (edge_table[case_index] >> edge_idx) & 1:
                v0, v1 = voxel.edges[edge_idx]
                p = interpolate_edge(v0, v1, voxel.values[v0], voxel.values[v1], isovalue)
                edge_intersections.append(p)
        buf_idx = offsets[i]
        for j in range(0, 16, 3):
            if tri_indices[j] == -1:
                break
            e1, e2, e3 = tri_indices[j], tri_indices[j+1], tri_indices[j+2]
            output_buffer[buf_idx] = edge_intersections[e1]
            output_buffer[buf_idx+1] = edge_intersections[e2]
            output_buffer[buf_idx+2] = edge_intersections[e3]
            buf_idx += 3
    return output_buffer
```

## Subtopics

### [GPU Marching Cubes with Scan-Based Compaction](6632-gpu-marching-cubes-with-scan-based-compaction.md)
A GPU-accelerated Marching Cubes pipeline that classifies voxels, uses exclusive prefix sums to count active voxels and required vertices, compacts the voxel index array to remove empty voxels, and extracts the isosurface only for active voxels. It optimizes Marching Cubes by using stream compaction to avoid processing voxels that do not contain the isosurface. Builds on [Capacity-Safe Marching Cubes Pipeline](4596-capacity-safe-marching-cubes-pipeline.md).

### [GPU-accelerated Marching Cubes Pipeline](14714-gpu-accelerated-marching-cubes-pipeline.md)
This method is a six-stage hybrid CPU-GPU pipeline for isosurface extraction that maximizes performance by balancing memory hierarchy usage and parallelizing the Marching Cubes algorithm. It differs from sibling methods like [Capacity-Safe Marching Cubes Pipeline](4596-capacity-safe-marching-cubes-pipeline.md) by offloading the spatial traversal and active cell identification to the CPU using pre-constructed spatial data structures, while the GPU handles the exact buffer allocation and triangle generation in parallel. Unlike [GPU Marching Cubes with Scan-Based Compaction](6632-gpu-marching-cubes-with-scan-based-compaction.md), which typically handles all active cells on the GPU, this approach reduces GPU memory pressure and bandwidth by transferring only the necessary active cell indices from CPU to GPU.

### Marching Cubes Optimization via Lazy Reverse Mapping
An optimization for GPU-based isosurface extraction that eliminates stream compaction (`copy_if`) and excessive global memory movement by inverting the standard cell-to-vertex mapping into a vertex-to-cell mapping [S2, unofficial]. The naive approach classifies all cells, uses `copy_if` to compact valid cells, generates geometry with flags, then uses `copy_if` again to compact vertices, spending >50% time moving data in global memory [S2, unofficial]. The reverse mapping replaces the forward filter (input cell ID -> output vertex ID) with a reverse mapping (output vertex ID -> input cell ID) [S2, unofficial]. For a given output vertex ID, only geometric operations are applied to the specific cell that would generate that vertex, skipping non-contributing cells entirely [S2, unofficial]. Range batching extends the reverse mapping to cover ranges of output vertex IDs, allowing batched processing of multiple vertices per cell [S2, unofficial]. This differs from the naive approach by removing two `copy_if` passes, directly reducing global memory bandwidth pressure and improving throughput [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method involves cell classification ($O(N)$), prefix-sum computation ($O(N)$), and triangle generation ($O(M)$), where $N$ is the number of voxels and $M$ is the number of generated triangles [G].
*   **Memory Complexity:** Peak VRAM usage includes the input scalar volume, intermediate count and offset buffers, and the generated position and normal buffers [S1].
*   **Measured Performance:**
    *   At $512^3$ resolution with isovalue 0.35, the method generates 42.81 million vertices in 44.7 ms with 10.9 GB peak VRAM usage, rendering at 28.6 FPS [S1].
    *   At $128^3$ resolution with isovalue 0.35, the method generates 1.28 million vertices in 5.8 ms with 1.9 GB peak VRAM usage, rendering at 221.4 FPS [S1].
*   **Strengths:** Ensures stability and prevents buffer overflow without excessive static reservation [S1]. Remains stable at high resolutions where fixed-capacity baselines fail [S1].
*   **Limitations:** Requires two passes over the data (classification/counting and generation), which may introduce overhead for very small datasets [G].
*   **When to Use:** High-resolution volume rendering where the number of isosurface vertices is unpredictable and may exceed fixed buffer sizes [G].
*   **When Not to Use:** Low-resolution scenarios where fixed buffers are sufficient and the overhead of the two-pass approach is not justified [G].

## Background
The method was proposed in the context of visualizing 3D plasma simulation data, specifically electromagnetic potential fields from fusion reactors [S1]. It was developed to address the limitations of fixed-capacity GPU Marching Cubes implementations that fail at high resolutions [S1]. The evaluation was performed on a workstation with an AMD Ryzen Threadripper PRO 3955WX CPU, 256 GB system memory, and an NVIDIA RTX 3090 GPU with 24 GB VRAM [S1].

## Sources
[S1] Visual tools for 3D plasma simulation: GPU-based isosurface extraction ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC13674866/, fetched 2026-10-30
[S2] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
