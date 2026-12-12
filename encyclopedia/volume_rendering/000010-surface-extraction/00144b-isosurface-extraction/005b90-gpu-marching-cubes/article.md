# GPU Marching Cubes

Also called: Compute Shader Marching Cubes, Marching Cubes Compute Shader

## Overview
A GPU-based implementation of the marching cubes algorithm that uses a compute shader to generate triangle vertices for a scalar field (metaballs) on a fixed 3D grid [S1, unofficial]. It differs from CPU-based or fixed-function approaches by leveraging parallel compute threads to process voxels independently, writing directly to a storage buffer for subsequent indirect drawing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field defined on a grid of resolution `GRID_SIZE` (e.g., $64 \times 64 \times 64$) [S1, unofficial].
*   **Output:** A vertex buffer containing the generated triangle vertices and an indirect draw command specifying the total vertex count [S1, unofficial].

**Data Structures:**
1.  **Vertex Buffer:** A storage buffer of type `[[f32; 4]]` (float4) with length `3 * MAX_VERTICES_PER_THREAD * NUM_THREADS`, initialized to zero [S1, unofficial].
2.  **Indirect Draw Buffer:** Contains a single `DrawIndirectCommand` structure with four `u32` fields: `vertex_count`, `instance_count`, `first_vertex`, and `first_instance` [S1, unofficial].
3.  **Descriptor Sets:** Bindings for the vertex buffer, indirect buffer, precomputed triangle/edge indices, and metaball parameters [S1, unofficial].

**Parameters:**
*   `GRID_SIZE`: `[u32; 3] = [64, 64, 64]` (3D grid resolution) [S1, unofficial].
*   `MAX_VERTICES_PER_THREAD`: `u32 = 5` (maximum vertices a single thread can write) [S1, unofficial].
*   Thread group size: `[32, 32, 32]` [S1, unofficial].

**Steps:**
1.  Initialize a compute shader dispatch with a thread group size of `[32, 32, 32]` [S1, unofficial].
2.  Calculate the total number of threads as the product of the grid dimensions [S1, unofficial].
3.  Pre-allocate a vertex storage buffer of type `[[f32; 4]]` with length `3 * MAX_VERTICES_PER_THREAD * NUM_THREADS`, initialized to zero [S1, unofficial].
4.  Initialize an indirect draw buffer containing a single `DrawIndirectCommand` with `vertex_count: 0`, `instance_count: 1`, `first_vertex: 0`, `first_instance: 0` [S1, unofficial].
5.  Bind descriptor sets for the vertex buffer, indirect buffer, precomputed triangle/edge indices, and metaball parameters to the compute pipeline [S1, unofficial].
6.  Execute the compute shader dispatch to generate vertices into the storage buffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# GPU Marching Cubes Dispatch Pseudocode
GRID_SIZE = [64, 64, 64]
MAX_VERTICES_PER_THREAD = 5
THREAD_GROUP_SIZE = [32, 32, 32]

# Step 1: Initialize dispatch parameters
# Step 2: Calculate total threads as product of grid dimensions
NUM_THREADS = GRID_SIZE[0] * GRID_SIZE[1] * GRID_SIZE[2]

# Step 3: Pre-allocate vertex storage buffer [[f32; 4]] with length 3 * MAX_VERTICES_PER_THREAD * NUM_THREADS, initialized to zero
vertex_buffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(3 * MAX_VERTICES_PER_THREAD * NUM_THREADS)]

# Step 4: Initialize indirect draw buffer with DrawIndirectCommand {vertex_count: 0, instance_count: 1, first_vertex: 0, first_instance: 0}
indirect_draw_command = [0, 1, 0, 0]

# Step 5: Bind descriptor sets for vertex buffer, indirect buffer, precomputed triangle/edge indices, and metaball parameters
# [Comment] The sources do not specify the exact descriptor binding layout or pipeline creation steps.

# Calculate dispatch group dimensions using ceiling division to cover the full grid
dispatch_groups_x = (GRID_SIZE[0] + THREAD_GROUP_SIZE[0] - 1) // THREAD_GROUP_SIZE[0]
dispatch_groups_y = (GRID_SIZE[1] + THREAD_GROUP_SIZE[1] - 1) // THREAD_GROUP_SIZE[1]
dispatch_groups_z = (GRID_SIZE[2] + THREAD_GROUP_SIZE[2] - 1) // THREAD_GROUP_SIZE[2]

# Step 6: Execute compute shader dispatch
# [Comment] The sources do not specify how the compute shader updates the vertex_count in the indirect draw buffer.
# Typically, an atomic counter is used in the shader, or the CPU reads back the count before rendering.

# Issue indirect draw call using the indirect_draw_command and vertex_buffer
# [Comment] The sources do not specify the exact graphics API draw call syntax.
```

**Edge Cases and Pitfalls:**
*   The vertex buffer must be allocated with `BufferUsage::STORAGE_BUFFER` instead of `VERTEX_BUFFER` to be writable by the compute shader, requiring a workaround for subsequent graphics pipeline usage [S1, unofficial].
*   Buffer sizes are statically calculated based on grid dimensions and max vertices per thread, which may over-allocate memory if the actual generated vertex count is lower [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Originated in the context of research into improving sphere blending performance for fluid simulation applications using ray-marched rendering [S1, unofficial]. Implemented in the Rhyolite engine, a bare-bones rendering engine built with Vulkano [S1, unofficial].

## Sources
[S1] breitnw/rhyolite-fluids, https://github.com/breitnw/rhyolite-fluids, fetched 2026-10-26 (unofficial)
