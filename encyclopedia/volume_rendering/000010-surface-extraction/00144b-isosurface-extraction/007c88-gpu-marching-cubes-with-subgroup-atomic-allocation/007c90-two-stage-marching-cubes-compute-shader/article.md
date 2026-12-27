# Two-Stage Marching Cubes Compute Shader

Also called: Chunk Compute Stage 0, Chunk Compute Stage 1, Marching Cubes Chunk Generation

## Overview
A two-pass GPU-based Marching Cubes implementation for generating triangle meshes from voxel chunks. It separates vertex generation and index generation into distinct compute stages to handle the dependency where index topology requires knowing the exact vertex positions and neighbor pointers generated in the first pass. Unlike single-stage approaches, this method uses a temporary buffer to store intermediate edge data, allowing Stage 1 to stitch vertices into triangles using subgroup atomic allocation for memory management.

## How it works
### Inputs and Outputs
- **Input**: A 3D voxel volume chunk of size $63 \times 63 \times 63$ voxels.
- **Output**: A triangle mesh consisting of vertex positions (float3) and triangle indices (uint32).
- **Intermediate**: A temporary buffer storing packed edge data (vertex index pointers and edge masks) generated in Stage 0 and consumed in Stage 1.

### Data Structures
The implementation uses several uniform buffers and storage buffers. The layout is defined as follows:

1.  **ShaderConfig** (Uniform Buffer):
    -   `iso`: `f32` — The isovalue threshold for Marching Cubes.

2.  **GeometryCounters** (Uniform Buffer):
    -   `vertex_count`: `u32` — Global counter for generated vertices.
    -   `index_count`: `u32` — Global counter for generated indices.

3.  **DataRanges** (Uniform Buffer):
    -   Used in the Copy Pass to define memory ranges.
    -   `vertex_start`: `u32` — Start offset in the final mesh vertex buffer (in floats).
    -   `vertex_end`: `u32` — End offset in the final mesh vertex buffer (in floats).
    -   `index_start`: `u32` — Start offset in the final mesh index buffer.
    -   `index_end`: `u32` — End offset in the final mesh index buffer.

4.  **Storage Buffers**:
    -   `volume_buffer`: `array<f32>` — Input voxel data.
    -   `vertex_buffer`: `array<f32>` — Output vertex positions from Stage 0 (interleaved x, y, z).
    -   `edge_buffer`: `array<u32>` — Temporary storage from Stage 0. Each entry is a packed 32-bit integer:
        -   Bits 0–25: `vertex_idx` — The base index of the first vertex generated for this voxel's edges.
        -   Bits 26–31: `local_mask` — A bitmask indicating which edges of the voxel contributed vertices.
    -   `index_buffer`: `array<u32>` — Output triangle indices from Stage 1.
    -   `mesh_vertex_buffer`: `array<f32>` — Final contiguous vertex buffer.
    -   `mesh_index_buffer`: `array<u32>` — Final contiguous index buffer.

### Constants and Parameters
-   `CHUNK_SIZE`: `i32 = 63`. The dimension of the voxel chunk ($63^3$ voxels).
-   `GRID_WIDTH`, `GRID_HEIGHT`, `GRID_DEPTH`: All equal to `CHUNK_SIZE`.
-   `SLAB_COUNT`: `u64 = 8`. Number of buffer segments allocated to allow concurrent processing of multiple chunks.
-   `VOLUME_SLAB_SIZE`: `u64 = 1,048,576` (1 MB).
-   `VERTEX_SLAB_SIZE`: `u64 = 4,194,304` (4 MB).
-   `INDEX_SLAB_SIZE`: `u64 = 5,242,880` (5 MB).
-   `TEMP_SLAB_SIZE`: `u64 = 1,048,576` (1 MB).
-   Workgroup size: 256 threads.

### Step-by-Step Method

#### 1. Initialization
For each chunk to be processed:
1.  Allocate slab buffers for volume, vertex, index, and temp data using `SLAB_COUNT` segments.
2.  Calculate the offset for the current chunk's slab: `offset = slab_index * SLAB_SIZE`.
3.  Bind uniforms and buffers with the calculated offsets.

#### 2. Stage 0: Vertex Generation
**Goal**: Determine edge intersections, generate vertex positions, and store pointers/masks in `edge_buffer`.

1.  **Dispatch**: Launch 1024 workgroups (256 threads each) to cover $1024 \times 256 = 262,144$ voxels.
2.  **Thread Execution** (for each voxel):
    -   Calculate global voxel index `id` from `global_invocation_id`.
    -   Check boundary conditions: If `id.x >= 62` or `id.y >= 62` or `id.z >= 62`, the voxel is on the boundary and cannot be processed (skip).
    -   Read the 8 corner values of the voxel from `volume_buffer`.
    -   Determine the cube configuration index (`cube_idx`) by comparing corner values to `config.iso`.
    -   Iterate through the 12 edges of the cube. For each edge where the endpoints have different signs relative to the iso:
        -   Calculate the interpolation factor $t$:
            $$ t = \frac{iso - v_1}{v_2 - v_1} $$
            where $v_1$ and $v_2$ are the scalar values at the edge endpoints.
        -   Interpolate the vertex position using the standard Marching Cubes vertex table (`VERTEX_TABLE`).
        -   Reserve space in the global vertex buffer using subgroup atomic allocation (see `reserve_and_distribute`).
        -   Write the vertex position (x, y, z) to `vertex_buffer` at the reserved index.
        -   Update a local bitmask (`local_mask`) to indicate which edges produced vertices.
    -   Pack the reserved vertex index and `local_mask` into a 32-bit integer and write to `edge_buffer[base_idx]`.

#### 3. Stage 1: Index Generation
**Goal**: Use the vertex pointers and masks from `edge_buffer` to generate triangle indices.

1.  **Dispatch**: Launch workgroups to cover all voxels.
2.  **Thread Execution** (for each voxel):
    -   Read the 8 neighboring `edge_buffer` entries corresponding to the voxel's 8 corners.
    -   Extract the `vertex_idx` and `local_mask` from each neighbor.
    -   Reconstruct the cube configuration (`cube_idx`) based on the `BASE_INSIDE_BIT` status of the corners (derived from the masks/pointers).
    -   Look up the triangle indices for the `cube_idx` from the standard Marching Cubes lookup table.
    -   For each triangle in the lookup table:
        -   Resolve the vertex indices by adding the base `vertex_idx` from the neighbor and the offset from the mask.
        -   Write the three vertex indices to `index_buffer`.

#### 4. Copy Pass
**Goal**: Compact the scattered vertex and index data from the compute buffers into contiguous mesh buffers.

1.  **Calculate Ranges**: Determine `vertex_start`, `vertex_end`, `index_start`, and `index_end` based on the final counts from the mesh allocator slices.
2.  **Dispatch**: Launch workgroups based on `max(vertex_count, index_count)`, rounded up to the nearest multiple of 256.
3.  **Thread Execution**:
    -   **Vertex Copy**: For each thread, if `dest_float_index < vertex_end`, copy 3 floats from `vertex_buffer` to `mesh_vertex_buffer`.
    -   **Index Copy**: For each thread, if `dest_index < index_end`, copy 1 index from `index_buffer` to `mesh_index_buffer`.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
CHUNK_SIZE = 63
GRID_WIDTH = CHUNK_SIZE
GRID_HEIGHT = CHUNK_SIZE
GRID_DEPTH = CHUNK_SIZE
WORKGROUP_SIZE = 256

# Helper: Subgroup Atomic Allocation
def reserve_and_distributed(requested_size, thread_id, global_counter):
    # Sum requested sizes in the subgroup
    total = subgroup_add(requested_size)
    
    # Thread 0 atomically adds the total to the global counter
    if thread_id == 0:
        base_offset = atomic_add(global_counter, total)
    else:
        base_offset = 0
        
    # Broadcast the base offset to all threads in the subgroup
    shared_base = subgroup_broadcast_first(base_offset)
    
    # Calculate local offset within the subgroup using exclusive sum
    local_offset = subgroup_exclusive_add(requested_size)
    
    return shared_base + local_offset

# Stage 0 Compute Shader
@compute @workgroup_size(WORKGROUP_SIZE)
fn stage_0(global_id: vec3<u32>, subgroup_invocation_id: u32):
    # Map global ID to voxel coordinates
    id_x = global_id.x % GRID_WIDTH
    id_y = (global_id.x / GRID_WIDTH) % GRID_HEIGHT
    id_z = global_id.x / (GRID_WIDTH * GRID_HEIGHT)
    
    # Boundary check: voxels on the outer edge cannot be fully processed
    if id_x >= GRID_WIDTH - 1 or id_y >= GRID_HEIGHT - 1 or id_z >= GRID_DEPTH - 1:
        return

    base_idx = id_x + (id_y * GRID_WIDTH) + (id_z * (GRID_WIDTH * GRID_HEIGHT))
    
    # Read 8 corner values
    values = [
        volume_buffer[base_idx],
        volume_buffer[base_idx + 1],
        volume_buffer[base_idx + GRID_WIDTH],
        volume_buffer[base_idx + GRID_WIDTH + 1],
        volume_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT)],
        volume_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + 1],
        volume_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + GRID_WIDTH],
        volume_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + GRID_WIDTH + 1]
    ]
    
    # Determine cube index
    cube_idx = 0
    for i in range(8):
        if values[i] < config.iso:
            cube_idx |= (1 << i)
            
    owned_vertices = 0
    local_mask = 0
    local_vertices = [vec3<f32>() for _ in range(3)] # Max 3 vertices per voxel in this impl
    
    # Process edges (Simplified for 3 edges as per source snippet, 
    # standard MC has 12 edges, source implies a specific subset or optimization)
    # Note: Source code iterates specific edges. We generalize the logic.
    
    # Example Edge 0 (X-axis)
    if (cube_idx & EDGE_0) != 0:
        v1 = VERTEX_TABLE[EDGE_VERTEX_INDICES[0].x]
        v2 = VERTEX_TABLE[EDGE_VERTEX_INDICES[0].y]
        val1 = values[EDGE_VERTEX_INDICES[0].x]
        val2 = values[EDGE_VERTEX_INDICES[0].y]
        t = (config.iso - val1) / (val2 - val1)
        local_vertices[owned_vertices] = mix(v1, v2, t) + vec3<f32>(id_x, id_y, id_z)
        owned_vertices += 1
        local_mask += MASK_OFFSET_E0
        
    # ... (Repeat for other edges) ...

    # Reserve global vertex space
    vertex_idx = reserve_and_distributed(owned_vertices, subgroup_invocation_id, global_vertex_counter)
    
    # Write vertices to buffer
    if owned_vertices > 0:
        for i in range(owned_vertices):
            float_idx = (vertex_idx + i) * 3
            vertex_buffer[float_idx + 0] = local_vertices[i].x
            vertex_buffer[float_idx + 1] = local_vertices[i].y
            vertex_buffer[float_idx + 2] = local_vertices[i].z
            
    # Write packed entry to edge buffer
    packed_entry = local_mask | vertex_idx
    edge_buffer[base_idx] = packed_entry

# Stage 1 Compute Shader
@compute @workgroup_size(WORKGROUP_SIZE)
fn stage_1(global_id: vec3<u32>, subgroup_invocation_id: u32):
    id_x = global_id.x % GRID_WIDTH
    id_y = (global_id.x / GRID_WIDTH) % GRID_HEIGHT
    id_z = global_id.x / (GRID_WIDTH * GRID_HEIGHT)
    
    if id_x >= GRID_WIDTH - 1 or id_y >= GRID_HEIGHT - 1 or id_z >= GRID_DEPTH - 1:
        return

    base_idx = id_x + (id_y * GRID_WIDTH) + (id_z * (GRID_WIDTH * GRID_HEIGHT))
    
    # Read 8 neighbor edge entries
    temp_entries = [
        edge_buffer[base_idx],
        edge_buffer[base_idx + 1],
        edge_buffer[base_idx + GRID_WIDTH],
        edge_buffer[base_idx + GRID_WIDTH + 1],
        edge_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT)],
        edge_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + 1],
        edge_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + GRID_WIDTH],
        edge_buffer[base_idx + (GRID_WIDTH * GRID_HEIGHT) + GRID_WIDTH + 1]
    ]
    
    # Extract masks and vertex indices
    masks = [e & MASK_OFFSET for e in temp_entries]
    vertex_indices = [e & MASK_EDGES for e in temp_entries] # Assuming MASK_EDGES extracts the pointer
    
    # Reconstruct cube index from inside/outside status
    # Source uses BASE_INSIDE_BIT check
    cube_idx = 0
    for i in range(8):
        if (temp_entries[i] & BASE_INSIDE_BIT) == 0:
            cube_idx |= (1 << i)
            
    # Look up triangles
    triangles = MARCHING_CUBES_TABLE[cube_idx]
    
    # Generate indices
    for tri in triangles:
        if tri == -1: break
        # Resolve actual vertex indices
        v0 = vertex_indices[tri[0]] + masks[tri[0]]
        v1 = vertex_indices[tri[1]] + masks[tri[1]]
        v2 = vertex_indices[tri[2]] + masks[tri[2]]
        
        # Write to index buffer
        # Note: Index buffer writing usually requires atomic counter or pre-allocated slots
        # Source implies direct writing based on dispatch size, 
        # but typically indices are also atomically allocated or written to a pre-sized buffer.
        # Assuming index_buffer has enough space and we write sequentially or via atomic.
        # For this specific implementation, we assume the dispatch covers all potential indices
        # or indices are written to a global counter-protected buffer.
        # Given the source snippet doesn't show index atomic allocation, 
        # we assume a similar mechanism or fixed mapping.
        index_buffer[current_index_offset] = v0
        index_buffer[current_index_offset + 1] = v1
        index_buffer[current_index_offset + 2] = v2
        current_index_offset += 3

# Copy Pass
@compute @workgroup_size(WORKGROUP_SIZE)
fn copy_pass(global_id: vec3<u32>):
    thread_id = global_id.x
    
    # Copy Vertices
    dest_float_idx = data_ranges.vertex_start + (thread_id * 3)
    if dest_float_idx < data_ranges.vertex_end:
        src_idx = thread_id * 3
        mesh_vertex_buffer[dest_float_idx + 0] = vertex_buffer[src_idx + 0]
        mesh_vertex_buffer[dest_float_idx + 1] = vertex_buffer[src_idx + 1]
        mesh_vertex_buffer[dest_float_idx + 2] = vertex_buffer[src_idx + 2]
        
    # Copy Indices
    dest_index_idx = data_ranges.index_start + thread_id
    if dest_index_idx < data_ranges.index_end:
        mesh_index_buffer[dest_index_idx] = index_buffer[thread_id]

```

### Edge Cases and Pitfalls
-   **Boundary Voxels**: Voxels on the outer boundary of the chunk (where `x=62`, `y=62`, or `z=62`) cannot be fully processed because they lack neighbors on one side. These are skipped in Stage 0 and 1.
-   **Synchronization**: The Copy Pass checks if `mesh_allocator.mesh_vertex_slice` and `mesh_allocator.mesh_index_slice` are ready. If not, the entity is skipped to wait gracefully.
-   **Buffer Overlap**: Buffers are accessed using `slab_index * SLAB_SIZE` to ensure concurrent chunks do not overwrite each other's data.
-   **Data Types**: The mesh vertex buffer must be `f32` to match position data requirements.

## Operating characteristics
-   **Time Complexity**: $O(N)$ where $N$ is the number of voxels. Each voxel is processed in constant time in both stages.
-   **Memory Complexity**: $O(N)$ for the volume, vertex, edge, and index buffers. The use of slabs allows for concurrent processing of multiple chunks, increasing peak memory usage by a factor of `SLAB_COUNT`.
-   **Performance**: The two-stage approach adds overhead due to the intermediate buffer and copy pass but simplifies the topology generation logic. Running in `--release` mode is recommended for optimal frame rates, as debug builds are significantly slower.
-   **Strengths**: Handles complex topology generation by separating vertex and index creation. Efficient use of subgroup atomics for memory allocation.
-   **Limitations**: Requires two full passes over the data plus a copy pass. Boundary handling requires careful skipping.

## Background
This method is part of the `bevy_cubes` project, an unofficial implementation of GPU-based Marching Cubes for the Bevy game engine. It builds on the concepts of GPU Marching Cubes with Subgroup Atomic Allocation.

## Sources
[S1] HVaverka/bevy_cubes, https://github.com/HVaverka/bevy_cubes, fetched 2026-10-31 (unofficial)
