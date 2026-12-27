# GPU Marching Cubes First Pass

Also called: Compute mesh stage 0

## Overview
The GPU Marching Cubes First Pass is a compute shader stage that processes a 3D voxel grid to generate triangle vertices and edge masks for Marching Cubes surface extraction. It uses subgroup operations for atomic counter management to allocate vertex memory efficiently. It sets itself apart from its siblings by performing the initial vertex generation and edge mask packing in a single pass per voxel, relying on subgroup-level atomics to handle concurrent writes to the vertex buffer without global synchronization barriers for every write.

## How it works
### Inputs and Outputs
**Inputs:**
- `volume_buffer`: A read-only storage buffer of `f32` values representing voxel densities.
- `config`: A uniform buffer containing `iso_value` (the threshold for surface extraction).
- `GRID_WIDTH`, `GRID_HEIGHT`, `GRID_DEPTH`: Constants defining the dimensions of the voxel grid.
- `WORKGROUP_SIZE`: The number of threads per workgroup (256).

**Outputs:**
- `vertex_buffer`: A storage buffer of `f32` where vertices are written as contiguous `vec3<f32>` (9 bytes per vertex, packed as 3 floats).
- `edge_buffer`: A storage buffer of `u32` where each entry stores a packed edge mask and the starting vertex index for that voxel.
- `GeometryCounters`: A storage buffer containing atomic counters for `vertex_count` and `index_count`.

### Data Structures
**ShaderConfig:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct ShaderConfig {
    f32 iso_value;
};
```

**GeometryCounters:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct GeometryCounters {
    atomic<u32> vertex_count;
    atomic<u32> index_count;
};
```

**VERTEX_TABLE:**
An array of 8 `vec3<f32>` defining the corner positions of a unit cube:
`[(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)]`

**Edge Masks:**
The `edge_buffer` stores a packed `u32` entry. The lower bits represent the edge mask (indicating which edges intersect the isosurface), and the upper bits store the vertex index offset allocated for this voxel. Specific mask constants are used:
- `BASE_INSIDE_BIT`: Bit corresponding to the base voxel's inside status.
- `TOP_INSIDE_BIT`: Bit corresponding to the top voxel's inside status.
- `MASK_OFFSET_E0`, `MASK_OFFSET_E3`, `MASK_OFFSET_E8`: Bits indicating intersections on the X, Y, and Z edges respectively.

### Algorithm Steps
1.  **Calculate Global Voxel ID:**
    Compute the global voxel ID from the global thread ID.
    $$ id.x = global\_id.x \pmod{GRID\_WIDTH} $$
    $$ id.y = (global\_id.x / GRID\_WIDTH) \pmod{GRID\_HEIGHT} $$
    $$ id.z = global\_id.x / (GRID\_WIDTH \times GRID\_HEIGHT) $$
    Compute the base index in the volume buffer:
    $$ slice = GRID\_WIDTH \times GRID\_HEIGHT $$
    $$ base\_idx = id.x + (id.y \times GRID\_WIDTH) + (id.z \times slice) $$

2.  **Boundary Check:**
    Determine if the voxel is within the grid bounds:
    $$ is\_in\_grid = (id.x < GRID\_WIDTH) \land (id.y < GRID\_HEIGHT) \land (id.z < GRID\_DEPTH) $$
    If `is_in_grid` is false, skip processing for this thread.

3.  **Read Base Voxel and Determine Inside Status:**
    Read the density value:
    $$ d_{000} = volume\_buffer[base\_idx] $$
    Determine the inside bit for the base corner:
    $$ b_{000} = (d_{000} < config.iso\_value) $$
    Initialize the local mask:
    $$ local\_mask = select(0u, BASE\_INSIDE\_BIT, b_{000}) $$

4.  **Process Edge 0 (X-axis):**
    If $id.x < GRID\_WIDTH - 1$:
    - Read adjacent density: $d_{100} = volume\_buffer[base\_idx + 1]$.
    - Determine inside bit: $b_{100} = (d_{100} < config.iso\_value)$.
    - If $b_{000} \neq b_{100}$:
        - Calculate interpolation factor: $t = (config.iso\_value - d_{000}) / (d_{100} - d_{000})$.
        - Compute vertex position: $v = mix(VERTEX\_TABLE[0], VERTEX\_TABLE[1], t) + local\_offset$.
        - Store vertex in temporary buffer `owned_vertices`.
        - Increment `owned_vertices` count.
        - Set mask bit: $local\_mask |= MASK\_OFFSET\_E0$.

5.  **Process Edge 3 (Y-axis):**
    If $id.y < GRID\_HEIGHT - 1$:
    - Read adjacent density: $d_{010} = volume\_buffer[base\_idx + GRID\_WIDTH]$.
    - Determine inside bit: $b_{010} = (d_{010} < config.iso\_value)$.
    - Set mask bit: $local\_mask |= select(0u, TOP\_INSIDE\_BIT, b_{010})$.
    - If $b_{000} \neq b_{010}$:
        - Calculate interpolation factor: $t = (config.iso\_value - d_{000}) / (d_{010} - d_{000})$.
        - Compute vertex position: $v = mix(VERTEX\_TABLE[0], VERTEX\_TABLE[2], t) + local\_offset$.
        - Store vertex in `owned_vertices`.
        - Increment `owned_vertices` count.
        - Set mask bit: $local\_mask |= MASK\_OFFSET\_E3$.

6.  **Process Edge 8 (Z-axis):**
    If $id.z < GRID\_DEPTH - 1$:
    - Read adjacent density: $d_{001} = volume\_buffer[base\_idx + slice]$.
    - Determine inside bit: $b_{001} = (d_{001} < config.iso\_value)$.
    - If $b_{000} \neq b_{001}$:
        - Calculate interpolation factor: $t = (config.iso\_value - d_{000}) / (d_{001} - d_{000})$.
        - Compute vertex position: $v = mix(VERTEX\_TABLE[0], VERTEX\_TABLE[4], t) + local\_offset$.
        - Store vertex in `owned_vertices`.
        - Increment `owned_vertices` count.
        - Set mask bit: $local\_mask |= MASK\_OFFSET\_E8$.

7.  **Reserve Vertex Indices:**
    Call `reserve_and_distributed(owned_vertices, subgroup_invocation_id)` to allocate global vertex indices. This function uses subgroup operations to sum the requested vertices, atomically add to the global counter, and distribute offsets within the subgroup.

8.  **Write Vertices:**
    If `is_in_grid` is true:
    - Loop $i$ from 0 to `owned_vertices`:
        - Write $vertices[i].x, .y, .z$ to `vertex_buffer[(vertex_idx + i) * 3 + 0..2]`.

9.  **Write Edge Mask:**
    If `is_in_grid` is true:
    - Write `packed_entry = local_mask | vertex_idx` to `edge_buffer[base_idx]`.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
GRID_WIDTH = 64
GRID_HEIGHT = 64
GRID_DEPTH = 64
WORKGROUP_SIZE = 256

# VERTEX_TABLE: 8 vec3<f32> corners of a unit cube
VERTEX_TABLE = [
    vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0), vec3(1, 1, 0),
    vec3(0, 0, 1), vec3(1, 0, 1), vec3(0, 1, 1), vec3(1, 1, 1)
]

# Mask constants (example values, exact bits depend on implementation)
BASE_INSIDE_BIT = 1
TOP_INSIDE_BIT = 2
MASK_OFFSET_E0 = 4
MASK_OFFSET_E3 = 8
MASK_OFFSET_E8 = 16

def reserve_and_distributed(requested_size: u32, thread_id: u32) -> u32:
    """
    Allocates vertex indices using subgroup operations.
    """
    # Sum requested sizes within the subgroup
    total = subgroup_add(requested_size)
    
    base_offset = 0
    # Only one thread updates the global atomic counter
    if thread_id == 0:
        base_offset = atomic_add(&global_vertex_counter.vertex_count, total)
    
    # Broadcast the base offset to all threads in the subgroup
    shared_base = subgroup_broadcast_first(base_offset)
    
    # Calculate local offset within the subgroup allocation
    local_offset = subgroup_exclusive_add(requested_size)
    
    return shared_base + local_offset

def main():
    global_id = get_global_id() # Assuming 1D global ID for simplicity based on notes
    subgroup_invocation_id = get_subgroup_invocation_id()
    
    # 1. Calculate Global Voxel ID
    id_x = global_id % GRID_WIDTH
    id_y = (global_id / GRID_WIDTH) % GRID_HEIGHT
    id_z = global_id / (GRID_WIDTH * GRID_HEIGHT)
    
    slice = GRID_WIDTH * GRID_HEIGHT
    base_idx = id_x + (id_y * GRID_WIDTH) + (id_z * slice)
    
    # 2. Boundary Check
    is_in_grid = (id_x < GRID_WIDTH) and (id_y < GRID_HEIGHT) and (id_z < GRID_DEPTH)
    
    if not is_in_grid:
        return

    # 3. Read Base Voxel
    d000 = volume_buffer[base_idx]
    b000 = d000 < config.iso_value
    
    local_mask = 0
    if b000:
        local_mask |= BASE_INSIDE_BIT
        
    owned_vertices = 0
    temp_vertices = [] # Local storage for vertices generated by this thread
    
    # 4. Process Edge 0 (X-axis)
    if id_x < GRID_WIDTH - 1:
        d100 = volume_buffer[base_idx + 1]
        b100 = d100 < config.iso_value
        if b000 != b100:
            t = (config.iso_value - d000) / (d100 - d000)
            v = mix(VERTEX_TABLE[0], VERTEX_TABLE[1], t)
            temp_vertices.append(v)
            owned_vertices += 1
            local_mask |= MASK_OFFSET_E0
            
    # 5. Process Edge 3 (Y-axis)
    if id_y < GRID_HEIGHT - 1:
        d010 = volume_buffer[base_idx + GRID_WIDTH]
        b010 = d010 < config.iso_value
        if b010:
            local_mask |= TOP_INSIDE_BIT
        if b000 != b010:
            t = (config.iso_value - d000) / (d010 - d000)
            v = mix(VERTEX_TABLE[0], VERTEX_TABLE[2], t)
            temp_vertices.append(v)
            owned_vertices += 1
            local_mask |= MASK_OFFSET_E3
            
    # 6. Process Edge 8 (Z-axis)
    if id_z < GRID_DEPTH - 1:
        d001 = volume_buffer[base_idx + slice]
        b001 = d001 < config.iso_value
        if b000 != b001:
            t = (config.iso_value - d000) / (d001 - d000)
            v = mix(VERTEX_TABLE[0], VERTEX_TABLE[4], t)
            temp_vertices.append(v)
            owned_vertices += 1
            local_mask |= MASK_OFFSET_E8
            
    # 7. Reserve Vertex Indices
    vertex_idx = reserve_and_distributed(owned_vertices, subgroup_invocation_id)
    
    # 8. Write Vertices
    for i in range(owned_vertices):
        v = temp_vertices[i]
        vertex_buffer[(vertex_idx + i) * 3 + 0] = v.x
        vertex_buffer[(vertex_idx + i) * 3 + 1] = v.y
        vertex_buffer[(vertex_idx + i) * 3 + 2] = v.z
        
    # 9. Write Edge Mask
    packed_entry = local_mask | vertex_idx
    edge_buffer[base_idx] = packed_entry
```

### Parameters
- `GRID_WIDTH`: 64
- `GRID_HEIGHT`: 64
- `GRID_DEPTH`: 64
- `WORKGROUP_SIZE`: 256 threads per workgroup.
- Dispatch: 1024 workgroups in X, 1 in Y, 1 in Z.

### Edge Cases and Pitfalls
- **Boundary Checks:** Edge evaluations for X, Y, and Z axes are guarded by `id.x < GRID_WIDTH - 1`, etc., to prevent out-of-bounds reads from `volume_buffer` [S1, unofficial].
- **Subgroup Safety:** Subgroup math (`reserve_and_distributed`) runs for all threads regardless of boundary validity, but vertex and mask writes are guarded by `is_in_grid` [S1, unofficial].
- **Precision:** Division by zero in interpolation factor calculation if `d100 == d000` (or similar for other edges). This is not explicitly handled in the notes, but standard practice requires a guard or epsilon [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the grid. Each voxel is processed by one thread.
- **Memory Complexity:** $O(V + E)$ where $V$ is the number of vertices and $E$ is the number of voxels (for the edge buffer).
- **Performance:** The use of subgroup atomics reduces contention compared to global atomics for every vertex write. The method is efficient for dense grids.
- **Strengths:** Single-pass vertex generation, efficient memory allocation via subgroup operations.
- **Limitations:** Requires careful handling of boundary conditions. Subgroup operations are hardware-dependent (e.g., NVIDIA, AMD, Intel have different subgroup sizes and capabilities).

## Background
The GPU Marching Cubes First Pass is part of the `bevy_cubes` project by HVaverka. It is an unofficial implementation designed for real-time volume rendering in the Bevy game engine. It builds on the principles of GPU-based Marching Cubes, optimizing for modern GPU architectures with subgroup support.

## Sources
[S1] HVaverka/bevy_cubes, https://github.com/HVaverka/bevy_cubes, fetched 2026-10-31 (unofficial)
