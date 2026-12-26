# Chunked Marching Cubes with Ambient Occlusion

Also called: Chunk Mesh Builder

## Overview
This method generates a static, manifold mesh from a voxel chunk by exposing only the faces of non-empty voxels that border void space [S1, unofficial]. It differs from standard Marching Cubes by operating on a per-face basis rather than interpolating vertices within cells, resulting in a blocky, axis-aligned mesh suitable for voxel terrain [S1, unofficial]. It integrates baked ambient occlusion (AO) directly into the vertex data to provide shading without per-pixel lighting calculations [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
* `chunk`: The current voxel chunk object containing a 1D array of voxel IDs (`chunk.voxels`) and its world position (`chunk_pos`) [S1, unofficial].
* `world_voxels`: The global voxel data structure allowing access to neighboring chunks [S1, unofficial].
* `CHUNK_SIZE`: The linear dimension of the chunk (e.g., 16 or 32) [S1, unofficial].
* `WORLD_W`, `WORLD_H`, `WORLD_D`: Dimensions of the world in chunks [S1, unofficial].
* `WORLD_AREA`: The area of a chunk plane (`CHUNK_SIZE * CHUNK_SIZE`), used in chunk index calculation [S1, unofficial].

**Outputs:**
* `vertex_data`: A 1D array of `uint32` values representing packed vertex attributes [S1, unofficial].

### Data Structures
**Packed Vertex Format (`uint32`)**
Each vertex is packed into a single 32-bit unsigned integer [S1, unofficial]. The bit layout from Most Significant Bit (MSB) to Least Significant Bit (LSB) is:
* `x`: 6 bits (local X coordinate relative to chunk)
* `y`: 6 bits (local Y coordinate relative to chunk)
* `z`: 6 bits (local Z coordinate relative to chunk)
* `voxel_id`: 8 bits (ID of the voxel generating this face)
* `face_id`: 3 bits (Identifier for the face orientation: Top, Bottom, Right, Left, Back, Front)
* `ao_id`: 2 bits (Index into the precomputed AO values for this face)
* `flip_id`: 1 bit (Determines diagonal winding order)

Total: 32 bits [S1, unofficial].

**Memory Allocation**
The `vertex_data` array is pre-allocated with size `CHUNK_VOL * 18 * format_size`, where `CHUNK_VOL = CHUNK_SIZE^3` and `format_size = 4` bytes (for `uint32`) [S1, unofficial]. This upper bound accounts for the maximum possible vertices if every voxel face is exposed [S1, unofficial].

### Algorithm Steps
1. **Initialization**: Calculate `CHUNK_AREA = CHUNK_SIZE * CHUNK_SIZE` and `CHUNK_VOL = CHUNK_SIZE * CHUNK_AREA` [S1, unofficial]. Initialize `vertex_data` array [S1, unofficial].
2. **Voxel Iteration**: Iterate through every voxel index `i` from `0` to `CHUNK_VOL - 1` [S1, unofficial].
    * Calculate local voxel position `(lx, ly, lz)` from `i` [S1, unofficial].
    * Calculate world position `(wx, wy, wz)` using chunk offset [S1, unofficial].
    * Retrieve `voxel_id = chunk.voxels[i]` [S1, unofficial].
3. **Empty Check**: If `voxel_id == 0` (empty), skip to the next voxel [S1, unofficial].
4. **Face Exposure Check**: For each of the 6 faces (Top, Bottom, Right, Left, Back, Front):
    * Determine the neighbor's local/world position in that direction [S1, unofficial].
    * Call `is_void(neighbor_local_pos, neighbor_world_pos, world_voxels)` [S1, unofficial].
    * If the neighbor is void (or out of bounds), the face is exposed [S1, unofficial].
5. **Ambient Occlusion Calculation**: For each exposed face:
    * Call `get_ao(local_pos, world_pos, world_voxels, plane)` to compute 4 AO values [S1, unofficial].
    * The `plane` parameter is 'X', 'Y', or 'Z' depending on the face normal [S1, unofficial].
6. **Vertex Packing**: Pack the 4 corner vertices of the face quad [S1, unofficial]. Each vertex includes:
    * Local coordinates `(lx, ly, lz)` shifted to the specific corner [S1, unofficial].
    * `voxel_id`.
    * `face_id`.
    * `ao_id` (index 0-3).
    * `flip_id` (computed below).
7. **Triangle Generation**: Add two triangles to the mesh for the quad [S1, unofficial].
    * Use `flip_id` to determine the diagonal winding order [S1, unofficial].
    * If `flip_id` is true, use one winding order; otherwise, use the opposite [S1, unofficial].
    * Each quad adds 6 vertices (2 triangles * 3 vertices) to the output buffer [S1, unofficial].

### Formulas
**Flip ID Calculation**
The diagonal winding order is determined by the sum of opposite AO values to ensure consistent normal direction [S1, unofficial]:
$$flip\_id = (ao[1] + ao[3]) > (ao[0] + ao[2])$$
Where `ao[0]`, `ao[1]`, `ao[2]`, `ao[3]` are the 4 computed AO values for the face corners [S1, unofficial].

**AO Calculation (Y-Plane Example)**
For faces perpendicular to the Y-axis (Top/Bottom), the 8 surrounding voxels are checked [S1, unofficial]. Let `a` through `h` be boolean results of `is_void()` for the 8 neighbors [S1, unofficial]. The AO values are sums of these booleans:
$$ao[0] = a + b + c$$
$$ao[1] = g + h + a$$
$$ao[2] = e + f + g$$
$$ao[3] = c + d + e$$
The specific mapping of `a-h` to spatial positions depends on the face orientation (Top vs Bottom) and the coordinate system [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_chunk_mesh(chunk, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D):
    CHUNK_AREA = CHUNK_SIZE * CHUNK_SIZE
    CHUNK_VOL = CHUNK_SIZE * CHUNK_AREA
    vertex_data = [0] * (CHUNK_VOL * 18 * 4)  # Pre-allocated uint32 array per source [S1, unofficial]
    vertex_count = 0
    chunk_pos = chunk.pos  # (cx, cy, cz)

    for i in range(CHUNK_VOL):
        lx = i % CHUNK_SIZE
        ly = (i // CHUNK_SIZE) % CHUNK_SIZE
        lz = i // CHUNK_AREA

        wx = chunk_pos.x + lx
        wy = chunk_pos.y + ly
        wz = chunk_pos.z + lz

        voxel_id = chunk.voxels[i]
        if voxel_id == 0:
            continue

        faces = [
            ('Y', 0, 1, 0, 'Top'),
            ('Y', 0, -1, 0, 'Bottom'),
            ('X', 1, 0, 0, 'Right'),
            ('X', -1, 0, 0, 'Left'),
            ('Z', 0, 0, 1, 'Front'),
            ('Z', 0, 0, -1, 'Back')
        ]

        for plane, dx, dy, dz, face_name in faces:
            nx, ny, nz = wx + dx, wy + dy, wz + dz
            if is_void(nx, ny, nz, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D):
                ao_values = get_ao((lx, ly, lz), (wx, wy, wz), world_voxels, plane, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
                flip_id = (ao_values[1] + ao_values[3]) > (ao_values[0] + ao_values[2])

                # Generate 4 corner vertices for the quad
                corners = []
                for ox in (0, 1):
                    for oz in (0, 1):
                        if plane == 'Y':
                            cx, cy, cz = lx + ox, ly, lz + oz
                        elif plane == 'X':
                            cx, cy, cz = lx, ly + oz, lz + ox
                        else:  # plane == 'Z'
                            cx, cy, cz = lx + ox, ly + oz, lz
                        corners.append((cx, cy, cz))

                # Generate 6 vertices for 2 triangles (non-indexed)
                tri_indices = [(0, 1, 2), (2, 1, 3)] if flip_id else [(0, 1, 2), (0, 2, 3)]
                for t0, t1, t2 in tri_indices:
                    for idx in (t0, t1, t2):
                        ao_id = idx
                        cx, cy, cz = corners[idx]
                        packed = pack_vertex(cx, cy, cz, voxel_id, face_name, ao_id, flip_id)
                        vertex_data[vertex_count] = packed
                        vertex_count += 1

    return vertex_data[:vertex_count]

def is_void(x, y, z, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D):
    if x < 0 or x >= WORLD_W * CHUNK_SIZE or \
       y < 0 or y >= WORLD_H * CHUNK_SIZE or \
       z < 0 or z >= WORLD_D * CHUNK_SIZE:
        return False  # Boundary check: out of bounds treated as solid [S1, unofficial]

    cx, cy, cz = x // CHUNK_SIZE, y // CHUNK_SIZE, z // CHUNK_SIZE
    lx, ly, lz = x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE
    chunk_idx = cx + cy * WORLD_W + cz * WORLD_W * WORLD_H
    if chunk_idx < 0 or chunk_idx >= WORLD_W * WORLD_H * WORLD_D:
        return False  # Out of bounds [S1, unofficial]

    chunk = world_voxels[chunk_idx]
    if chunk is None:
        return True  # Missing chunk is void
    voxel_index = lx + CHUNK_SIZE * lz + CHUNK_SIZE * CHUNK_SIZE * ly
    return chunk.voxels[voxel_index] == 0

def get_ao(local_pos, world_pos, world_voxels, plane, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D):
    x, y, z = local_pos
    wx, wy, wz = world_pos
    if plane == 'Y':
        a = is_void(wx, wy, wz - 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        b = is_void(wx - 1, wy, wz - 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        c = is_void(wx - 1, wy, wz, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        d = is_void(wx - 1, wy, wz + 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        e = is_void(wx, wy, wz + 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        f = is_void(wx + 1, wy, wz + 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        g = is_void(wx + 1, wy, wz, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        h = is_void(wx + 1, wy, wz - 1, world_voxels, CHUNK_SIZE, WORLD_W, WORLD_H, WORLD_D)
        return (a + b + c), (g + h + a), (e + f + g), (c + d + e)
    else:
        # Source only provides Y-plane AO formula [S1, unofficial]
        # [G] X and Z planes follow identical logic with axes permuted to match face orientation.
        return (0, 0, 0, 0)

def pack_vertex(x, y, z, voxel_id, face_id, ao_id, flip_id):
    face_map = {'Top': 0, 'Bottom': 1, 'Right': 2, 'Left': 3, 'Front': 4, 'Back': 5}
    fid = face_map[face_id]
    packed = 0
    packed |= (x & 0x3F) << 26
    packed |= (y & 0x3F) << 20
    packed |= (z & 0x3F) << 14
    packed |= (voxel_id & 0xFF) << 6
    packed |= (fid & 0x07) << 3
    packed |= (ao_id & 0x03) << 1
    packed |= (flip_id & 0x01)
    return packed
```

### Edge Cases and Pitfalls
* **Boundary Check**: `is_void()` must return `False` if the neighbor chunk index is out of world bounds. This prevents out-of-bounds memory access and treats world edges as solid/non-void [S1, unofficial].
* **Winding Order Consistency**: The `flip_id` logic ensures that the normal vector points outward consistently regardless of the specific AO configuration, preventing back-face culling issues [S1, unofficial].
* **Precision**: The 6-bit coordinate field limits local coordinates to 0-63. `CHUNK_SIZE` must be $\le 64$ to fit in 6 bits [S1, unofficial].

## Operating characteristics
* **Time Complexity**: $O(N)$ where $N$ is the number of voxels in the chunk. Each voxel is processed once, and for each exposed face, 8 neighbor lookups are performed [S1, unofficial].
* **Memory Complexity**: $O(N)$ for the vertex buffer, pre-allocated to the maximum possible size (`CHUNK_VOL * 18 * 4` bytes) [S1, unofficial].
* **Strengths**: Simple implementation, fast generation, baked AO reduces runtime shading cost [S1, unofficial].
* **Limitations**: Blocky geometry (no smooth surfaces), fixed resolution, high memory usage for large chunks due to pre-allocation [S1, unofficial].
* **When to use**: Voxel-based games or applications where performance is critical and blocky aesthetic is acceptable [S1, unofficial].
* **When not to use**: Applications requiring smooth surfaces or dynamic mesh deformation [S1, unofficial].

## Background
This method is derived from procedural voxel world generation techniques, specifically as implemented in the "PYVOXEL-Procedural-World" project [S1, unofficial]. It is a variant of greedy meshing or face culling techniques adapted for chunk-based rendering [S1, unofficial].

## Sources
[S1] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
