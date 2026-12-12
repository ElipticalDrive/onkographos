# Voxel Meshing via Column Flushing

Also called: Compute Shader Voxel Meshing, Voxel Meshing v2

## Overview
Voxel Meshing via Column Flushing is a GPU-accelerated surface extraction method that converts a sparse voxel grid into a triangle mesh by sweeping along one axis and merging contiguous filled voxels into quads [S1, unofficial]. It differs from [VoxelMesherCubes](19075-voxelmeshercubes.md) by generating a single quad per merged column segment rather than individual cube faces, significantly reducing vertex and index counts for blocky geometry [S1, unofficial]. It builds on the greedy face merging concept but implements it via column flushing in compute shaders, avoiding the need for complex neighbor lookups or post-processing sorting [S1, unofficial]. The method processes the voxel grid using compute shaders, sweeping along the Y-axis (or other axes) to detect boundaries between filled and empty columns [S1, unofficial]. It maintains state for the start position and color index of active column segments [S1, unofficial]. When a boundary is detected (transition from filled to empty or vice versa, or change in color index), the current segment is "flushed" as a quad [S1, unofficial]. The method handles six face directions (-X, +X, -Y, +Y, -Z, +Z) by processing different sweep directions or by checking neighbors within the sweep [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `voxels`: A buffer of `VoxelData` structs, storing 4 voxel color indices packed into a 32-bit integer (8 bits per voxel) [S1, unofficial].
- `model_size`: A `vec3` specifying the dimensions of the voxel grid $(W, H, D)$ [S1, unofficial].

**Outputs:**
- `vertices`: A buffer of `Vertex` structs, storing positions [S1, unofficial].
- `indices`: A buffer of `uint` indices, forming triangles [S1, unofficial].
- `packedData`: A buffer of `uint` values, storing color index and face normal index per face [S1, unofficial].
- `indirect_command`: A `DrawElementsIndirectCommand` struct, with `count` updated atomically to track the number of triangles generated [S1, unofficial].

### Data Structures
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# VoxelData: { uint four_voxels; }
# Vertex: { float16_t x, y, z; }
# DrawElementsIndirectCommand: { uint count, instanceCount, firstIndex, baseVertex, baseInstance; }
```

### Numbered Steps
1. **Initialization**: For each thread (representing an $(x, z)$ coordinate in the grid if sweeping Y), initialize state variables: `prev_col_neg = 0`, `start_neg = vec3(-1)`, `prev_col_pos = 0`, `start_pos = vec3(-1)` [S1, unofficial]. These track the previous column's color index and the start position of the current segment for the negative and positive neighbors in the sweep direction [S1, unofficial].
2. **Sweep Loop**: Iterate through the Y-axis from $0$ to $H-1$ [S1, unofficial].
   a. **Get Current Voxel**: Calculate the color index `curr` for the voxel at $(x, y, z)$ [S1, unofficial]. If the voxel is empty (`curr == 0`), set `col_neg = 0` and `col_pos = 0` [S1, unofficial]. If filled, check neighbors in the X-direction (for Y-sweep) or Z-direction (for other sweeps) to determine `col_neg` and `col_pos` [S1, unofficial]. Specifically, `col_neg` is `curr` if the neighbor in the negative direction is empty, otherwise `0`. `col_pos` is `curr` if the neighbor in the positive direction is empty, otherwise `0` [S1, unofficial].
   b. **Process Faces**: For each face direction (e.g., -Y and +Y when sweeping Y):
      i. **Boundary Detection**: If the current column's color index (`col_neg` or `col_pos`) differs from the previous column's (`prev_col_neg` or `prev_col_pos`):
         - If the previous column was filled (`prev_col != 0`), flush the face segment from `start` to `current_pos - vec3(0,1,0)` (or appropriate offset) with color `prev_col` and normal index [S1, unofficial].
         - If the current column is filled (`col != 0`), update `start` to `current_pos` [S1, unofficial].
      ii. **Update State**: Set `prev_col_neg = col_neg` and `prev_col_pos = col_pos` [S1, unofficial].
   c. **End of Sweep**: After the loop, if `prev_col_neg` or `prev_col_pos` is non-zero, flush the final segment from `start` to `end_pos` (where `end_pos` is at $y = H-1$) [S1, unofficial].
3. **Flush Face**: When flushing a face:
   a. Calculate the face length as the difference in the sweep axis between `end` and `start` [S1, unofficial].
   b. Atomically add 6 to `indirect_command.count` to reserve space for 2 triangles (6 indices) [S1, unofficial].
   c. Calculate `base_idx` as the new count value [S1, unofficial].
   d. Calculate `base_vtx` as `(base_idx / 6) * 4` (4 vertices per quad) [S1, unofficial].
   e. Pack data: `packed_val = (col & 255) | (normal_idx << 8)`. Store in `packedData[base_idx / 6]` [S1, unofficial].
   f. Generate 4 vertices for the quad based on the face normal and positions [S1, unofficial].
   g. Generate 6 indices for the 2 triangles [S1, unofficial].

### Formulas
- **Voxel Index**: $idx = x + y \cdot W + z \cdot W \cdot H$ [S1, unofficial].
- **Packed Voxel Data**: $voxel\_color = (voxels[idx >> 2].four\_voxels >> (8 \cdot (idx \& 3))) \& 255$ [S1, unofficial].
- **Face Length**: $L = end_{sweep\_axis} - start_{sweep\_axis}$ [S1, unofficial].
- **Packed Data**: $packed = (color\_index \& 255) | (normal\_index \ll 8)$ [S1, unofficial].
- **Base Vertex Index**: $base\_vtx = (base\_idx / 6) \cdot 4$ [S1, unofficial].

### Parameters
- `model_size`: $(W, H, D)$, the dimensions of the voxel grid [S1, unofficial].
- `local_size`: $(16, 16, 1)$ for the compute shader [S1, unofficial].

### Edge Cases and Pitfalls
- **Boundary Handling**: Faces at the end of a column (e.g., $y = H-1$) must be explicitly flushed if a starting position is active. Failure to do so results in the last segment of the face being lost [S1, unofficial].
- **Empty Voxel Handling**: When an empty voxel is encountered, any active face segment must be flushed immediately to prevent merging with subsequent filled voxels [S1, unofficial].
- **Precision**: Using `float16_t` for vertex positions may lead to precision issues for large grids. Consider using `float` if precision is critical [G].
- **Atomic Contention**: High contention on `indirect_command.count` can reduce performance. Ensure sufficient buffer sizes for vertices, indices, and packed data [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Minimal vector support for self-contained Python pseudocode
class vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return vec3(self.x * s, self.y * s, self.z * s)

def voxel_meshing_column_flushing(voxels, model_size):
    W, H, D = model_size
    vertices = []
    indices = []
    packed_data = []
    indirect_count = [0]  # Mutable container to simulate atomicAdd

    def get_voxel(x, y, z):
        idx = x + y * W + z * W * H
        packed = voxels[idx >> 2].four_voxels
        return (packed >> (8 * (idx & 3))) & 255

    def create_face(start, end, col, normal_idx):
        face_length = end.y - start.y
        base_idx = indirect_count[0]
        indirect_count[0] += 6
        base_vtx = (base_idx // 6) * 4
        
        packed_val = (col & 255) | (normal_idx << 8)
        packed_data.append(packed_val)
        
        x_offset = 1.0 if normal_idx == 1 else 0.0
        base = start + vec3(x_offset, 0.0, 0.0)
        
        pos0 = base
        pos1 = base + vec3(0.0, 1.0 + face_length, 0.0)
        pos2 = base + vec3(0.0, 1.0 + face_length, 1.0)
        pos3 = base + vec3(0.0, 0.0, 1.0)
        
        vertices.extend([pos0, pos1, pos2, pos3])
        
        if normal_idx == 1:
            indices.extend([base_vtx, base_vtx + 2, base_vtx + 1,
                            base_vtx, base_vtx + 1, base_vtx + 2])
        else:
            # Normal index 0 (-Y face) uses consistent quad winding
            indices.extend([base_vtx, base_vtx + 1, base_vtx + 2,
                            base_vtx, base_vtx + 2, base_vtx + 3])

    for ix in range(W):
        for iz in range(D):
            prev_col_neg = 0
            start_neg = vec3(-1.0, -1.0, -1.0)
            prev_col_pos = 0
            start_pos = vec3(-1.0, -1.0, -1.0)
            
            for iy in range(H):
                curr = get_voxel(ix, iy, iz)
                
                col_neg = 0
                col_pos = 0
                
                if curr != 0:
                    neigh_col_neg = get_voxel(ix - 1, iy, iz) if ix > 0 else 0
                    neigh_col_pos = get_voxel(ix + 1, iy, iz) if ix < W - 1 else 0
                    
                    if neigh_col_neg == 0:
                        col_neg = curr
                    if neigh_col_pos == 0:
                        col_pos = curr
                
                current_pos = vec3(float(ix), float(iy), float(iz))
                
                # Process -Y face
                if col_neg != prev_col_neg:
                    if prev_col_neg != 0:
                        create_face(start_neg, current_pos - vec3(0, 1, 0), prev_col_neg, 0)
                    if col_neg != 0:
                        start_neg = current_pos
                prev_col_neg = col_neg
                
                # Process +Y face
                if col_pos != prev_col_pos:
                    if prev_col_pos != 0:
                        create_face(start_pos, current_pos - vec3(0, 1, 0), prev_col_pos, 1)
                    if col_pos != 0:
                        start_pos = current_pos
                prev_col_pos = col_pos
            
            # Flush remaining faces at end of column
            end_pos = vec3(float(ix), float(H - 1), float(iz))
            if prev_col_neg != 0:
                create_face(start_neg, end_pos, prev_col_neg, 0)
            if prev_col_pos != 0:
                create_face(start_pos, end_pos, prev_col_pos, 1)

    return vertices, indices, packed_data, indirect_count[0]
```

## Subtopics

### [Voxel Meshing via Compute Shader](23525-voxel-meshing-via-compute-shader.md)
A technique that converts a 3D voxel grid into a triangle mesh using a compute shader. It processes voxels column-by-column (along the Y-axis) to generate quads for exposed faces, using indirect draw commands to handle variable output counts without host-side buffer management. It builds on [Voxel Meshing via Column Flushing](21370-voxel-meshing-via-column-flushing.md) by replacing the host-side buffer management with GPU-side atomic counters and indirect draw calls.

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the number of voxels, as each voxel is processed once per relevant sweep direction [G].
- **Memory Complexity**: $O(F)$, where $F$ is the number of faces generated. The output buffers scale with the mesh complexity [G].
- **Performance**: Highly parallelizable on GPU due to independent column processing. Performance is limited by memory bandwidth for voxel data access and atomic operations for index generation [G].
- **Strengths**: Efficient for sparse voxel grids, reduces vertex count compared to per-voxel meshing, simple implementation in compute shaders [G].
- **Limitations**: Generates blocky meshes, not suitable for smooth surfaces. Precision issues with `float16_t` for large grids [G].

## Background
Voxel Meshing via Column Flushing is an unofficial method developed by knosvoxel, as seen in the [knosvoxel/voxel-meshing-v2](https://github.com/knosvoxel/voxel-meshing-v2) repository [S1, unofficial]. It is a variant of greedy meshing optimized for GPU compute shaders, focusing on column-based merging to reduce geometry complexity [S1, unofficial].

## Sources
[S1] knosvoxel/voxel-meshing-v2, https://github.com/knosvoxel/voxel-meshing-v2, fetched 2026-10-26 (unofficial)
