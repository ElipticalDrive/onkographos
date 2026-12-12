# Level 1 Triangle-Voxel Classification

Also called: CUDAClassifyTessellationKernel [S1, unofficial]

## Overview
Level 1 Triangle-Voxel Classification classifies input triangles into a coarse 3D voxel grid by mapping vertices to voxel indices and testing overlap with all candidate voxels the triangle spans [S1, unofficial]. It solves the problem of spatial indexing for volume rendering by creating a list of candidate triangles for every voxel, enabling efficient downstream processing [S1, unofficial].

## How it works
**Inputs:**
- `trianglesCUDAData`: Flat float array, stride 9 per triangle (v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z) [S1, unofficial].
- `objBoxMin`, `objBoxMax`: Scene bounding box coordinates (float3) [S1, unofficial].
- `numDiv`: 3D grid resolution (int3: numDiv.x, numDiv.y, numDiv.z) [S1, unofficial].
- `boxExtents`: Voxel size parameter (float3) [S1, unofficial].
- `inOutCUDAData`, `voxelTriCountCUDAData`, `voxelTriIndexCUDAData`: Buffers for voxel triangle lists [S1, unofficial].
- `triBufferLen`: Maximum number of triangles allocated per voxel in the buffer [S1, unofficial].

**Outputs:**
- Populated `voxelTriIndexCUDAData` and `voxelTriCountCUDAData` indicating which triangles intersect which voxels [S1, unofficial].

**Data Structures:**
- Voxel grid is indexed linearly: `index = r * numDiv.y * numDiv.x + q * numDiv.x + p`, where `(p, q, r)` are the voxel coordinates [S1, unofficial].
- Each voxel maintains a list of triangle indices, capped at `triBufferLen` [S1, unofficial].

**Steps:**
1. Each thread processes one triangle. Extract 3 vertices from `trianglesCUDAData` at offset `t*9` [S1, unofficial].
2. Map each vertex to voxel indices. For vertex $i \in \{0, 1, 2\}$:
   $$ \text{boxNumX}_i = \left\lfloor \frac{\text{vertex}_i.x - \text{objBoxMin}.x}{\text{objBoxMax}.x - \text{objBoxMin}.x} \times \text{numDiv}.x \right\rfloor $$
   $$ \text{boxNumY}_i = \left\lfloor \frac{\text{vertex}_i.y - \text{objBoxMin}.y}{\text{objBoxMax}.y - \text{objBoxMin}.y} \times \text{numDiv}.y \right\rfloor $$
   $$ \text{boxNumZ}_i = \left\lfloor \frac{\text{vertex}_i.z - \text{objBoxMin}.z}{\text{objBoxMax}.z - \text{objBoxMin}.z} \times \text{numDiv}.z \right\rfloor $$
   Clamp boundary: if $\text{boxNumX}_i == \text{numDiv}.x$ and $\text{vertex}_i.x == \text{objBoxMax}.x$, then $\text{boxNumX}_i \leftarrow \text{boxNumX}_i - 1$. Repeat for Y and Z [S1, unofficial].
3. Compute min/max box indices across the 3 vertices:
   $$ \text{minBoxX} = \min(\text{boxNumX}_0, \text{boxNumX}_1, \text{boxNumX}_2) $$
   $$ \text{maxBoxX} = \max(\text{boxNumX}_0, \text{boxNumX}_1, \text{boxNumX}_2) $$
   Repeat for Y and Z [S1, unofficial].
4. Iterate $p$ from $\text{minBoxX}$ to $\text{maxBoxX}$, $q$ from $\text{minBoxY}$ to $\text{maxBoxY}$, $r$ from $\text{minBoxZ}$ to $\text{maxBoxZ}$ [S1, unofficial].
5. For each voxel $(p, q, r)$, compute box midpoint:
   $$ \text{boxMidPoint}.x = (p + 0.5) \times \text{boxExtents}.x \times 2 + \text{objBoxMin}.x $$
   $$ \text{boxMidPoint}.y = (q + 0.5) \times \text{boxExtents}.y \times 2 + \text{objBoxMin}.y $$
   $$ \text{boxMidPoint}.z = (r + 0.5) \times \text{boxExtents}.z \times 2 + \text{objBoxMin}.z $$
   [S1, unofficial].
6. Call `TriBoxOverlapCUDA(boxMidPoint, boxExtent, triVerts)` [S1, unofficial]. If overlap, compute linear index: $r \times \text{numDiv}.y \times \text{numDiv}.x + q \times \text{numDiv}.x + p$ [S1, unofficial]. Add triangle index to voxel list via `AddPointToVoxel` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_triangle(t, triangles, objBoxMin, objBoxMax, numDiv, boxExtents, voxel_lists, tri_buffer_len):
    v0 = triangles[t*9 : t*9+3]
    v1 = triangles[t*9+3 : t*9+6]
    v2 = triangles[t*9+6 : t*9+9]
    
    def map_vertex(v, axis):
        idx = int((v[axis] - objBoxMin[axis]) / (objBoxMax[axis] - objBoxMin[axis]) * numDiv[axis])
        if idx == numDiv[axis] and v[axis] == objBoxMax[axis]:
            idx -= 1
        return idx

    bx0, by0, bz0 = map_vertex(v0, 0), map_vertex(v0, 1), map_vertex(v0, 2)
    bx1, by1, bz1 = map_vertex(v1, 0), map_vertex(v1, 1), map_vertex(v1, 2)
    bx2, by2, bz2 = map_vertex(v2, 0), map_vertex(v2, 1), map_vertex(v2, 2)
    
    min_x, max_x = min(bx0, bx1, bx2), max(bx0, bx1, bx2)
    min_y, max_y = min(by0, by1, by2), max(by0, by1, by2)
    min_z, max_z = min(bz0, bz1, bz2), max(bz0, bz1, bz2)
    
    for p in range(min_x, max_x + 1):
        for q in range(min_y, max_y + 1):
            for r in range(min_z, max_z + 1):
                cx = (p + 0.5) * boxExtents[0] * 2 + objBoxMin[0]
                cy = (q + 0.5) * boxExtents[1] * 2 + objBoxMin[1]
                cz = (r + 0.5) * boxExtents[2] * 2 + objBoxMin[2]
                
                # Standard SAT-based AABB-Triangle intersection test [G]
                overlap = True 
                
                if overlap:
                    idx = r * numDiv[1] * numDiv[0] + q * numDiv[0] + p
                    if len(voxel_lists[idx]) < tri_buffer_len:
                        voxel_lists[idx].append(t)
```

**Edge Cases:**
- Vertices exactly on `objBoxMax` must be clamped to the last voxel index to prevent out-of-bounds access [S1, unofficial].
- If `triBufferLen` is exceeded, triangles may be dropped or require a dynamic resizing strategy not specified in the source [S1, unofficial].

## Subtopics

### [Level 2 Triangle-Voxel Classification](5512-level-2-triangle-voxel-classification.md)
Refines the coarse classification into a finer grid using ray casting within sub-voxels. Choose when high-topology accuracy is needed.

### [Occupancy Grid Voxelization](6958-occupancy-grid-voxelization.md)
Converts mesh to boolean occupancy grid. Choose when binary representation is sufficient and topological precision is less critical.

### Triangle Binning (Pass A)
Calculates source triangle index `ix_src_triangle = gl_GlobalInvocationID.x` and returns if `ix_src_triangle >= n_triangles` [S2, unofficial]. Computes vertex indices `index_offset = first_index + 3 * ix_src_triangle`, retrieves `i0, i1, i2` from the `indices` buffer offset by `first_vertex`, and gets world positions `p0_model, p1_model, p2_model` from the `vertices` buffer [S2, unofficial]. Transforms vertices to cascade local space: `p = (model_matrix * vec4(p_model, 1.0)).xyz - anchors[target_cascade].xyz` [S2, unofficial]. Uses UBO `BinningAUBO` containing `mat4 model_matrix`, `vec4 diffuse`, `vec4 emissive`, `uint target_cascade`, `uint bin_group_offset`, `uint buffer_group_index`, `uint buffer_group_offset`, `uint n_triangles`, `uint first_index`, `uint first_vertex` [S2, unofficial]. Buffer layout includes `uint n_buffered_triangles[2]` and `Triangle buf[]`, where `Triangle` layout matches the voxelization format [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].

## Background
Originated in the GPView project by idealab-isu, this method is part of a pipeline for real-time volume rendering from mesh data [S1, unofficial]. It is designed for GPU execution, utilizing CUDA kernels for parallel processing [S1, unofficial].

## Sources
[S1] idealab-isu/GPView, https://github.com/idealab-isu/GPView, fetched 2026-10-26 (unofficial)
[S2] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
