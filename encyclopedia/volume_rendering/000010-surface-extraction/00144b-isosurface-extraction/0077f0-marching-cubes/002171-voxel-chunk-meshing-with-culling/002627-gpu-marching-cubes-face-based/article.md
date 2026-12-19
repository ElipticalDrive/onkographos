# GPU Marching Cubes (Face-based)

Also called: Chunk-based Surface Extraction

## Overview
A GPU-based surface extraction method that generates a triangle mesh from a voxel grid by processing each voxel independently on the GPU [S1, unofficial]. It outputs vertices and indices into global buffers using atomic counters for parallel write safety [S1, unofficial]. It differs from its parent, [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md), by operating on fixed-size chunks processed in parallel compute workgroups with explicit vertex and index buffer management, rather than returning a simple list of quads [S1, unofficial]. It differs from [Chunked Marching Cubes Terrain Generation](21462-chunked-marching-cubes-terrain-generation.md) by using a face-based extraction that generates quads for exposed faces, rather than the classic Marching Cubes algorithm which interpolates vertices along edges to create triangles [S1, unofficial].

## How it works
The method processes a 3D voxel grid divided into chunks [G]. Each chunk is processed by a compute shader where threads map to voxels [S1, unofficial]. The algorithm checks each voxel's six neighbors; if a neighbor is empty (material ID 0 or out of bounds), it allocates space for a quad (two triangles) and writes the vertex data [S1, unofficial][G].

### Inputs and Outputs
**Inputs:**
*   `uVoxels`: A readonly `std430` buffer (binding 1) containing the voxel data as a 1D array representation of a 3D grid [S1, unofficial].
*   `uChunkFeedback`: A readonly `std430` buffer (binding 7) containing `ChunkFeedback` structs for each chunk, providing offsets and counts [S1, unofficial].
*   `CHUNK_SIZE`: The dimension of the voxel chunk processed by the compute shader [S1, unofficial].

**Outputs:**
*   `VertexBuffer`: A writeonly `std430` buffer (binding 2) storing the generated vertices [S1, unofficial].
*   `IndexBuffer`: A writeonly `std430` buffer (binding 3) storing the generated indices [S1, unofficial].
*   `FeedbackBuffer`: A readonly `std430` buffer (binding 6) storing `DrawCommandData` structs for draw command generation [S1, unofficial].

### Data Structures
**Vertex Struct:**
*   `position`: `float3` (px, py, pz) [S1, unofficial].
*   `texcoord`: `float2` (tx, ty) [S1, unofficial].
*   `normal`: `float3` (nx, ny, nz) [S1, unofficial].
*   Total: 10 floats [S1, unofficial].

**GeometryData Struct:**
*   `vertexCount`: `uint` [S1, unofficial].
*   `indexCount`: `uint` [S1, unofficial].

**ChunkFeedback Struct:**
*   `vertexOffset`: `uint` [S1, unofficial].
*   `vertexCount`: `uint` [S1, unofficial].
*   `indexOffset`: `uint` [S1, unofficial].
*   `indexCount`: `uint` [S1, unofficial].

**DrawCommandData Struct:**
*   `indexCount`: `uint` [S1, unofficial].
*   `instanceCount`: `int` [S1, unofficial].
*   `firstIndex`: `uint` [S1, unofficial].
*   `vertexOffset`: `int` [S1, unofficial].
*   `firstInstance`: `uint` [S1, unofficial].

### Steps
1.  **Initialization**: Thread 0 in each workgroup calculates the chunk index using `gl_WorkGroupID` with the formula `sChunkIndex = gl_WorkGroupID.x + 10 * (gl_WorkGroupID.y + 10 * gl_WorkGroupID.z)` [S1, unofficial]. It loads the chunk's `vertexOffset`, `indexOffset`, `vertexCount`, and `indexCount` from `uChunkFeedback` into shared memory variables `sVertexOffset`, `sIndexOffset`, `sVertexCount`, `sIndexCount` [S1, unofficial].
2.  **Voxel Check**: Each thread calculates its global voxel index using `to1D(gl_GlobalInvocationID)` [S1, unofficial]. If `uVoxels.data[globalVoxelIndex] > 0`, it proceeds to extract faces; otherwise, it skips [S1, unofficial].
3.  **Face Extraction**: For each of the 6 directions (+X, -X, +Y, -Y, +Z, -Z), the thread checks the neighbor voxel [S1, unofficial].
    *   The neighbor coordinate is calculated by adding `ivec3(1, 0, 0)`, `ivec3(-1, 0, 0)`, etc., to the current voxel's coordinate [S1, unofficial].
    *   The `hasVoxel` function checks if the neighbor coordinate is within `[0, CHUNK_SIZE)` to prevent out-of-bounds access [S1, unofficial]. If the neighbor is out of bounds or empty (returns false), the face is exposed [S1, unofficial].
    *   If exposed, the thread allocates 4 vertices and 6 indices using `atomicAdd` on `sVertexOffset` and `sIndexOffset` [S1, unofficial].
    *   Vertices are set at positions relative to the current coordinate with the appropriate normal (e.g., `(1.0, 0.0, 0.0)` for +X) [S1, unofficial].
    *   Indices are set to `[0, 1, 2, 2, 3, 0]` [S1, unofficial].
4.  **Finalization**: After all threads finish, the chunk's feedback data is updated with the final counts and offsets for draw command generation [S1, unofficial].

### Formulas
**1D Index Calculation:**
$$ idx = x + \text{CHUNK\_SIZE} \times (y + \text{CHUNK\_SIZE} \times z) $$
where $x, y, z$ are the 3D coordinates within the chunk [S1, unofficial].

**3D Coordinate from 1D Index:**
$$ x = idx \% \text{CHUNK\_SIZE} $$
$$ y = (idx / \text{CHUNK\_SIZE}) \% \text{CHUNK\_SIZE} $$
$$ z = idx / (\text{CHUNK\_SIZE} \times \text{CHUNK\_SIZE}) $$
[S1, unofficial]

### Parameters
*   `CHUNK_SIZE`: 80 [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Check**: The `hasVoxel` function explicitly checks if coordinates are within `[0, CHUNK_SIZE)` to prevent out-of-bounds access when checking neighbors at chunk edges [S1, unofficial]. Out-of-bounds neighbors are treated as empty, effectively implementing an "air" boundary policy [G].
*   **Atomic Contention**: Multiple threads may attempt to write to the same vertex/offset locations if not carefully managed, though the use of `atomicAdd` ensures safe allocation [S1, unofficial].
*   **Precision**: Vertex positions are stored as floats relative to integer grid coordinates; standard single-precision floating-point arithmetic is sufficient for unit-sized chunks [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_marching_cubes_face_based(chunk_data, chunk_size=80):
    """
    Simulates the GPU face-based voxel meshing algorithm in Python.
    Allocates 4 vertices and 6 indices per exposed face.
    """
    vertices = []
    indices = []
    vertex_offset = 0
    index_offset = 0

    def get_voxel(x, y, z):
        if x < 0 or x >= chunk_size or y < 0 or y >= chunk_size or z < 0 or z >= chunk_size:
            return 0
        return chunk_data[x + chunk_size * (y + chunk_size * z)]

    for idx in range(chunk_size ** 3):
        x = idx % chunk_size
        y = (idx // chunk_size) % chunk_size
        z = idx // (chunk_size * chunk_size)

        if get_voxel(x, y, z) == 0:
            continue

        faces = [
            (0, 1, (1.0, 0.0, 0.0)), (0, -1, (-1.0, 0.0, 0.0)),
            (1, 1, (0.0, 1.0, 0.0)), (1, -1, (0.0, -1.0, 0.0)),
            (2, 1, (0.0, 0.0, 1.0)), (2, -1, (0.0, 0.0, -1.0))
        ]

        for axis, dir, normal in faces:
            nx, ny, nz = x, y, z
            if axis == 0: nx += dir
            elif axis == 1: ny += dir
            elif axis == 2: nz += dir

            if get_voxel(nx, ny, nz) != 0:
                continue

            base_v = vertex_offset
            base_i = index_offset
            vertex_offset += 4
            index_offset += 6

            slice_coord = (x if axis == 0 else (y if axis == 1 else z))
            if dir == 1:
                slice_coord += 1

            u_axis = (axis + 1) % 3
            v_axis = (axis + 2) % 3

            for du in (0, 1):
                for dv in (0, 1):
                    vx, vy, vz = x, y, z
                    if axis == 0: vx = slice_coord
                    elif axis == 1: vy = slice_coord
                    else: vz = slice_coord
                    if u_axis == 0: vx += du
                    elif u_axis == 1: vy += du
                    else: vz += du
                    if v_axis == 0: vx += dv
                    elif v_axis == 1: vy += dv
                    else: vz += dv
                    vertices.append((float(vx), float(vy), float(vz)))

            indices.extend([base_i, base_i+1, base_i+2, base_i+2, base_i+3, base_i+0])

    return vertices, indices, vertex_offset, index_offset
```

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of voxels in the chunk, as each voxel is processed by a thread [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Scaling**: Not given in the sources [S1, unofficial].
*   **Strengths**: Parallel processing on GPU, efficient culling of internal faces, simple data structure [S1, unofficial].
*   **Limitations**: Fixed chunk size (80), potential atomic contention, no smoothing or interpolation [S1, unofficial].
*   **When to use**: Not given in the sources [S1, unofficial].
*   **When not to use**: Not given in the sources [S1, unofficial].

## Background
The method is part of the `UnityVoxelMeshGPU` project by artnas [S1, unofficial]. It is designed for use in Unity, leveraging its compute shader infrastructure [S1, unofficial].

## Sources
[S1] artnas/UnityVoxelMeshGPU, https://github.com/artnas/UnityVoxelMeshGPU, fetched 2026-10-27 (unofficial)
