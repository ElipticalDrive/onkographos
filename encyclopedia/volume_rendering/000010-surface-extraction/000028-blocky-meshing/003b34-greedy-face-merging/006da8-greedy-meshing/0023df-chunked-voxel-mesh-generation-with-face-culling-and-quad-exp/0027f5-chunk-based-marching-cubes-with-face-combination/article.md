# Chunk-based Marching Cubes with Face Combination

Also called: Chunk Meshing

## Overview
Chunk-based Marching Cubes with Face Combination is a voxel meshing algorithm that processes 3D voxel data in fixed-size cubic chunks to generate triangle meshes for visible surfaces [S1, unofficial]. It differs from standard Marching Cubes by operating on discrete voxel indices rather than scalar fields, and it explicitly combines adjacent coplanar faces into quads to reduce vertex count and draw calls [S1, unofficial].

## How it works
**Inputs:**
- A 3D array of voxels, where each voxel contains at least an `index` field (byte) representing material or occupancy [S1, unofficial].
- A chunk size constant, `Constants.ChunkSize`, defining the cubic dimensions of the processing unit [S1, unofficial].
- A boolean flag `m.ShouldMeshBetweenChunks` controlling boundary behavior [S1, unofficial].
- Neighbor chunk references for boundary visibility checks [S1, unofficial].

**Outputs:**
- A list of vertex records forming quads for visible, combined faces [S1, unofficial].

**Data Structures:**
- **Voxel:** A struct containing at least `index` (byte). Memory is contiguous within a chunk [S1, unofficial].
- **Visit Pointer Array:** A 1D integer array aligned with the voxel layout, used to mark processed faces [S1, unofficial]. Each entry stores a `comparison` token unique to the current chunk processing pass [S1, unofficial].
- **Mesh Data Buffer:** A dynamic list of vertex records [S1, unofficial]. Each vertex stores position `(x, y, z)`, normal `(nx, ny, nz)`, texture coordinates `(u, v)`, and `textureID` [S1, unofficial].

**Steps:**
1. **Initialize:** Set a unique `comparison` token for the current chunk pass [S1, unofficial].
2. **Iterate Voxels:** Loop through each voxel `(i, j, k)` in the chunk [S1, unofficial].
3. **Check Faces:** For each of the 6 face directions, check if the face has been meshed by comparing the visit pointer against `comparison` [S1, unofficial].
4. **Visibility Check:** If not meshed, call `DrawFace` to determine visibility [S1, unofficial].
   - **Common Logic:** `DrawFace` checks if the adjacent voxel's `index` is 0 (empty) [S1, unofficial]. If so, the face is visible [S1, unofficial].
   - **Boundary Logic:** If the face is at a chunk boundary, check `m.ShouldMeshBetweenChunks` [S1, unofficial]. If true, render [S1, unofficial]. If false, check if the neighbor chunk is allocated [S1, unofficial]. If not allocated, assume empty and render [S1, unofficial]. If allocated, sample the neighbor voxel [S1, unofficial].
5. **Mark Meshed:** If visible, mark the face as meshed by setting the visit pointer to `comparison` [S1, unofficial].
6. **Combine Faces:** Iterate along the two axes parallel to the face plane [S1, unofficial]. Check if adjacent voxels have the same `index`, are visible, and are not yet meshed [S1, unofficial]. If valid, mark them meshed and increment the span counters `length_a` and `length_b` [S1, unofficial].
7. **Generate Triangles:** For each combined face of size `length_a` by `length_b`, generate two triangles forming a quad [S1, unofficial]. Set the normal based on face direction and map texture coordinates based on position [S1, unofficial].
8. **Repeat:** Continue until all voxels and faces are processed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_chunk(voxels, chunk_size, should_mesh_between_chunks, neighbor_chunks):
    stride_y = chunk_size
    stride_z = chunk_size * chunk_size
    num_voxels = chunk_size ** 3
    visit_array = [0] * num_voxels
    mesh_data = []
    comparison = 1

    def get_voxel(i, j, k):
        return voxels[i * stride_z + j * stride_y + k]

    def is_visible(i, j, k, dx, dy, dz, index):
        ni, nj, nk = i + dx, j + dy, k + dz
        if ni < 0 or ni >= chunk_size or nj < 0 or nj >= chunk_size or nk < 0 or nk >= chunk_size:
            if should_mesh_between_chunks:
                return True
            neighbor = neighbor_chunks.get((i, j, k), (dx, dy, dz))
            if neighbor is None or not neighbor.allocated:
                return True
            return neighbor.voxel.index == 0
        return get_voxel(ni, nj, nk).index == 0

    def generate_quad(i, j, k, dx, dy, dz, nx, ny, nz, length_a, length_b):
        # length_a corresponds to Y-axis span, length_b to X-axis span for Z+ face
        # Generates two triangles forming a quad
        mesh_data.append((i, j, k + dz, nx, ny, nz, 0, 0, index))
        mesh_data.append((i + length_b, j, k + dz, nx, ny, nz, 1, 0, index))
        mesh_data.append((i, j + length_a, k + dz, nx, ny, nz, 0, 1, index))
        mesh_data.append((i + length_b, j + length_a, k + dz, nx, ny, nz, 1, 1, index))

    for i in range(chunk_size):
        for j in range(chunk_size):
            for k in range(chunk_size):
                index = get_voxel(i, j, k).index

                # Process Z+ face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, 0, 0, 1, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_y
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 0, 1, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 0, 1, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, 0, 0, 1, 0, 0, 1, length_a, length_b)

                # Process Z- face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, 0, 0, -1, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_y
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 0, -1, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 0, -1, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, 0, 0, -1, 0, 0, -1, length_a, length_b)

                # Process X+ face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, 1, 0, 0, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 1, 0, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += 1
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 1, 0, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, 1, 0, 0, 1, 0, 0, length_a, length_b)

                # Process X- face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, -1, 0, 0, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, -1, 0, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += 1
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, -1, 0, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, -1, 0, 0, -1, 0, 0, length_a, length_b)

                # Process Y+ face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, 0, 1, 0, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 1, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += 1
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, 1, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, 0, 1, 0, 0, 1, 0, length_a, length_b)

                # Process Y- face
                visit_ptr = i * stride_z + j * stride_y + k
                if visit_array[visit_ptr] != comparison and is_visible(i, j, k, 0, -1, 0, index):
                    visit_array[visit_ptr] = comparison
                    length_a = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += stride_z
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, -1, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_a += 1
                        else: break
                    length_b = 1
                    ptr = visit_ptr
                    for _ in range(chunk_size - 1):
                        ptr += 1
                        if ptr >= num_voxels: break
                        if get_voxel(*idx_from_ptr(ptr, chunk_size)).index == index and is_visible(i, j, k, 0, -1, 0, index) and visit_array[ptr] != comparison:
                            visit_array[ptr] = comparison
                            length_b += 1
                        else: break
                    generate_quad(i, j, k, 0, -1, 0, 0, -1, 0, length_a, length_b)
    return mesh_data

def idx_from_ptr(ptr, chunk_size):
    k = ptr % chunk_size
    j = (ptr // chunk_size) % chunk_size
    i = ptr // (chunk_size * chunk_size)
    return i, j, k
```

**Parameters:**
- `Constants.ChunkSize`: Dimension of the cubic chunk [S1, unofficial].
- `m.ShouldMeshBetweenChunks`: Boolean flag for boundary rendering [S1, unofficial].

**Edge Cases:**
- **Unallocated Neighbor Chunks:** If a neighbor chunk is not allocated, the face is rendered, assuming the neighbor is empty (index 0) [S1, unofficial].
- **Precision:** Integer arithmetic is used for indices and lengths, avoiding floating-point errors [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of voxels in the chunk, as each voxel is visited once and face combination is linear [S1, unofficial].
- **Memory Complexity:** O(N) for the voxel data and visit array, plus O(M) for the mesh output, where M is the number of visible faces [S1, unofficial].
- **Performance:** Reduces vertex count by combining coplanar faces, leading to fewer draw calls and better performance for large, uniform regions [S1, unofficial].
- **Strengths:** Efficient for voxel-based scenes, reduces overdraw, simple implementation [S1, unofficial].
- **Limitations:** Only works with discrete voxel data, may produce blocky meshes compared to smooth surface extraction methods [S1, unofficial].

## Background
This method is derived from practical implementations in voxel-based games and simulations, such as those discussed in the vercidium-patreon/meshing repository [S1, unofficial]. It is part of a family of chunk-based voxel meshing techniques that prioritize performance and simplicity over geometric smoothness [S1, unofficial].

## Sources
[S1] vercidium-patreon/meshing, https://github.com/vercidium-patreon/meshing, fetched 2026-10-26 (unofficial)
