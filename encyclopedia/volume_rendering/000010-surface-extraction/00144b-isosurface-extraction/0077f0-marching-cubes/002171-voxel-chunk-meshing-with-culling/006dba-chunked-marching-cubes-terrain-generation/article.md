# Chunked Marching Cubes Terrain Generation

Also called: Destructible infinite marching cubes terrain, Eldemarkki Marching Cubes Terrain, Infinite Marching Cubes, Marching Job

## Overview
A chunked implementation of the Marching Cubes algorithm designed for real-time, infinite, and destructible voxel terrain generation [S1, unofficial]. It processes voxels in parallel chunks to enable dynamic terrain modification, though infinite world streaming currently suffers from job synchronization lag when reusing pooled chunks [S1, unofficial]. It differs from standard Marching Cubes by dividing the volume into independent, reusable chunks and leveraging a job-based parallel execution model to handle density generation and mesh extraction concurrently [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D density field (noise map) stored as a 1D array of floats. The field dimensions are $(size+1)^3$ for a chunk of grid dimension $size$ [S1, unofficial].
*   **Output:** A `Mesh` object containing vertices and triangle indices, plus a baked collider [S1, unofficial].

**Data Structures:**
1.  **Density Map (`noiseMap`):** A `NativeArray<float>` of size $(size+1)^3$ [S1, unofficial]. Indexed linearly as:
    $$ \text{densityIndex} = x \cdot (size+1)^2 + y \cdot (size+1) + z $$
    where $(x,y,z)$ are local voxel coordinates within the chunk [S1, unofficial].
2.  **MarchingJob Struct:** Contains `densities` (read-only `NativeArray<float>`), `isolevel` (read-only `float`), `chunkSize` (read-only `int`), `counter` (write-only `Counter`), `vertices` (write-only `NativeArray<Vector3>`), and `triangles` (write-only `NativeArray<int>`) [S1, unofficial].
3.  **Counter:** A custom thread-safe structure using `Interlocked.Increment` to safely track the global vertex index across parallel jobs [S1, unofficial].
4.  **Lookup Tables:** Uses standard `edgeTable`, `triangleTable`, `EdgeIndexTable`, and `CubeCorners` arrays for case resolution and vertex interpolation [G].

**Algorithm Steps:**

1.  **Initialize Chunk:**
    *   Allocate `buffer` (vertices), `indexes` (triangles), and `noiseMap` (densities) [S1, unofficial].
    *   Allocate `Counter` with `Allocator.Persistent` [S1, unofficial].
    *   Create `Mesh` and `MeshFilter`. Set `SubMeshDescriptor` topology to `MeshTopology.Triangles` [S1, unofficial].

2.  **Generate Density Field (NoiseJob):**
    *   Schedule a job to populate `noiseMap` with parameters: amplitude, frequency, octaves, offset, seed, surface level [S1, unofficial].
    *   Work size: $(size+1)^3$. Chunk size: 64 [S1, unofficial].

3.  **Execute Marching Cubes (MarchingJob):**
    *   Schedule `MarchingJob` dependent on the completion of the NoiseJob [S1, unofficial].
    *   Work size: $size^3$. Chunk size: 32 [S1, unofficial].
    *   For each voxel index in the job:
        1.  **Calculate Local Position:**
            $$ \text{localPos} = (\text{index} / (size \cdot size), \ (\text{index} / size) \% size, \ \text{index} \% size) $$
        2.  **Get Corner Densities:**
            For each of the 8 corners $i \in [0,7]$:
            $$ \text{voxelCorner} = \text{localPos} + \text{CubeCorners}[i] $$
            $$ \text{densities}[i] = \text{noiseMap}[\text{voxelCorner}.x \cdot (size+1)^2 + \text{voxelCorner}.y \cdot (size+1) + \text{voxelCorner}.z] $$
        3.  **Calculate Case Index:**
            $$ \text{cubeIndex} = 0 $$
            For $i$ from 0 to 7:
            If $\text{densities}[i] < \text{isolevel}$:
            $$ \text{cubeIndex} \ |= \ (1 \ll i) $$
            If $\text{cubeIndex} == 0$ or $\text{cubeIndex} == 255$, return (no intersection) [S1, unofficial].
        4.  **Generate Vertex List:**
            Initialize `vertexList` array of size 12 [S1, unofficial].
            For each edge $e$ from 0 to 11:
            If $(\text{edgeTable}[\text{cubeIndex}] \ \& \ (1 \ll e)) \neq 0$:
                Get edge endpoints $c_1, c_2$ from `EdgeIndexTable` [S1, unofficial].
                Get densities $d_1, d_2$ and positions $p_1, p_2$.
                Interpolate vertex:
                $$ v = p_1 + \frac{\text{isolevel} - d_1}{d_2 - d_1} (p_2 - p_1) $$
                $$ \text{vertexList}[e] = v $$
        5.  **Extract Triangles:**
            Get triangle table row for `cubeIndex`.
            Iterate through triplets $(a, b, c)$ until terminator `-1` [S1, unofficial].
            For each triangle:
                Get atomic vertex index: $v_{idx} = \text{counter.Increment()}$ [S1, unofficial].
                Set $\text{vertices}[v_{idx} + 0] = \text{vertexList}[a]$ [S1, unofficial].
                Set $\text{vertices}[v_{idx} + 1] = \text{vertexList}[b]$ [S1, unofficial].
                Set $\text{vertices}[v_{idx} + 2] = \text{vertexList}[c]$ [S1, unofficial].
                Set $\text{triangles}[v_{idx} + 0] = v_{idx}$ [S1, unofficial].
                Set $\text{triangles}[v_{idx} + 1] = v_{idx} + 1$ [S1, unofficial].
                Set $\text{triangles}[v_{idx} + 2] = v_{idx} + 2$ [S1, unofficial].

4.  **Apply Mesh Data:**
    *   On job completion, calculate `vertexCount = counter.Count * 3` [S1, unofficial].
    *   Set mesh bounds to size $\times$ size $\times$ size centered at $(size/2, size/2, size/2)$ [S1, unofficial].
    *   Call `SetVertexBufferParams` and `SetVertexBufferData` with `MeshUpdateFlags.DontValidateIndices` [S1, unofficial].
    *   Call `SetIndexBufferParams` and `SetIndexBufferData` [S1, unofficial].
    *   Call `SetSubMesh` [S1, unofficial].
    *   Call `RecalculateNormals()` [S1, unofficial].

5.  **Bake Collider:**
    *   Schedule `ChunkColliderBakeJob` on a separate thread [S1, unofficial].
    *   When complete, apply via `MeshCollider.sharedMesh = myMesh` [S1, unofficial].

6.  **Neighbor Fixing (Edge Case):**
    *   If modifying density at a chunk boundary, check neighbors in $-x, -y, -z$ directions [S1, unofficial].
    *   If a neighbor chunk is not visible/processed, its border densities may remain inconsistent, causing visual artifacts. The implementation sets border densities to $1.0$ to fix seams, though it currently returns early if the neighbor chunk is not in the active chunk list [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_job_execute(densities, isolevel, chunk_size, counter, vertices, triangles, 
                         edge_table, triangle_table, edge_index_table, cube_corners):
    S = chunk_size
    for index in range(S * S * S):
        x = index // (S * S)
        y = (index // S) % S
        z = index % S
        local_pos = (x, y, z)

        # Get 8 corner densities
        dens = [0.0] * 8
        for i in range(8):
            cx = x + cube_corners[i][0]
            cy = y + cube_corners[i][1]
            cz = z + cube_corners[i][2]
            density_idx = cx * (S + 1) * (S + 1) + cy * (S + 1) + cz
            dens[i] = densities[density_idx]

        # Calculate cube index
        cube_index = 0
        for i in range(8):
            if dens[i] < isolevel:
                cube_index |= (1 << i)
        if cube_index == 0 or cube_index == 255:
            continue

        # Generate vertex list
        edge_mask = edge_table[cube_index]
        vertex_list = [None] * 12
        for e in range(12):
            if (edge_mask >> e) & 1:
                c1_idx = edge_index_table[2 * e]
                c2_idx = edge_index_table[2 * e + 1]
                p1 = (local_pos[0] + cube_corners[c1_idx][0], local_pos[1] + cube_corners[c1_idx][1], local_pos[2] + cube_corners[c1_idx][2])
                p2 = (local_pos[0] + cube_corners[c2_idx][0], local_pos[1] + cube_corners[c2_idx][1], local_pos[2] + cube_corners[c2_idx][2])
                d1 = dens[c1_idx]
                d2 = dens[c2_idx]
                t = (isolevel - d1) / (d2 - d1)
                vertex_list[e] = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]), p1[2] + t * (p2[2] - p1[2]))

        # Extract triangles
        row = 15 * cube_index
        tri_idx = counter.increment()
        for k in range(0, 15, 3):
            v0 = triangle_table[row + k]
            v1 = triangle_table[row + k + 1]
            v2 = triangle_table[row + k + 2]
            if v0 == -1:
                break
            vertices[tri_idx + 0] = vertex_list[v0]
            vertices[tri_idx + 1] = vertex_list[v1]
            vertices[tri_idx + 2] = vertex_list[v2]
            triangles[tri_idx + 0] = tri_idx + 0
            triangles[tri_idx + 1] = tri_idx + 1
            triangles[tri_idx + 2] = tri_idx + 2

class Counter:
    def __init__(self):
        self._val = 0
    def increment(self):
        self._val += 1
        return self._val - 1
```

**Parameters:**
*   `isolevel`: Fixed at 0.0. Densities $< 0$ are solid, $> 0$ are air [S1, unofficial].
*   `size`: Chunk grid dimension in voxels. Buffers allocated as $(size^3) \times 3 \times 5$ for triangles/vertices [S1, unofficial].
*   `deformRadius`: Radius for terrain modification [S1, unofficial].
*   `newDensityValue`: 1.0 for cutting, -1.0 for filling [S1, unofficial].

**Pitfalls:**
*   **Neighbor Inconsistency:** If a chunk is not visible, neighboring chunk borders do not get fixed, leaving weird strips [S1, unofficial].
*   **Pooled Chunk Lag:** Pooled chunks must wait for all jobs to complete before reuse, causing significant lag at render distances above 500 [S1, unofficial].
*   **Build Crashes:** Builds may randomly crash, though the editor runs without issues [S1, unofficial].

## Subtopics

### Ball-shaped Terrain Deformation
Modifies the density field of affected chunks to create spherical cutouts or fills, triggering a mesh regeneration [S1, unofficial]. It uses a raycast from the camera to determine the hit point, calculates the affected chunk coordinates, and iterates over a 3D grid of chunks centered on the hit point. For each chunk, it schedules a `ChunkExplodeJob` to modify the `noiseMap` within the deformation radius, followed by a dependent `MarchingJob` to regenerate the mesh [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Terrain destruction is very fast due to separate-thread collider baking [S1, unofficial]. Infinite terrain generation is slower than desired due to pooled chunk job waiting [S1, unofficial].
*   **Scaling:** Render distance above 500 causes significant lag due to full GameObject overhead and job synchronization [S1, unofficial].
*   **Strengths:** Real-time destruction, infinite terrain, parallel execution [S1, unofficial].
*   **Limitations:** High draw calls for full GameObjects, potential for visual artifacts at chunk boundaries if neighbors are not updated, build instability [S1, unofficial].

## Background
This method is an implementation of destructible infinite marching cubes terrain made in Unity 2019.3.14f1 [S1, unofficial]. The code is partially derived from Eldemarkki's Marching-Cubes-Terrain repository [S1, unofficial]. It is used for custom infinite terrain projects with real-time modification capabilities [S1, unofficial].

## Sources
[S1] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
