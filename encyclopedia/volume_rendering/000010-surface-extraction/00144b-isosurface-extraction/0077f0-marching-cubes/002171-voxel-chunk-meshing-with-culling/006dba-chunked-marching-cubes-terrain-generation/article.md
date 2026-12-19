# Chunked Marching Cubes Terrain Generation

Also called: Destructible infinite marching cubes terrain, Eldemarkki Marching Cubes Terrain, Infinite Marching Cubes, Marching Job

## Overview
Chunked Marching Cubes Terrain Generation is a parallel, chunk-based Marching Cubes algorithm designed for infinite, destructible voxel terrain generation [S1, unofficial]. It processes volumetric density data into triangle meshes using Unity's Job System and Burst Compiler to enable real-time modification and destruction [S1, unofficial]. Unlike standard static Marching Cubes, it divides the terrain into independent chunks, allowing for dynamic updates and infinite world generation by regenerating only affected chunks [S1, unofficial]. It differs from [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md) by using a continuous density field and isosurface extraction rather than discrete face culling, and from [GPU Marching Cubes (Face-based)](3674-gpu-marching-cubes-face-based.md) by relying on CPU-side parallel jobs for mesh generation [S1, unofficial].

## How it works
The method operates on a 3D voxel grid of dimensions $size \times size \times size$ [S1, unofficial]. It assumes a continuous volumetric density field where values below a threshold represent solid terrain and values above represent air [S1, unofficial]. The core mechanism involves iterating through every voxel $(x, y, z)$ in the chunk in parallel, sampling the density at the voxel's 8 corners, and extracting the isosurface via linear interpolation [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `densities`: A 1D `NativeArray<float>` of size $(size + 1)^3$ representing the voxel density field. The density at grid coordinate $(x, y, z)$ is stored at index $x \cdot (size + 1)^2 + y \cdot (size + 1) + z$ [S1, unofficial].
    *   `isolevel`: A float threshold where a surface is created. Densities below this are inside (solid), above are outside (air). Typically fixed at $0.0$ [S1, unofficial].
    *   `chunkSize`: The integer dimension of the chunk in voxels (e.g., 16 or 32) [S1, unofficial].
*   **Outputs**:
    *   `vertices`: A `NativeArray<Vector3>` storing the generated triangle vertices.
    *   `triangles`: A `NativeArray<int>` storing the vertex indices for each triangle.
    *   `counter`: A thread-safe atomic counter tracking the number of vertices generated to manage parallel writes [S1, unofficial].

### Data Structures
The implementation uses specific structures to manage parallel execution and mesh data:

1.  **`MarchingJob` Struct**:
    *   `densities`: `NativeArray<float>` (read-only).
    *   `isolevel`: `float` (read-only).
    *   `chunkSize`: `int` (read-only).
    *   `counter`: `Counter` (write-only, atomic).
    *   `vertices`: `NativeArray<Vector3>` (write-only).
    *   `triangles`: `NativeArray<int>` (write-only).

2.  **`Counter` Struct**:
    *   `_counter`: A pointer to an integer allocated via `UnsafeUtility.Malloc`.
    *   `Count`: Property to read/write the value.
    *   `Increment()`: Atomically increments the counter and returns the previous value using `Interlocked.Increment` [S1, unofficial].

3.  **`ChunkData` Struct**:
    *   `buffer`: `NativeArray<Vector3>` for vertex data.
    *   `indexes`: `NativeArray<int>` for triangle indices.
    *   `noiseMap`: `NativeArray<float>` for density data.
    *   `pos`: `float3` world position of the chunk.
    *   `myHandle`: `JobHandle` for the marching cubes job.
    *   `isBeingProcessed`: `bool` flag.
    *   `colliderHandle`: `JobHandle` for collider baking.
    *   `meshBaking`: `bool` flag.
    *   `myMesh`: `Mesh` object.
    *   `filter`: `MeshFilter` component.
    *   `_counter`: `Counter` instance.
    *   `size`: `int` chunk dimension.
    *   `desc`: `SubMeshDescriptor`.
    *   `isNewChunk`: `bool`.
    *   `needsUpdate`: `bool`.
    *   `newExplosionSpot`: `int3` for deformation origin.
    *   `explosionRange`: `float`.
    *   `explosionValue`: `float` [S1, unofficial].

### Algorithm Steps
The core logic is executed in parallel jobs. The following pseudocode represents the `MarchingJob` logic executed per voxel. Standard Marching Cubes lookup tables (`EDGE_TABLE`, `TRIANGLE_TABLE`, `EDGE_INDEX_TABLE`) are assumed to be defined as constants.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard Marching Cubes lookup tables (12-bit edge mask, 16-entry triangle list per cube index, 24-entry edge corner map)
# EDGE_TABLE[cubeIndex] -> 12-bit mask
# TRIANGLE_TABLE[cubeIndex * 16 + t] -> vertex index (0-11) or -1 to terminate
# EDGE_INDEX_TABLE[2*i] and [2*i+1] -> start and end corner indices for edge i

def MarchingJob(densities, isolevel, chunkSize, counter, vertices, triangles):
    # Iterate over each voxel in the chunk grid (0 to chunkSize^3 - 1)
    for index in range(chunkSize * chunkSize * chunkSize):
        # Calculate local voxel position (x, y, z) from linear index
        x = index // (chunkSize * chunkSize)
        y = (index // chunkSize) % chunkSize
        z = index % chunkSize
        localPos = (x, y, z)
        
        # Sample densities for the 8 corners of the voxel
        cubeIndex = 0
        cornerPositions = [None] * 8
        cornerDensities = [None] * 8
        
        for i in range(8):
            # Standard Marching Cubes corner offsets: (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)
            cornerOffset = ((i & 1), (i & 2) >> 1, (i & 4) >> 2)
            voxelCorner = (localPos[0] + cornerOffset[0], localPos[1] + cornerOffset[1], localPos[2] + cornerOffset[2])
            
            # Density grid is (chunkSize + 1)^3, stored in 1D array
            densityIndex = voxelCorner[0] * (chunkSize + 1) * (chunkSize + 1) + \
                           voxelCorner[1] * (chunkSize + 1) + \
                           voxelCorner[2]
            density = densities[densityIndex]
            
            cornerPositions[i] = voxelCorner
            cornerDensities[i] = density
            
            if density < isolevel:
                cubeIndex |= (1 << i)
                
        if cubeIndex == 0 or cubeIndex == 255:
            continue
            
        # Interpolate vertices on the 12 intersected edges
        edgeMask = EDGE_TABLE[cubeIndex]
        vertexList = [None] * 12
        for i in range(12):
            if (edgeMask >> i) & 1:
                edgeStart = EDGE_INDEX_TABLE[2 * i]
                edgeEnd = EDGE_INDEX_TABLE[2 * i + 1]
                p1 = cornerPositions[edgeStart]
                p2 = cornerPositions[edgeEnd]
                v1 = cornerDensities[edgeStart]
                v2 = cornerDensities[edgeEnd]
                vertexList[i] = VertexInterpolate(p1, p2, v1, v2, isolevel)
                
        # Generate triangles using the standard triangle table
        # The source implementation uses a specific flat table layout: rowIndex = 15 * cubeIndex
        rowIndex = 15 * cubeIndex
        t = 0
        while True:
            v0 = TRIANGLE_TABLE[rowIndex + t]
            v1 = TRIANGLE_TABLE[rowIndex + t + 1]
            v2 = TRIANGLE_TABLE[rowIndex + t + 2]
            
            if v0 == -1:
                break
                
            # Get interpolated vertex positions
            pos0 = vertexList[v0]
            pos1 = vertexList[v1]
            pos2 = vertexList[v2]
            
            # Write to output buffers using atomic counter
            baseIdx = counter.Increment() * 3
            vertices[baseIdx] = pos0
            vertices[baseIdx + 1] = pos1
            vertices[baseIdx + 2] = pos2
            triangles[baseIdx] = baseIdx
            triangles[baseIdx + 1] = baseIdx + 1
            triangles[baseIdx + 2] = baseIdx + 2
            
            t += 3

def VertexInterpolate(p1, p2, v1, v2, isolevel):
    if v2 == v1:
        return p1
    t = (isolevel - v1) / (v2 - v1)
    return (p1[0] + t * (p2[0] - p1[0]),
            p1[1] + t * (p2[1] - p1[1]),
            p1[2] + t * (p2[2] - p1[2]))
```

### Parameters
*   `isolevel`: The density level where a surface is created. Fixed at $0.0$ in the reference implementation [S1, unofficial].
*   `chunkSize`: The width, height, and depth of the chunk in Unity units (and voxels) [S1, unofficial].
*   `size`: Chunk grid dimension in voxels. Buffer and index arrays are allocated with size $(size \cdot size \cdot size) \cdot 3 \cdot 5$. Noise map is $(size + 1)^3$ [S1, unofficial].
*   `deformRadius`: Radius in world units for terrain modification operations [S1, unofficial].
*   `newDensityValue`: Density modification amount. $1.0$ for cutting terrain, $-1.0$ for filling terrain [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Fixing**: When modifying terrain density at a specific point, if the chunk is not visible, neighboring chunk borders do not get fixed, leaving weird strips. The code currently returns early if the chunk is not in `currentChunks` [S1, unofficial].
*   **Pooled Chunks**: Pooled chunks must wait for all jobs to complete before reuse, causing significant lag at render distances above 500 [S1, unofficial].
*   **Build Crashes**: Builds may randomly crash, though the editor runs without issues [S1, unofficial].
*   **Precision**: The vertex interpolation formula assumes linear density variation. Degenerate cases where $v2 = v1$ must be handled to avoid division by zero [S1, unofficial].

## Subtopics

### [Chunked Marching Cubes with Block-Based Vertex Sharing](23914-chunked-marching-cubes-with-block-based-vertex-sharing.md)
This method generates triangle meshes from voxel data by dividing the terrain into $16 \times 16 \times 16$ blocks and applying a modified Marching Cubes algorithm with strict vertex sharing rules to guarantee mesh continuity across block boundaries. It differs from standard Marching Cubes by enforcing a specific cell traversal order and restricting new vertex creation to the "maximal corner" and "maximal edges" of each cell, allowing vertices to be reused from previously visited cells. This approach enables efficient spatial culling and dynamic terrain modification by treating each block as an independently renderable geometry node.

### Ball-shaped Terrain Deformation
This variant modifies the density field of affected chunks to create spherical cutouts or fills, triggering a mesh regeneration [S1, unofficial]. It works by raycasting from the camera to get a hit point, calculating the affected chunk coordinates, and iterating over a 3D grid of chunks centered on the hit point. For each chunk, it sets deformation parameters and flags the chunk for update, which schedules a density modification job to alter the noise map within a spherical radius, followed by the `MarchingJob` to regenerate the mesh [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: The algorithm is $O(N)$ with respect to the number of voxels in the chunk, as each voxel is processed in parallel. The density generation is also $O(N)$ [S1, unofficial].
*   **Memory Complexity**: Memory usage is proportional to the chunk size. The density map requires $(size + 1)^3$ floats. The vertex and index buffers are allocated with size $(size \cdot size \cdot size) \cdot 3 \cdot 5$ [S1, unofficial].
*   **Measured Performance**: The implementation uses Unity's Job System and Burst Compiler for parallel execution. Performance is limited by the number of chunks and the cost of job synchronization. Render distances above 500 cause significant lag due to pooled chunks waiting for jobs [S1, unofficial].
*   **Strengths**: Real-time destruction and modification. Infinite terrain generation. Parallel processing.
*   **Limitations**: High draw calls if using full GameObjects for chunks. Lag at large render distances due to job synchronization. Potential for random crashes in builds.
*   **When to use**: Dynamic, destructible terrain where real-time modification is required [S1, unofficial].
*   **When not to use**: Static terrain where simpler meshing techniques suffice. Scenarios requiring extremely large render distances without optimization (e.g., indirect rendering) [S1, unofficial].

## Background
The code is partially derived from Eldemarkki's Marching-Cubes-Terrain repository [S1, unofficial]. It was implemented in Unity 2019.3.14f1 for a custom infinite terrain project [S1, unofficial]. The author notes that the implementation utilizes Unity's latest features, such as collider baking on separate threads and setting raw mesh buffers [S1, unofficial].

## Sources
[S1] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
