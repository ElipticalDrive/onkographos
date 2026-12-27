# Chunk-based Terrain Mesh Generation


## Overview
Chunk-based Terrain Mesh Generation constructs a 3D terrain mesh from a procedural noise function by dividing the visible world into fixed-size spatial units called chunks, calculating the mesh for each chunk independently, and assembling them for real-time rendering [S1, unofficial]. It solves the problem of efficiently generating and managing large-scale procedural terrain by localizing computation to the camera's vicinity, allowing for random access to terrain data without pre-generating the entire world [S1, unofficial]. What sets it apart from direct shader sampling is the pre-calculation of height data on the CPU, which frees GPU resources for other tasks, whereas shader-based methods keep data on the GPU but consume shader cycles [S1, unofficial].

## How it works
**Inputs:**
- A procedural noise function $N(x, z)$ returning a height value for any 2D coordinate [S1, unofficial].
- A chunk size parameter $N$, representing the number of vertices per dimension in the inner grid [S1, unofficial].
- A global scaling constant $S$ to adjust the final height range [S1, unofficial].
- The camera's position and view frustum to determine visible chunks [G].

**Outputs:**
- A collection of terrain meshes, one per visible chunk, ready for rendering [S1, unofficial].
- Each mesh consists of vertex positions and vertex normals [S1, unofficial].

**Data Structures:**
- **Chunk Grid:** A mapping from integer chunk coordinates $(cx, cz)$ to chunk data structures [G].
- **Height Array:** For each chunk, a 2D array of floats of size $(N+2) \times (N+2)$ [S1, unofficial]. The extra dimension accounts for a 1-vertex border used for normal calculation [S1, unofficial].
- **Mesh Data:** Arrays for vertices (position, normal) and indices (triangles) [G].

**Steps:**
1. **Determine Visible Chunks:** Calculate which chunks intersect the camera's view frustum or are within a specified render distance. Divide the visible area into a grid of $N \times N$ chunks [S1, unofficial].
2. **Allocate Height Array:** For each visible chunk, allocate a 2D array `heights` of size $(N+2) \times (N+2)$ [S1, unofficial].
3. **Sample Noise Function:** Iterate over all coordinates $(i, j)$ in the $(N+2) \times (N+2)$ array. Convert local chunk coordinates to world coordinates and sample the noise function:
   $$ h_{i,j} = N(x_{world}, z_{world}) $$
   where $x_{world}$ and $z_{world}$ are the world-space coordinates corresponding to the grid point [S1, unofficial].
4. **Calculate Normals:** Use the border values (indices $0$ and $N+1$ in both dimensions) and the inner values to calculate partial terrain mesh normals [S1, unofficial]. For an inner vertex $(i, j)$ where $1 \le i, j \le N$, the normal is derived from the height values of adjacent points, including the border points [S1, unofficial]. The border values are strictly required for this calculation to ensure smooth transitions at chunk edges [S1, unofficial].
5. **Calculate Vertex Positions:** Generate the actual vertex positions for the mesh using only the inner values of the height array (indices $1$ to $N$) [S1, unofficial]. The border values are discarded for vertex position generation but were essential for normal calculation [S1, unofficial].
6. **Scale Heights:** Multiply the calculated height values by the global constant $S$ to scale the terrain height range:
   $$ h_{final} = h_{calculated} \times S $$
   Height values calculated earlier are in the range determined by the number of layers and redistribution function used [S1, unofficial].
7. **Dispose Unused Chunks:** Remove chunks that are no longer visible or within the render distance to free memory [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_terrain_mesh(chunk_size: int, noise_func, global_scale: float, spacing: float):
    """
    Generates terrain meshes for visible chunks.
    
    Args:
        chunk_size (int): N, the number of vertices per dimension in the inner grid.
        noise_func (callable): A function N(x, z) returning height.
        global_scale (float): S, the scaling constant for final heights.
        spacing (float): World distance between adjacent grid points.
        
    Returns:
        list[dict]: A list of generated mesh dictionaries with 'vertices', 'normals', 'indices'.
    """
    meshes = []
    # Determine visible chunks intersecting the camera's view frustum or within render distance [G]
    visible_chunks = [] # Populated by frustum culling logic [G]
    
    for cx, cz in visible_chunks:
        # Step 2: Allocate height array of size (N+2) x (N+2)
        height_map = [[0.0] * (chunk_size + 2) for _ in range(chunk_size + 2)]
        
        # Step 3: Sample noise function for all points
        for i in range(chunk_size + 2):
            for j in range(chunk_size + 2):
                world_x = (cx * chunk_size + i) * spacing
                world_z = (cz * chunk_size + j) * spacing
                height_map[i][j] = noise_func(world_x, world_z)
        
        # Step 4 & 5: Calculate vertices and normals
        vertices = []
        normals = []
        
        # Inner grid is from index 1 to chunk_size (inclusive)
        for i in range(1, chunk_size + 1):
            for j in range(1, chunk_size + 1):
                # Calculate vertex position
                h = height_map[i][j] * global_scale
                pos = ((cx * chunk_size + i) * spacing, h, (cz * chunk_size + j) * spacing)
                vertices.append(pos)
                
                # Calculate normal using adjacent points (including border)
                h_left = height_map[i-1][j] * global_scale
                h_right = height_map[i+1][j] * global_scale
                h_down = height_map[i][j-1] * global_scale
                h_up = height_map[i][j+1] * global_scale
                
                # Approximate normal using finite differences
                dx_vec = (spacing, h_right - h_left, 0.0)
                dz_vec = (0.0, h_up - h_down, spacing)
                
                # Cross product dz x dx
                nx = dz_vec[1]*dx_vec[2] - dz_vec[2]*dx_vec[1]
                ny = dz_vec[2]*dx_vec[0] - dz_vec[0]*dx_vec[2]
                nz = dz_vec[0]*dx_vec[1] - dz_vec[1]*dx_vec[0]
                length = (nx**2 + ny**2 + nz**2)**0.5
                normal = (nx/length, ny/length, nz/length)
                normals.append(normal)
        
        # Generate indices for a grid of triangles matching N x N vertices
        indices = []
        for i in range(chunk_size - 1):
            for j in range(chunk_size - 1):
                idx = i * chunk_size + j
                indices.extend([idx, idx + 1, idx + chunk_size,
                                idx + 1, idx + chunk_size + 1, idx + chunk_size])
                
        meshes.append({'vertices': vertices, 'normals': normals, 'indices': indices})
        
    return meshes
```

**Parameters:**
- $N$: Chunk size in vertices per dimension. Typical values depend on desired resolution and performance; the source does not specify a default [S1, unofficial].
- $S$: Global scaling constant. Range determined by the noise function's layers and redistribution function [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Border Omission:** Omitting the 1-vertex border in the height array causes artifacts at chunk edges because normals cannot be calculated correctly using adjacent points [S1, unofficial].
- **Precision:** Height values are in the range determined by the noise function's layers and redistribution function before scaling [S1, unofficial].

## Subtopics

### [Terrain Chunk Update](21228-terrain-chunk-update.md)
Updates a terrain grid when the camera moves by shifting existing vertex data and regenerating only the newly exposed rows/columns. It differs from full regeneration by reusing valid vertex data, reducing computational cost for small camera displacements [G].

### [Terraced Cliff Generation](22722-terraced-cliff-generation.md)
Constructs a 3D terrain mesh and corresponding physics colliders for linear "runs" (segments between two start and end points) by creating stepped strata that rise outward from the map center. It differs from general procedural terrain by generating geometry specifically for boundary edges using a fixed number of terraces and coarse voxel discretization, backed by merged fixed cuboid colliders for efficient physics simulation.

### Terrain Preview Generator
A debug/preview tool that generates a small, isolated terrain chunk grid to visualize noise parameters without affecting the main world manager [S2, unofficial]. It clears existing chunks, iterates through a grid defined by `testSize` (default 1, range 1-20), creates GameObjects for each chunk, and initializes them with noise data using a `chunkOffset` to shift the pattern [S2, unofficial].

### Shader-based Terrain
Terrain created entirely in the shader pipeline, running in the fragment/pixel shader. Detail can be virtually unlimited with almost zero memory impact [S3, unofficial]. It suffers from almost no control over the shape and problems when the camera intersects the original rendering surface [S3, unofficial]. It is useful in space games where players don't interact with the surface of a planet [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Calculating the height map on the CPU frees GPU resources for other tasks, making it suitable for applications where the GPU is busy with other rendering tasks [S1, unofficial]. Direct shader sampling consumes shader cycles but avoids CPU-GPU data transfer [S1, unofficial].
- **Strengths:** Efficient real-time rendering, random access to terrain data, seamless geometry between chunks [S1, unofficial].
- **Limitations:** Requires careful handling of chunk boundaries to avoid artifacts [S1, unofficial]. Not suitable for terrains with overhangs or holes, as it is heightmap-based [S3, unofficial].
- **When to Use:** When you need scalable, high-precision terrain meshes for games that don't require overhangs or dynamic terrain modification [S3, unofficial].
- **When Not to Use:** When the terrain requires overhangs, holes, or complex 3D structures that cannot be represented by a single height value per x,z coordinate [S3, unofficial].

## Background
The method was described in a thesis on terrain synthesis using noise, which presented a prototype for assessing preliminary results of procedural terrain design [S1, unofficial]. The approach leverages the random access feature of noise functions to calculate terrain in chunks, a common technique in real-time rendering to manage large worlds [S1, unofficial]. The trade-off between CPU and GPU calculation was discussed in the context of resource management [S1, unofficial].

## Sources
[S1] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
[S2] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S3] Heightmap, Voxel, Polygon (geometry) terrains, https://gamedev.stackexchange.com/questions/15573/heightmap-voxel-polygon-geometry-terrains, fetched 2026-10-26 (unofficial)
