# GPU Marching Cubes with Lookup Tables

Also called: Compute Shader Marching Cubes, GPU Marching Cubes with Fixed-Size Buffer, MC GPU, Marching Cubes GPU Implementation, Marching Cubes GPU Mesh Reconstruction

## Overview
A GPU-based implementation of the Marching Cubes algorithm that uses pre-computed lookup tables stored in 2D textures or structured buffers to determine edge intersections and triangle configurations for a voxel grid [S1, unofficial][S2, unofficial]. It generates a triangle mesh from a 3D scalar field (voxels) using compute shaders, processing each voxel independently to determine surface intersections and outputting vertex data (position and normal) into a structured buffer [S2, unofficial][S3, unofficial]. Unlike CPU-based implementations, this method leverages massive parallelism to process voxels simultaneously, often outputting geometry directly to structured buffers or append buffers for subsequent rendering [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D scalar field (voxel grid) of dimensions $N_x \times N_y \times N_z$, typically generated via procedural noise or loaded from a texture [S2, unofficial]. A target isovalue $\tau$ (default 0.0) [S2, unofficial].
- **Output:** A structured buffer containing vertex data (position and normal) for the extracted mesh. The buffer size is fixed to the maximum possible vertex count: $N_x N_y N_z \times 15$ vertices (5 triangles per voxel $\times$ 3 vertices per triangle) [S2, unofficial].

**Data Structures:**
1.  **Voxel Grid (`_Voxels`):** A 1D structured buffer or 3D texture storing scalar values. Accessed via linear index $idx = x + y \cdot N_x + z \cdot N_x \cdot N_y$ [S2, unofficial].
2.  **Normal Field (`_Normals`):** A 3D texture (e.g., `Tex3D<float3>`) storing pre-computed gradients/normals at voxel centers or vertices [S2, unofficial].
3.  **Edge Table (`_CubeEdgeFlags`):** A lookup table mapping the 8-bit vertex configuration index (0–255) to a 12-bit edge intersection mask. Each bit corresponds to one of the 12 edges of the cube [S2, unofficial]. Stored in a `ComputeBuffer<int>` of size 256 or a 2D texture `edge_table_tex` of size $256 \times 1$ with format `GL_R16I` [S1, unofficial][S2, unofficial].
4.  **Triangle Connection Table (`_TriangleConnectionTable`):** A lookup table defining the triangles for each of the 256 cube configurations. Each configuration stores 15 vertex indices (defining up to 5 triangles) followed by a terminator value (15 or -1) [S2, unofficial]. Stored in a `ComputeBuffer<int>` of size $256 \times 16$ or a 2D texture `tri_table_tex` of size $16 \times 256$ with format `GL_R16I` [S1, unofficial][S2, unofficial].
5.  **Output Buffer (`_Buffer`):** A `RWStructuredBuffer<Vert>` where `Vert` contains `float4 position` (w=1.0) and `float3 normal` [S2, unofficial]. Indexed by $idx \cdot 15 + (3 \cdot i + j)$, where $idx$ is the voxel linear index, and $3 \cdot i + j$ is the vertex index within the triangle list for that voxel [S2, unofficial].
6.  **Cube Geometry Constants:**
    -   `vertexOffset[8]`: Offsets of the 8 cube corners relative to the cube origin: `(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)` [S2, unofficial].
    -   `edgeDirection[12]`: Direction vectors for the 12 edges: `(1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,1), (0,0,1), (0,0,1)` [S2, unofficial].
    -   `edgeConnection[12]`: Pairs of vertex indices for each edge: `(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)` [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    -   Initialize the output `_Buffer` with a marker value (e.g., position.w = -1.0) to indicate unused vertices [S2, unofficial].
    -   Set up lookup tables (`_CubeEdgeFlags`, `_TriangleConnectionTable`) as 2D textures or buffers. Ensure texture filtering is `NEAREST` and wrapping is `CLAMP_TO_EDGE` to prevent interpolation artifacts in integer lookups [S1, unofficial].

2.  **Dispatch Compute Shader:**
    -   Dispatch a compute shader with thread groups of size $8 \times 8 \times 8$ (or $4 \times 4 \times 4$) [S2, unofficial][S3, unofficial].
    -   Each thread processes one voxel cube identified by `SV_DispatchThreadID` $(id_x, id_y, id_z)$ [S3, unofficial].
    -   The grid dimension $N$ must be divisible by the thread group size [S2, unofficial].

3.  **Boundary Check:**
    -   If $id.x \ge \text{Width} - 1 - \text{Border}$, $id.y \ge \text{Height} - 1 - \text{Border}$, or $id.z \ge \text{Depth} - 1 - \text{Border}$, return immediately to avoid out-of-bounds access [S2, unofficial].

4.  **Sample Voxel Data:**
    -   Sample the scalar values and gradients at the 8 vertices of the current cube [S3, unofficial].
    -   Retrieve scalar values from the `_Voxels` buffer using linear indexing, and gradients from the `_Normals` buffer [S2, unofficial][S3, unofficial].
    -   Clamp indices to $[1, N-1]$ if necessary to handle boundaries [S3, unofficial].

5.  **Compute Cube Configuration Selector:**
    -   Initialize an integer `selector` to 0 [S2, unofficial].
    -   For each vertex $k \in [0, 7]$, if the sampled scalar value is less than the isovalue, set the $k$-th bit: `selector |= (1 << k)` [S2, unofficial].

6.  **Handle Empty/Fully-Filled Cubes:**
    -   If `selector == 0` or `selector == 0xff` (255), return immediately as there is no intersection with the isosurface [S3, unofficial].

7.  **Compute Edge Intersections:**
    -   Retrieve the edge mask `edgeFlags` from `_CubeEdgeFlags[selector]` [S2, unofficial].
    -   For each edge index $i \in [0, 11]$:
        -   If the $i$-th bit is set in `edgeFlags` (`(edgeFlags & (1 << i)) != 0`):
            -   Get the two vertex indices $v_1, v_2$ from the static `edgeConnection` array [S2, unofficial].
            -   Retrieve the scalar values $val_1$ and $val_2$ from the `_Voxels` buffer at the corresponding vertex indices [S2, unofficial].
            -   Compute the interpolation parameter:
                $$
                \text{offset} = \begin{cases} 
                \frac{\tau - val_1}{val_2 - val_1} & \text{if } val_2 \neq val_1 \\
                0.5 & \text{otherwise}
                \end{cases}
                $$
                [S2, unofficial]
            -   Calculate the intersection position in local cube space:
                $$
                pos_{intersect} = pos_{v_1} + \text{offset} \cdot (pos_{v_2} - pos_{v_1})
                $$
                [S2, unofficial]
            -   Transform to world space and compute the normal by interpolating and normalizing the gradients [S3, unofficial].
            -   Store the result in `edgeVertex[i]` [S2, unofficial].

8.  **Emit Triangles:**
    -   Retrieve the triangle configuration data from `_TriangleConnectionTable[selector * 16 + 3 * i]` for $i = 0, \dots, 4$ [S2, unofficial].
    -   For each triangle $i$:
        -   If the first edge index is 15 (terminator), stop processing this cube [S3, unofficial].
        -   Extract the three vertex indices $idx_1, idx_2, idx_3$ from the table [S2, unofficial].
        -   For each vertex index, retrieve the corresponding `edgeVertex` position and normal [S2, unofficial].
        -   Create a `Vert` struct with the world-space position and normal [S2, unofficial].
        -   Write the vertex to `_Buffer[idx * 15 + (3 * i + j)]` where $j \in \{0, 1, 2\}$ [S2, unofficial].

9.  **Rendering:**
    -   Render the mesh using `Graphics.DrawProceduralNow` with `MeshTopology.Triangles` and the total buffer size [S2, unofficial].
    -   The vertex shader runs for each vertex in the buffer. Triangles with zero area (unused vertices) generate no fragments [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length == 0: return (0.0, 0.0, 0.0)
    return (v[0]/length, v[1]/length, v[2]/length)

def sample_voxel(x, y, z, Width, Height, Depth, Voxels):
    cx = clamp(x, 1, Width - 2)
    cy = clamp(y, 1, Height - 2)
    cz = clamp(z, 1, Depth - 2)
    idx = cx + cy * Width + cz * Width * Height
    return Voxels[idx]

def sample_normal(x, y, z, Width, Height, Depth, Normals):
    cx = clamp(x, 1, Width - 2)
    cy = clamp(y, 1, Height - 2)
    cz = clamp(z, 1, Depth - 2)
    idx = cx + cy * Width + cz * Width * Height
    return Normals[idx]

def CSMain(id_x, id_y, id_z, Width, Height, Depth, Border, Isovalue, 
           CubeEdgeFlags, TriangleConnectionTable, Voxels, Normals, Buffer, grid_size):
    # Boundary check
    if id_x >= Width - 1 - Border or id_y >= Height - 1 - Border or id_z >= Depth - 1 - Border:
        return

    # 1. Sample 8 vertices of the cube
    samples = [None] * 8
    for k in range(8):
        dx = k & 1
        dy = (k & 2) >> 1
        dz = (k & 4) >> 2
        v_pos = (id_x + dx, id_y + dy, id_z + dz)
        scalar = sample_voxel(v_pos[0], v_pos[1], v_pos[2], Width, Height, Depth, Voxels)
        grad = sample_normal(v_pos[0], v_pos[1], v_pos[2], Width, Height, Depth, Normals)
        samples[k] = (grad, scalar)

    # 2. Compute selector
    selector = 0
    for k in range(8):
        if samples[k][1] < Isovalue:
            selector |= (1 << k)

    # 3. Early exit for empty/full cubes
    if selector == 0 or selector == 255:
        return

    # 4. Get edge flags
    edgeFlags = CubeEdgeFlags[selector]

    # 5. Compute edge intersections
    edgeVertex = [None] * 12
    edgeNormal = [None] * 12

    edgeConnection = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    vertexOffset = [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)]

    base_pos = (id_x * grid_size, id_y * grid_size, id_z * grid_size)

    for i in range(12):
        if (edgeFlags & (1 << i)) != 0:
            v1_idx, v2_idx = edgeConnection[i]
            v1 = samples[v1_idx][1]
            v2 = samples[v2_idx][1]

            offset = 0.5
            delta = v2 - v1
            if delta != 0.0:
                offset = (Isovalue - v1) / delta

            # Linear interpolation of position
            p1 = (base_pos[0] + vertexOffset[v1_idx][0] * grid_size,
                  base_pos[1] + vertexOffset[v1_idx][1] * grid_size,
                  base_pos[2] + vertexOffset[v1_idx][2] * grid_size)
            p2 = (base_pos[0] + vertexOffset[v2_idx][0] * grid_size,
                  base_pos[1] + vertexOffset[v2_idx][1] * grid_size,
                  base_pos[2] + vertexOffset[v2_idx][2] * grid_size)
            edgeVertex[i] = (p1[0] + offset * (p2[0] - p1[0]),
                             p1[1] + offset * (p2[1] - p1[1]),
                             p1[2] + offset * (p2[2] - p1[2]))

            # Interpolate and normalize gradient for normal
            g1 = samples[v1_idx][0]
            g2 = samples[v2_idx][0]
            edgeNormal[i] = normalize((g1[0] + offset * (g2[0] - g1[0]),
                                       g1[1] + offset * (g2[1] - g1[1]),
                                       g1[2] + offset * (g2[2] - g1[2])))

    # 6. Emit triangles
    baseIdx = (id_x + id_y * Width + id_z * Width * Height) * 15

    for i in range(5):
        triOffset = selector * 16 + 3 * i
        e1 = TriangleConnectionTable[triOffset]
        if e1 == 15:
            break  # End of triangle list

        e2 = TriangleConnectionTable[triOffset + 1]
        e3 = TriangleConnectionTable[triOffset + 2]

        # Emit 3 vertices
        for j in range(3):
            edgeIdx = e1 if j == 0 else (e2 if j == 1 else e3)
            vertIdx = baseIdx + 3 * i + j

            v = [0.0, 0.0, 0.0, 1.0]  # position
            v[0], v[1], v[2] = edgeVertex[edgeIdx]
            v.extend(edgeNormal[edgeIdx])  # normal
            Buffer[vertIdx] = v
```

**Parameters:**
- `gridSize`: The physical size of a single voxel cube in world units [S1, unofficial].
- `N`: The size of the voxel array for each dimension. In static examples, $N=64$; in animated examples, $N=40$ [S2, unofficial].
- `SIZE`: The size of the output buffer, calculated as $N \times N \times N \times 15$ vertices [S2, unofficial].
- `_Target`: The scalar value threshold for surface extraction. Default value 0.0f [S2, unofficial].
- `_Border`: Integer parameter defining the border width to exclude from processing. Default value 1 [S2, unofficial].
- `_Width`, `_Height`, `_Depth`: Dimensions of the voxel grid. Used for linear indexing and boundary checks [S2, unofficial].

**Edge Cases and Pitfalls:**
- Texture filtering must be `NEAREST` and wrapping `CLAMP_TO_EDGE` to prevent interpolation artifacts in integer lookups [S1, unofficial].
- The buffer size must be fixed, but the number of generated vertices is unknown until runtime. The solution is to allocate the maximum possible size and leave unused vertices zero-filled. This is inefficient but has no significant performance impact in simple scenes [S2, unofficial].
- $N$ must be divisible by 8 because there are 8 threads run per group in the compute shader dispatch [S2, unofficial].
- Boundary vertices are excluded by checking `id.x >= _Width - 1 - _Border` etc. This prevents accessing voxels outside the grid and ensures normals are computed correctly at borders [S2, unofficial].
- When `delta` ($v_2 - v_1$) is 0.0f, the offset is set to 0.5f to avoid division by zero. This handles flat regions where the surface is parallel to the edge [S2, unofficial].

## Subtopics

### [Marching Cubes on GPU](3767-marching-cubes-on-gpu.md)
A technique to extract an isosurface from a 3D scalar field by executing the Marching Cubes algorithm within a GPU compute shader. It generates triangle geometry for each voxel where the isosurface passes, using a lookup table for topology and linear interpolation for vertex positions. Unlike CPU-based implementations, this method leverages massive parallelism to process voxels simultaneously, often outputting geometry directly to structured buffers or append buffers for subsequent rendering. It builds on [GPU Marching Cubes with Lookup Tables](3690-gpu-marching-cubes-with-lookup-tables.md) by utilizing compute shaders for the core extraction logic rather than fragment shaders or texture-based lookups alone.

## Operating characteristics
-   **Time Complexity:** Not given in the sources. [S2, unofficial]
-   **Memory Complexity:** The vertex buffer requires $N^3 \times 15 \times 7$ floats (position + normal), plus lookup tables of size $256 \times 16$ and $256$ integers [S2, unofficial].
-   **Performance:** Rendering performance is comparable to converting the buffer to a normal mesh, as the vertex shader runs for each vertex in the buffer but generates no fragments for unused ones [S2, unofficial]. For complex scenes, an append buffer or counter buffer might be more efficient to avoid processing zero-area triangles [S2, unofficial].
-   **Strengths:** Massive parallelism, no dynamic allocation during extraction, simple rendering pipeline integration via `DrawProcedural` [S2, unofficial].
-   **Limitations:** Fixed-size buffer leads to memory waste if the surface area is small. Boundary handling requires explicit checks or padding [S2, unofficial].

## Background
The method is a GPU adaptation of the classic Marching Cubes algorithm [S1, unofficial][S2, unofficial][S3, unofficial]. It was popularized in the context of real-time procedural generation, such as in the "Marching-Cubes-On-The-GPU" project by Scrawk, which demonstrated generating voxels and mesh entirely on the GPU using compute shaders and Unity's `DrawProcedural` [S2, unofficial]. Variations exist in academic and open-source repositories, often optimizing for specific hardware features like texture lookups for lookup tables [S1, unofficial] or structured buffers for direct memory access [S2, unofficial].

## Sources
[S1] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
[S2] Scrawk/Marching-Cubes-On-The-GPU, https://github.com/Scrawk/Marching-Cubes-On-The-GPU, fetched 2026-10-26 (unofficial)
[S3] 2JacT/Marching-Cubes-Terrain, https://github.com/2JacT/Marching-Cubes-Terrain, fetched 2026-10-27 (unofficial)
