# Primal Grid Marching Cubes

Also called: Compute Shader Marching Cubes, Marching Cube

## Overview
Primal Grid Marching Cubes is a GPU-accelerated implementation of the Marching Cubes algorithm that extracts a triangular mesh from a 3D scalar field (volume grid) using compute shaders [S1, S2, unofficial][S3, unofficial]. It solves the performance bottleneck of CPU-based surface extraction by processing each voxel independently in parallel, utilizing precalculated lookup tables and atomic counters for buffer management [S1, unofficial]. Unlike CPU implementations that rely on dynamic arrays or linked lists, this method uses fixed-size buffers with a global atomic counter and a cleanup pass, ensuring deterministic memory usage and GPU-friendly parallelism [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume grid (texture or buffer) containing density or signed distance field (SDF) values, an isovalue threshold, grid dimensions ($D_x, D_y, D_z$), and a scaling factor [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Output:** A triangle mesh consisting of vertex positions, vertex normals, and an index buffer defining the triangles [S1, unofficial].

**Data Structures:**
1.  **TriangleTable:** A structured buffer of 256 `uint2` elements (or `int8_t[256][16]` in CUDA implementations) [S1, unofficial][S2, unofficial]. Each entry corresponds to one of the 256 possible cube states (bitmasks of vertex signs). It stores edge indices (0–11) that form the triangles for that configuration, padded with -1 or 15 to indicate end of configuration [S1, unofficial][S2, unofficial].
2.  **Counter:** A single `uint` compute buffer used as an atomic counter to allocate triangle slots in the output buffers [S1, unofficial].
3.  **VertexBuffer:** A `RWByteAddressBuffer` (or equivalent) storing vertex data. Each vertex occupies 24 bytes: 12 bytes for `float3` position and 12 bytes for `float3` normal [S1, unofficial].
4.  **IndexBuffer:** A `RWByteAddressBuffer` storing triangle indices. Each triangle consists of 3 `uint32` indices, occupying 12 bytes [S1, unofficial].
5.  **Voxels:** The input scalar field, accessed as a 3D texture or linear buffer [S1, unofficial][S3, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Allocate `VertexBuffer` with capacity $3 \times \text{MaxTriangle}$ vertices.
    *   Allocate `IndexBuffer` with capacity $3 \times \text{MaxTriangle}$ indices.
    *   Initialize `Counter` to 0 [S1, unofficial].
    *   Load the `TriangleTable` into a shader-accessible buffer [S1, unofficial].

2.  **Compute Shader Dispatch:**
    *   Launch a compute shader kernel (e.g., `[numthreads(4, 4, 4)]`) with one thread group per voxel or block of voxels [S1, unofficial].
    *   Each thread processes one voxel cube at grid coordinate `id = (x, y, z)` [S1, unofficial].

3.  **Boundary Check:**
    *   If `id.x + 1 >= Dims.x` or `id.y + 1 >= Dims.y` or `id.z + 1 >= Dims.z`, return immediately [S1, unofficial].

4.  **Sample Vertices:**
    *   For each of the 8 vertices of the cube (index `i` from 0 to 7):
        *   Calculate the grid coordinate: `vertex_id = id + CubeVertex(i)`, where `CubeVertex(i)` maps the bit index `i` to 3D coordinates (e.g., bit 0 -> (0,0,0), bit 1 -> (1,0,0), etc.) [S1, unofficial].
        *   Sample the scalar value $v$ and gradient $\nabla v$ at `vertex_id`. The gradient is typically computed via central differences or finite differences from the voxel buffer [S1, unofficial].
        *   Store in `samples[i] = (gradient_x, gradient_y, gradient_z, scalar_value)` [S1, unofficial].

5.  **Determine Cube Configuration:**
    *   Calculate the configuration selector (bitmask) `selector`:
        $$ \text{selector} = \sum_{i=0}^{7} (\text{samples}[i].w < \text{Isovalue}) \ll i $$
    *   If `selector == 0` or `selector == 0xFF`, the cube is entirely inside or outside the isosurface; return immediately [S1, unofficial].

6.  **Retrieve Triangle Configuration:**
    *   Look up `tri_data = TriangleTable[selector]` [S1, unofficial].
    *   The `tri_data` contains a sequence of edge indices. The first 8 edges are stored in the lower 32 bits of the first `uint`, and edges 8-15 in the second `uint` (or as a flat array of 16 `int8_t` values) [S1, unofficial][S2, unofficial].

7.  **Generate Triangles:**
    *   Iterate through the edge indices in `tri_data` in steps of 3 (indices $e_1, e_2, e_3$) [S1, unofficial].
    *   If an edge index is 15 (or -1 in some tables), the configuration is exhausted; break [S1, unofficial][S2, unofficial].
    *   For each edge index $e$, determine the two vertices of that edge using `EdgeVertexPair(e)` [S1, unofficial].
    *   Let the two vertices of the edge be $V_1$ (from `samples[e_1]`) and $V_2$ (from `samples[e_2]`) [S1, unofficial].
    *   Calculate the interpolation parameter $t$:
        $$ t = \frac{\text{Isovalue} - V_1.w}{V_2.w - V_1.w} $$
    *   Calculate the intersection point position $P$ and normal $N$:
        $$ P = \text{TransformPoint}(\text{lerp}(V_1.\text{pos}, V_2.\text{pos}, t)) $$
        $$ N = -\text{normalize}(\text{lerp}(V_1.\text{grad}, V_2.\text{grad}, t)) $$
        Where `TransformPoint(p)` maps grid coordinates to object space: $P_{obj} = (p + 0.5 - \text{Dims}/2) \times \text{Scale}$ [S1, unofficial].
        *Note: Some implementations use simple midpoint interpolation $(V_1 + V_2)/2$ if the field is binary or for simplicity [S4, unofficial].*

8.  **Atomic Allocation and Write:**
    *   Atomically increment the `Counter` to get the current triangle index `count`:
        $$ \text{count} = \text{Counter}.Increment() $$
    *   If `count >= MaxTriangle`, return to prevent buffer overflow [S1, unofficial].
    *   Calculate the vertex buffer offset: `vidx = count * 3` [S1, unofficial].
    *   Write the three vertices ($P_1, P_2, P_3$) and their normals ($N_1, N_2, N_3$) to the `VertexBuffer` at offsets `vidx*24`, `(vidx+1)*24`, `(vidx+2)*24` [S1, unofficial].
    *   Write the indices `vidx`, `vidx+1`, `vidx+2` to the `IndexBuffer` at offset `vidx*12` [S1, unofficial].

9.  **Cleanup (Optional but Recommended):**
    *   After the reconstruction dispatch, run a `ClearUnused` kernel. This kernel atomically increments the counter until it reaches `MaxTriangle`, writing zeroed vertices and indices to the remaining buffer space to ensure clean data for the mesh [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader Kernel: MeshReconstruction
# Inputs: Dims (uint3), Isovalue (float), Scale (float), MaxTriangle (uint)
# Buffers: Voxels (Texture3D/SBuffer), TriangleTable (Buffer<uint2>), 
#          VertexBuffer (RWByteAddressBuffer), IndexBuffer (RWByteAddressBuffer), Counter (Counter)

def CubeVertex(index):
    x = index & 1
    y = (index >> 1) & 1
    z = (index >> 2) & 1
    return (x ^ y, y, z) # Simplified mapping based on source logic

def EdgeVertexPair(edge_index):
    v1 = edge_index & 7
    if edge_index < 8:
        v2 = ((edge_index + 1) & 3) | (edge_index & 4)
    else:
        v2 = v1 + 4
    return (v1, v2)

def VoxelValueWithGradient(x, y, z):
    # Sample scalar and compute gradient via central differences
    # Returns float4 (gx, gy, gz, value)
    pass

def TransformPoint(p):
    return (p + 0.5 - Dims / 2.0) * Scale

kernel void MeshReconstruction(uint3 id : SV_DispatchThreadID) {
    // 1. Boundary Check
    if (id.x + 1 >= Dims.x || id.y + 1 >= Dims.y || id.z + 1 >= Dims.z) {
        return;
    }

    // 2. Sample 8 Vertices
    float4 samples[8];
    for (uint i = 0; i < 8; i++) {
        uint3 v_id = id + CubeVertex(i);
        samples[i] = VoxelValueWithGradient(v_id.x, v_id.y, v_id.z);
    }

    // 3. Calculate Selector
    uint selector = 0;
    for (uint i = 0; i < 8; i++) {
        if (samples[i].w < Isovalue) {
            selector |= (1 << i);
        }
    }

    // 4. Early Exit for Empty/Filled Cubes
    if (selector == 0 || selector == 0xFF) {
        return;
    }

    // 5. Get Triangle Configuration
    uint2 tri_data = TriangleTable[selector];
    
    // 6. Process Triangles
    // The table stores edge indices. We iterate through them.
    // Assuming a flat interpretation or unpacking from uint2
    uint edge_indices[16];
    edge_indices[0] = (tri_data.x >> 0) & 0x7;
    edge_indices[1] = (tri_data.x >> 3) & 0x7;
    edge_indices[2] = (tri_data.x >> 6) & 0x7;
    edge_indices[3] = (tri_data.x >> 9) & 0x7;
    edge_indices[4] = (tri_data.x >> 12) & 0x7;
    edge_indices[5] = (tri_data.x >> 15) & 0x7;
    edge_indices[6] = (tri_data.x >> 18) & 0x7;
    edge_indices[7] = (tri_data.x >> 21) & 0x7;
    edge_indices[8] = (tri_data.y >> 0) & 0x7;
    edge_indices[9] = (tri_data.y >> 3) & 0x7;
    edge_indices[10] = (tri_data.y >> 6) & 0x7;
    edge_indices[11] = (tri_data.y >> 9) & 0x7;
    edge_indices[12] = (tri_data.y >> 12) & 0x7;
    edge_indices[13] = (tri_data.y >> 15) & 0x7;
    edge_indices[14] = (tri_data.y >> 18) & 0x7;
    edge_indices[15] = (tri_data.y >> 21) & 0x7;

    uint tri_count = 0;
    for (int i = 0; i < 15; i += 3) {
        uint e1 = edge_indices[i];
        uint e2 = edge_indices[i+1];
        uint e3 = edge_indices[i+2];

        if (e1 == 15) break; // End of configuration

        // Get vertex pairs for each edge
        uint2 vp1 = EdgeVertexPair(e1);
        uint2 vp2 = EdgeVertexPair(e2);
        uint2 vp3 = EdgeVertexPair(e3);

        // Helper to get intersection point for an edge
        auto get_intersection = [&](uint2 vp) -> float3 {
            float4 s1 = samples[vp.x];
            float4 s2 = samples[vp.y];
            float t = (Isovalue - s1.w) / (s2.w - s1.w);
            float3 pos = lerp(s1.xyz, s2.xyz, t);
            return TransformPoint(pos);
        };
        
        auto get_normal = [&](uint2 vp) -> float3 {
            float4 s1 = samples[vp.x];
            float4 s2 = samples[vp.y];
            float t = (Isovalue - s1.w) / (s2.w - s1.w);
            float3 grad = lerp(s1.xyz, s2.xyz, t);
            return -normalize(grad);
        };

        float3 p1 = get_intersection(vp1);
        float3 n1 = get_normal(vp1);
        float3 p2 = get_intersection(vp2);
        float3 n2 = get_normal(vp2);
        float3 p3 = get_intersection(vp3);
        float3 n3 = get_normal(vp3);

        // Atomic Counter
        uint count = Counter.Increment();
        if (count >= MaxTriangle) return;

        uint vidx = count * 3;
        
        // Write Vertices (24 bytes each: 12 pos + 12 normal)
        VertexBuffer.Store(vidx * 24, p1);
        VertexBuffer.Store((vidx * 24) + 12, n1);
        VertexBuffer.Store((vidx + 1) * 24, p2);
        VertexBuffer.Store(((vidx + 1) * 24) + 12, n2);
        VertexBuffer.Store((vidx + 2) * 24, p3);
        VertexBuffer.Store(((vidx + 2) * 24) + 12, n3);

        // Write Indices (12 bytes: 3 uints)
        IndexBuffer.Store(vidx * 12, vidx);
        IndexBuffer.Store((vidx * 12) + 4, vidx + 1);
        IndexBuffer.Store((vidx * 12) + 8, vidx + 2);
    }
}
```

## Subtopics

### [Dual Marching Cubes](906-dual-marching-cubes.md)
Dual Marching Cubes (DMC) extracts a topological manifold isosurface from a scalar volume grid by constructing a mesh on a grid dual to the primal sampling grid. It solves the connectivity and non-manifold defects of standard Marching Cubes by replacing triangulated surface patches with single vertices and connecting them into quadrilaterals. Unlike standard MC, which outputs a primitive soup of triangles, DMC produces a connected quadrilateral mesh with full 1-ring connectivity, enabling smoothing and subdivision.

### [GPU Marching Cubes with Lookup Tables](3690-gpu-marching-cubes-with-lookup-tables.md)
A GPU-based implementation of the Marching Cubes algorithm that uses pre-computed lookup tables stored in 2D textures or structured buffers to determine edge intersections and triangle configurations for a voxel grid. It generates a triangle mesh from a 3D scalar field (voxels) using compute shaders, processing each voxel independently to determine surface intersections and outputting vertex data (position and normal) into a structured buffer. Unlike CPU-based implementations, this method leverages massive parallelism to process voxels simultaneously, often outputting geometry directly to structured buffers or append buffers for subsequent rendering.

### CPU Marching Cubes Fallback
A CPU-based fallback for Marching Cubes in CuMCubes, which samples a function at grid points to create a density grid, then calls the GPU Marching Cubes implementation after transferring the grid to the GPU [S2, unofficial]. In `marching_cubes_func`, it iterates over the sample points grid using nested loops, calls the user-provided Python function to compute density, stores the result in a CPU tensor, transfers it to the GPU, and then invokes the GPU wrapper [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N^3)$ for a grid of resolution $N \times N \times N$, as each voxel is processed independently in parallel [S4, unofficial].
*   **Memory Complexity:** The geometry buffer scales as $O(N^3)$, with a fixed maximum of 15 vertices (5 triangles) per cube [S4, unofficial]. The output buffers are pre-allocated to a fixed `MaxTriangle` budget [S1, unofficial].
*   **Performance:** Significantly faster than CPU implementations due to massive parallelism on the GPU [S2, unofficial]. Performance is limited by memory bandwidth when sampling the volume texture and writing to the output buffers [S1, unofficial].
*   **Strengths:** Deterministic memory usage, GPU-friendly parallelism, supports both precomputed density grids and on-the-fly implicit function evaluation [S1, unofficial][S2, unofficial].
*   **Limitations:** Fixed buffer size requires a budget estimation; overflow is handled by discarding triangles or requiring a larger budget [S1, unofficial]. Topological ambiguities (e.g., Type A hole) can still occur, leading to discontinuities or holes [S7]. Vertex interpolation using fixed midpoints (in some variants) assumes the isosurface lies exactly at the geometric midpoint [S4, unofficial].

## Background
The Primal Grid Marching Cubes method is a GPU adaptation of the classic Marching Cubes algorithm, originally described by Lorensen and Cline [S1, unofficial]. The specific implementation details, such as the triangle table structure and edge vertex mappings, are often sourced from Paul Bourke's 'Polygonise' geometry reference [S1, unofficial][S2, unofficial]. The technique has been implemented in various contexts, including Unity compute shaders (ComputeMarchingCubes) [S1, unofficial], CUDA extensions for PyTorch (CuMCubes) [S2, unofficial], and standalone OpenGL/CUDA applications [S3, unofficial][S4, unofficial]. It is widely used in real-time volume rendering, medical imaging, and procedural geometry generation where high-performance surface extraction is required.

## Sources
[S1] keijiro/ComputeMarchingCubes, https://github.com/keijiro/ComputeMarchingCubes, fetched 2026-10-26 (unofficial)
[S2] lzhnb/CuMCubes, https://github.com/lzhnb/CuMCubes, fetched 2026-10-26 (unofficial)
[S3] mwalczyk/marching-cubes, https://github.com/mwalczyk/marching-cubes, fetched 2026-10-26 (unofficial)
[S4] ForeverDavid/marching-cubes-cuda, https://github.com/ForeverDavid/marching-cubes-cuda, fetched 2026-10-26 (unofficial)
[S5] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S6] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S7] Local hull-based surface construction of volumetric data from silhouettes, https://doi.org/10.1109/tip.2008.926149, fetched 2026-10-30
