# Primal Grid Marching Cubes

Also called: Compute Shader Marching Cubes, Marching Cube

## Overview
Primal Grid Marching Cubes refers to GPU-accelerated implementations of the Marching Cubes algorithm that process a 3D scalar volume grid using compute shaders to output a triangle mesh [S1, S2, S3, unofficial]. It solves the problem of converting discrete scalar fields (such as Signed Distance Fields or density volumes) into polygonal surfaces by evaluating each voxel independently to determine intersection topology and geometry [S1, S4, unofficial]. Unlike CPU-based implementations that may rely on dynamic arrays or linked lists, this method uses fixed-size buffers managed by atomic counters and a cleanup pass, ensuring deterministic memory usage and high parallelism [S1, S2, unofficial]. It builds on the standard [Marching Cubes](23845-marching-cubes.md) algorithm but optimizes the data flow for GPU execution by leveraging precomputed lookup tables stored in structured buffers or textures [S1, S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (volume grid) of size $N_x \times N_y \times N_z$, an isovalue threshold $T$, and a bounding box defined by minimum and maximum coordinates [S1, S2, S3, S4, unofficial]. The scalar field may be provided as a precomputed tensor or evaluated on-the-fly via an implicit function $f(x,y,z)$ [S2, S3, unofficial].
*   **Output:** A triangle mesh consisting of vertex positions, vertex normals, and triangle indices [S1, S3, S4, unofficial].

**Data Structures:**
1.  **Triangle Table:** A lookup table mapping the 256 possible binary configurations of a cube's vertices (inside/outside relative to the isovalue) to the set of edges that intersect the isosurface [S1, S2, S3, S4, unofficial].
    *   *Layout (GPU/Compute Shader):* A structured buffer of `uint2` (or `ulong` pairs), size 256. Each entry stores edge indices packed into the lower 32 bits of the first integer and edges 8-15 in the second [S1, unofficial].
    *   *Layout (CPU/OpenGL):* A contiguous array `int triangle_table[256][16]` in row-major order [S2, S3, unofficial].
2.  **Vertex Buffer:** A write-only buffer (e.g., `RWByteAddressBuffer` or VBO) storing vertex data. Each vertex occupies 24 bytes: 12 bytes for position (`float3`) and 12 bytes for normal (`float3`) [S1, unofficial].
3.  **Index Buffer:** A write-only buffer storing triangle indices. Each triangle consists of 3 `uint32` indices, occupying 12 bytes [S1, unofficial].
4.  **Counter:** A single-element compute buffer (`Counter` type) used to atomically allocate slots in the vertex and index buffers [S1, unofficial].
5.  **Grid/Points Array:** An array of `float4` structures storing grid coordinates and scalar values. For a grid of $N$ points per axis, the grid/cube data size is $(N-1)^3 \times 16$ elements, and the output geometry buffer size is $(N-1)^3 \times 15$ elements [S4, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    *   Allocate the Vertex Buffer with capacity $3 \times \text{MaxTriangle}$ vertices [S1, unofficial].
    *   Allocate the Index Buffer with capacity $3 \times \text{MaxTriangle}$ indices [S1, unofficial].
    *   Initialize the Atomic Counter to 0.
    *   Load the Triangle Table into GPU memory (texture or structured buffer) [S1, S2, S3, S4, unofficial].
    *   Define the grid resolution $(N_x, N_y, N_z)$ and the isovalue $T$ [S1, S2, S3, S4, unofficial].

2.  **Voxel Processing (Compute Shader Kernel):**
    *   Launch a compute shader dispatch where each thread (or thread group) processes one voxel cube. The thread ID `id` maps to the grid coordinate $(x, y, z)$ [S1, unofficial].
    *   **Boundary Check:** If `id + 1` exceeds the grid dimensions in any axis, terminate the thread [S1, unofficial].
    *   **Sample Vertices:** Retrieve the scalar values and gradients for the 8 vertices of the current cube [S1, unofficial].
        *   Let $V_i$ be the vertex index $i \in [0, 7]$ [S1, unofficial].
        *   The grid coordinate of vertex $i$ is $id + \text{CubeVertex}(i)$, where $\text{CubeVertex}(i)$ returns the offset based on the bits of $i$ (e.g., $x = i \& 1, y = (i >> 1) \& 1, z = (i >> 2) \& 1$) [S1, unofficial].
        *   Sample the scalar value $w_i$ and gradient $\mathbf{g}_i = (g_x, g_y, g_z)$ at each vertex. The gradient is computed via finite differences (e.g., central difference) [S1, unofficial].
    *   **Calculate Configuration Selector:** Compute a bitmask `selector` representing which vertices are inside the isosurface.
        $$ \text{selector} = \sum_{i=0}^{7} \left( w_i < T \right) \ll i $$
        If `selector` is 0 or 255 (0xFF), all vertices are on the same side of the isosurface; return immediately [S1, unofficial].
    *   **Lookup Triangle Configuration:** Retrieve the triangle data for the `selector` from the Triangle Table. This data specifies which of the 12 cube edges are intersected by the isosurface [S1, unofficial].
    *   **Compute Intersections:** For each intersected edge $e$ (indices 0-11):
        *   Identify the two vertices $V_a$ and $V_b$ connected by edge $e$ using an edge-to-vertex mapping (e.g., `EdgeVertexPair(e)`) [S1, unofficial].
        *   Calculate the interpolation parameter $\alpha$:
            $$ \alpha = \frac{T - w_a}{w_b - w_a} $$
        *   Compute the intersection point position $\mathbf{p}$:
            $$ \mathbf{p} = \text{TransformPoint}\left( (1-\alpha)\mathbf{pos}_a + \alpha\mathbf{pos}_b \right) $$
            Where $\text{TransformPoint}$ maps grid indices to world space (e.g., $(p + 0.5 - \text{Dims}/2) \times \text{Scale}$) [S1, unofficial].
        *   Compute the normal $\mathbf{n}$ by interpolating the vertex gradients:
            $$ \mathbf{n} = -\text{normalize}\left( (1-\alpha)\mathbf{g}_a + \alpha\mathbf{g}_b \right) $$
    *   **Write Output:**
        *   Atomically increment the Counter to get the current triangle index `count` [S1, unofficial].
        *   If `count >= MaxTriangle`, return to prevent overflow [S1, unofficial].
        *   Write the three vertices of the triangle (computed from the intersected edges) to the Vertex Buffer at offset `count * 24` [S1, unofficial].
        *   Write the three vertex indices (`count*3`, `count*3+1`, `count*3+2`) to the Index Buffer at offset `count * 12` [S1, unofficial].

3.  **Cleanup (Optional but Recommended):**
    *   Run a second compute shader pass (e.g., `ClearUnused`) to fill any unused slots in the buffers with zeros, ensuring clean data for the mesh object [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader Kernel: MeshReconstruction
# Inputs: voxels (3D array), triangle_table (list of lists), counter (atomic counter), 
#         vertex_buffer (list), index_buffer (list)
# Parameters: dims (tuple), isovalue (float), scale (float), max_triangle (int)

def mesh_reconstruction_kernel(id_x, id_y, id_z, dims, isovalue, scale, max_triangle, voxels, triangle_table, counter, vertex_buffer, index_buffer):
    # 1. Boundary Check
    if id_x + 1 >= dims[0] or id_y + 1 >= dims[1] or id_z + 1 >= dims[2]:
        return

    # 2. Sample 8 Vertices
    samples = []
    for i in range(8):
        x_bit = i & 1
        y_bit = (i >> 1) & 1
        z_bit = (i >> 2) & 1
        # CubeVertex(i) returns offset based on bits of i: uint3(x^y, y, z)
        v_id = (id_x + (x_bit ^ y_bit), id_y + y_bit, id_z + z_bit)
        # Sample scalar and gradient (gradient computed via finite differences)
        w = voxels[v_id]
        gx = voxels[(v_id[0]+1, v_id[1], v_id[2])] - voxels[(v_id[0]-1, v_id[1], v_id[2])]
        gy = voxels[(v_id[0], v_id[1]+1, v_id[2])] - voxels[(v_id[0], v_id[1]-1, v_id[2])]
        gz = voxels[(v_id[0], v_id[1], v_id[2]+1)] - voxels[(v_id[0], v_id[1], v_id[2]-1)]
        samples.append({'pos': v_id, 'w': w, 'grad': (gx, gy, gz)})

    # 3. Calculate Selector
    selector = 0
    for i in range(8):
        if samples[i]['w'] < isovalue:
            selector |= (1 << i)

    # 4. Early Exit
    if selector == 0 or selector == 255:
        return

    # 5. Lookup Triangle Configuration
    tri_data = triangle_table[selector] # List of edge indices, terminated by -1 or 15

    # 6. Process Triangles
    idx = 0
    while idx < len(tri_data):
        e1 = tri_data[idx]
        if e1 == 15 or e1 == -1:
            break
        e2 = tri_data[idx + 1]
        e3 = tri_data[idx + 2]
        idx += 3

        # Compute vertices for the triangle
        p1, n1 = compute_intersection(samples, e1, isovalue, scale, dims)
        p2, n2 = compute_intersection(samples, e2, isovalue, scale, dims)
        p3, n3 = compute_intersection(samples, e3, isovalue, scale, dims)

        # 7. Atomic Allocation
        count = counter.increment()
        if count >= max_triangle:
            return

        # 8. Write to Buffers
        vidx = count * 3
        vertex_buffer[vidx * 24 : (vidx + 1) * 24] = p1 + n1
        vertex_buffer[(vidx + 1) * 24 : (vidx + 2) * 24] = p2 + n2
        vertex_buffer[(vidx + 2) * 24 : (vidx + 3) * 24] = p3 + n3
        index_buffer[vidx * 12 : (vidx + 1) * 12] = (vidx, vidx + 1, vidx + 2)

def compute_intersection(samples, edge_index, isovalue, scale, dims):
    # EdgeVertexPair mapping from evidence
    v1_idx = edge_index & 7
    v2_idx = (edge_index + 1) & 3 | (edge_index & 4) if edge_index < 8 else v1_idx + 4
    
    v1 = samples[v1_idx]
    v2 = samples[v2_idx]
    
    param = (isovalue - v1['w']) / (v2['w'] - v1['w'])
    
    # Interpolate position
    pos1 = v1['pos']
    pos2 = v2['pos']
    interp_pos = (1 - param) * pos1 + param * pos2
    
    # Transform to world space
    dim_x, dim_y, dim_z = dims
    world_x = (interp_pos[0] + 0.5 - dim_x / 2) * scale
    world_y = (interp_pos[1] + 0.5 - dim_y / 2) * scale
    world_z = (interp_pos[2] + 0.5 - dim_z / 2) * scale
    
    # Interpolate normal
    grad1 = v1['grad']
    grad2 = v2['grad']
    interp_grad = (1 - param) * grad1 + param * grad2
    norm = -normalize(interp_grad)
    
    return (world_x, world_y, world_z), norm

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag)
```

**Parameters:**
*   `Isovalue`: The threshold value for surface extraction. Vertices with values below this are considered "inside" [S1, S2, S3, S4, unofficial].
*   `MaxTriangle`: The maximum number of triangles allowed in the output mesh, used to prevent buffer overflow [S1, S2, unofficial].
*   `Scale`: A scalar factor to transform grid coordinates to world/object space [S1, unofficial][S5][S6, unofficial].
*   `num_samples` / `Dims`: The resolution of the grid $(N_x, N_y, N_z)$ [S1, S2, S4, unofficial].
*   `implicit_func`: Optional callable $f(x, y, z) \to \text{float}$. When provided, the algorithm evaluates the function on the GPU/CPU instead of reading a precomputed tensor [S2, unofficial].
*   `bounds`: Specifies the 3D spatial extent as a tuple of two 3D tuples $((\text{min}_x, \text{min}_y, \text{min}_z), (\text{max}_x, \text{max}_y, \text{max}_z))$. Used to map grid indices to world coordinates [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Ambiguity:** Standard Marching Cubes suffers from topological ambiguity in cases where a face has intersection points on all four edges (e.g., Type A hole). This can lead to discontinuities or holes in the mesh [S7].
*   **Buffer Overflow:** If the mesh complexity exceeds `MaxTriangle`, triangles are dropped. A cleanup pass is required to zero out unused buffer entries to avoid rendering garbage [S1, S2, unofficial].
*   **Lookup Table Indices:** The table uses -1 (or 15 in some packed formats) to indicate the end of the triangle list. Implementations must filter these out to avoid invalid vertex references [S2, unofficial][S7].
*   **Interpolation Method:** Using geometric midpoints instead of scalar-weighted interpolation assumes the isosurface lies exactly at the midpoint or that values are binary. This can reduce accuracy for smooth fields [S4, unofficial][S7].

## Subtopics

### [Dual Marching Cubes](906-dual-marching-cubes.md)
Dual Marching Cubes (DMC) extracts a topological manifold isosurface by constructing a mesh on a grid dual to the primal sampling grid. It solves the connectivity and non-manifold defects of standard Marching Cubes by replacing triangulated surface patches with single vertices and connecting them into quadrilaterals. Unlike standard MC, which outputs a primitive soup of triangles, DMC produces a connected quadrilateral mesh with full 1-ring connectivity, enabling smoothing and subdivision.

### [GPU Marching Cubes with Lookup Tables](3690-gpu-marching-cubes-with-lookup-tables.md)
A GPU-based implementation of the Marching Cubes algorithm that uses pre-computed lookup tables stored in 2D textures or structured buffers to determine edge intersections and triangle configurations for a voxel grid. It generates a triangle mesh from a 3D scalar field (voxels) using compute shaders, processing each voxel independently to determine surface intersections and outputting vertex data (position and normal) into a structured buffer. Unlike CPU-based implementations, this method leverages massive parallelism to process voxels simultaneously, often outputting geometry directly to structured buffers or append buffers for subsequent rendering.

### CPU Marching Cubes Fallback
A CPU-based fallback for Marching Cubes in hybrid implementations (e.g., CuMCubes), which samples a function at grid points to create a density grid, then calls the GPU Marching Cubes implementation after transferring the grid to the GPU [S2, unofficial]. It iterates over the sample points grid using nested loops, calls the user-provided Python function to compute density, stores the result in a CPU tensor, transfers it to the GPU, and invokes the GPU wrapper [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N^3)$ for a grid of resolution $N \times N \times N$, as each voxel is processed independently and in parallel [S4, unofficial].
*   **Memory Complexity:** $O(N^3)$ for the input volume and $O(N^3)$ for the output geometry buffer (worst-case 15 vertices per cube) [S4, unofficial].
*   **Performance:** Highly parallel on GPUs due to the independent nature of voxel processing. Performance is limited by memory bandwidth for volume sampling and atomic contention on the counter buffer for high-density surfaces [S1, S4, unofficial].
*   **Strengths:** Deterministic memory usage (with fixed buffers), high throughput on modern GPUs, supports both precomputed grids and implicit functions [S1, S2, unofficial].
*   **Limitations:** Topological ambiguities can cause artifacts; requires careful buffer management to handle variable mesh sizes; fixed buffer size may waste memory if the mesh is sparse [S1, unofficial][S7].
*   **When to Use:** Real-time isosurface extraction from volumetric data (e.g., medical imaging, fluid simulation) where performance is critical and topology is relatively simple [S1, S3, unofficial].
*   **When Not to Use:** When topological correctness is paramount and ambiguities are common, or when memory is extremely constrained and the mesh size is highly variable [S7].

## Background
The Primal Grid Marching Cubes method is a GPU-accelerated adaptation of the classic Marching Cubes algorithm, based on Paul Bourke's "Polygonise" reference [S1, S2, unofficial]. The specific GPU implementations cited here (ComputeMarchingCubes, CuMCubes, etc.) were developed in the 2010s and 2020s to leverage compute shaders (DirectCompute, CUDA, OpenGL Compute) for real-time performance [S1, S2, S3, S4, unofficial]. The lookup tables used are typically sourced from Paul Bourke's "Polygonise" reference or PyMCubes [S2, S3, unofficial]. The method is widely used in scientific visualization, game development, and 3D printing for converting scalar fields into meshes [S1, S2, S3, unofficial].

## Sources
[S1] keijiro/ComputeMarchingCubes, https://github.com/keijiro/ComputeMarchingCubes, fetched 2026-10-26 (unofficial)
[S2] lzhnb/CuMCubes, https://github.com/lzhnb/CuMCubes, fetched 2026-10-26 (unofficial)
[S3] mwalczyk/marching-cubes, https://github.com/mwalczyk/marching-cubes, fetched 2026-10-26 (unofficial)
[S4] ForeverDavid/marching-cubes-cuda, https://github.com/ForeverDavid/marching-cubes-cuda, fetched 2026-10-26 (unofficial)
[S5] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S6] https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S7] Local hull-based surface construction of volumetric data from silhouettes, https://doi.org/10.1109/tip.2008.926149, fetched 2026-10-30
