# GPU Marching Cubes (Compute Shader)
Also called: Marching Cubes GPU, Unity Marching Cubes Compute Shader

## Overview
A GPU-based implementation of the Marching Cubes algorithm that extracts an isosurface from a scalar density field using a compute shader, typically within a framework like Unity [S1, unofficial]. It differs from CPU-based immediate mode approaches by leveraging parallel compute threads to process voxels simultaneously, outputting geometry directly to an append buffer for indirect drawing [S1, unofficial]. It builds on [GPU Acceleration and Parallel Pipelines](4136-gpu-acceleration-and-parallel-pipelines.md) by utilizing structured buffers and indirect draw calls to handle variable output sizes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D texture (`Texture3D`) representing the scalar density field, a grid resolution integer, and an isovalue threshold (default 0.5) [S1, unofficial].
*   **Output:** A stream of triangles (vertices with position and normal) stored in an append structured buffer, rendered via indirect draw calls [S1, unofficial].

**Data Structures:**
1.  **Lookup Tables:** Static constant arrays in the compute shader [S1, unofficial].
    *   `edgeTable`: 256-entry array of 12-bit bitmasks [S1, unofficial].
    *   `triTable`: 256×16 integer array. Rows correspond to case indices. Columns store edge indices grouped in triplets for triangles, terminated by `-1` [S1, unofficial].
2.  **Append Structured Buffer (`triangleRW`):**
    *   Type: `ComputeBufferType.Append` [S1, unofficial].
    *   Capacity: $(Resolution - 1)^3 \times 5$ elements [S1, unofficial].
    *   Element Size: 72 bytes (`sizeof(float) * 18`) per triangle [S1, unofficial].
    *   Struct Layout: Each element is a `Triangle` struct containing 3 `Vertex` structs. Each `Vertex` contains `float3 vPosition` and `float3 vNormal` [S1, unofficial].
3.  **Indirect Argument Buffer (`argBuffer`):**
    *   Type: `ComputeBufferType.IndirectArguments` [S1, unofficial].
    *   Size: 4 integers (16 bytes) [S1, unofficial].
    *   Content: `{ vertex_count, instance_count, start_vertex, start_instance }` [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Find the compute shader kernel named "MarchingCubes" [S1, unofficial].
2.  **Buffer Allocation:** Allocate `appendVertexBuffer` with capacity $(Resolution - 1)^3 \times 5$ elements of 72 bytes each [S1, unofficial]. Allocate `argBuffer` with 4 integers [S1, unofficial].
3.  **Parameter Setup:** Set `_gridSize` to `Resolution`, `_isoLevel` to the threshold (default 0.5), and bind `appendVertexBuffer` to the kernel's `triangleRW` buffer [S1, unofficial].
4.  **Reset Counter:** Call `appendVertexBuffer.SetCounterValue(0)` before each frame to clear previous output [S1, unofficial].
5.  **Dispatch:** Dispatch the compute shader kernel with thread groups sized `(Resolution/8, Resolution/8, Resolution/8)`, implying 8×8×8 threads per group [S1, unofficial].
6.  **Count Retrieval:** Initialize `argBuffer` with `{0, 1, 0, 0}` [S1, unofficial]. Use `ComputeBuffer.CopyCount` to copy the append buffer's current count to `argBuffer` at offset 0 [S1, unofficial]. Read back the count from `argBuffer` to the CPU [S1, unofficial].
7.  **Draw Argument Adjustment:** Update `argBuffer[0]` with the retrieved count (the source specifies multiplying by 3 to account for triangle indices) [S1, unofficial].
8.  **Rendering:** Set the material pass, bind `appendVertexBuffer` to the shader's `triangles` buffer, set the model matrix, and call `Graphics.DrawProceduralIndirect` with `MeshTopology.Triangles` and `argBuffer` [S1, unofficial].

**Formulas:**
*   **Case Index:** $C = \sum_{i=0}^{7} b_i \cdot 2^i$, where $b_i = 1$ if $V(v_i) < I$, else $0$ [G].
*   **Edge Intersection:** $P = v_a + \frac{I - V(v_a)}{V(v_b) - V(v_a)} (v_b - v_a)$ for an edge between vertices $v_a$ and $v_b$ [G].

**Parameters:**
*   `Resolution`: Grid resolution for the marching cubes volume. Used to calculate buffer sizes and dispatch threads [S1, unofficial].
*   `isoLevel`: Scalar threshold value for isosurface extraction. Default value is 0.5 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hardware Support:** The implementation assumes DX11 hardware. Mobile support is uncertain and likely unsupported [S1, unofficial].
*   **Density Field Generation:** The example generates the density field on the CPU, which is a bottleneck. For real applications, `Texture3D` should be replaced with `RenderTexture` [S1, unofficial].
*   **Ambiguity:** Standard Marching Cubes ambiguity cases (46, 47, 98, 99, 210, 213, 214, 215) use fixed triangulation, risking cracks if adjacent voxels resolve differently [G].
*   **Loop Bounds:** The triangle extraction loop must step by 3 or check bounds to prevent out-of-range access when reading triplet indices from the lookup table [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_marching_cubes(resolution, isovalue, compute_shader):
    kernel_id = compute_shader.FindKernel("MarchingCubes")
    triangle_capacity = (resolution - 1) ** 3 * 5
    append_buffer = CreateAppendBuffer(triangle_capacity, 72)
    arg_buffer = CreateIndirectBuffer(4)
    compute_shader.SetInt("_gridSize", resolution)
    compute_shader.SetFloat("_isoLevel", isovalue)
    compute_shader.SetBuffer(kernel_id, "triangleRW", append_buffer)
    return kernel_id, append_buffer, arg_buffer

def execute_frame(kernel_id, append_buffer, arg_buffer, density_texture, material):
    append_buffer.SetCounterValue(0)
    group_x = resolution // 8
    group_y = resolution // 8
    group_z = resolution // 8
    compute_shader.Dispatch(kernel_id, group_x, group_y, group_z)
    
    arg_data = [0, 1, 0, 0]
    arg_buffer.SetData(arg_data)
    ComputeBuffer.CopyCount(append_buffer, arg_buffer, 0)
    arg_data = arg_buffer.GetData()
    vertex_count = arg_data[0]
    
    # Source specifies multiplying by 3 for triangle indices
    arg_data[0] = vertex_count * 3
    arg_buffer.SetData(arg_data)
    
    material.SetPass(0)
    material.SetBuffer("triangles", append_buffer)
    material.SetMatrix("_modelMatrix", GetModelMatrix())
    Graphics.DrawProceduralIndirect(MeshTopology.Triangles, arg_buffer, 0)

def compute_case_index(values, isovalue):
    case_index = 0
    for i in range(8):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def extract_edge_intersection(v_a, v_b, val_a, val_b, isovalue):
    t = (isovalue - val_a) / (val_b - val_a)
    return lerp(v_a, v_b, t)

def extract_triangles(case_index, triangle_table, edge_intersections):
    triangles = []
    tri_indices = triangle_table[case_index]
    i = 0
    while i < 16:
        if tri_indices[i] == -1:
            break
        e1 = tri_indices[i]
        e2 = tri_indices[i + 1]
        e3 = tri_indices[i + 2]
        p1 = edge_intersections[e1]
        p2 = edge_intersections[e2]
        p3 = edge_intersections[e3]
        triangles.append((p1, p2, p3))
        i += 3
    return triangles

def gpu_kernel_voxel(thread_id, resolution, density_texture, isovalue, edge_table, tri_table, append_buffer):
    x = thread_id.x
    y = thread_id.y
    z = thread_id.z
    if x >= resolution - 1 or y >= resolution - 1 or z >= resolution - 1:
        return
    
    # Fetch 8 voxel values
    values = [density_texture.Sample(x + dx, y + dy, z + dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    vertices = [(x + dx, y + dy, z + dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    
    case_index = compute_case_index(values, isovalue)
    edge_mask = edge_table[case_index]
    
    edge_intersections = {}
    for e in range(12):
        if (edge_mask >> e) & 1:
            v_a, v_b = EDGE_VERTICES[e]
            val_a, val_b = values[v_a], values[v_b]
            edge_intersections[e] = extract_edge_intersection(vertices[v_a], vertices[v_b], val_a, val_b, isovalue)
            
    triangles = extract_triangles(case_index, tri_table, edge_intersections)
    for tri in triangles:
        append_buffer.Append(Triangle(tri[0], tri[1], tri[2]))
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel is processed by a single compute thread group or thread [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for the input texture and output buffer. The output buffer is pre-allocated to the maximum possible size $(Resolution-1)^3 \times 5$ triangles [S1, unofficial].
*   **Performance:** Performance depends on GPU compute capability and the density of the isosurface. The use of an append buffer avoids the need for a pre-pass to count vertices, but requires a readback to determine the draw call size [S1, unofficial].
*   **Strengths:** Parallel processing of voxels; no CPU-side geometry generation overhead; flexible output via indirect draw calls [S1, unofficial].
*   **Limitations:** Requires DX11; CPU-side density generation in the reference implementation is slow; fixed maximum output size may waste memory for sparse fields [S1, unofficial].
*   **When to use:** Real-time isosurface extraction in Unity/DX11 environments where the density field is available as a texture [S1, unofficial].
*   **When not to use:** Mobile platforms (unsupported); scenarios requiring dynamic density field updates on GPU without CPU bottleneck (requires `RenderTexture` integration); non-DX11 hardware [S1, unofficial].

## Background
This implementation was developed for Unity 5.6 by Pavel Kouril [S1, unofficial]. It relies on the algorithm and lookup tables by Paul Bourke [S1, unofficial] and gradient normals calculation from an Angelfire page [S1, unofficial]. It is an unofficial implementation hosted on GitHub [S1, unofficial].

## Sources
[S1] pavelkouril/unity-marching-cubes-gpu, https://github.com/pavelkouril/unity-marching-cubes-gpu, fetched 2026-10-26 (unofficial)
