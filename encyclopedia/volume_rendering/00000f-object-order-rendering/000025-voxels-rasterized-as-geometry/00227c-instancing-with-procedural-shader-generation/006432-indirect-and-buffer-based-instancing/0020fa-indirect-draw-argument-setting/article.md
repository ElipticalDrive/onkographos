# Indirect Draw Argument Setting

Also called: Vertex Pool

## Overview
Indirect Draw Argument Setting is a rendering optimization technique that batches multiple draw calls by storing command parameters in a buffer, allowing the GPU to execute them internally and reducing CPU/driver overhead [S1, unofficial]. It solves the problem of high driver overhead and state changes when rendering fragmented geometry such as voxel chunks [S1, unofficial]. Unlike standard hardware instancing which applies per-instance attributes to a base mesh, this method manages a pool of fixed-size vertex buckets and associates each occupied bucket with an indirect draw command, simplifying memory management for procedural meshing [S1, unofficial]. It builds on [Indirect and Buffer-Based Instancing](19066-indirect-and-buffer-based-instancing.md) [G].

## How it works
### Inputs and Outputs
The method takes base geometry (indices and vertex attributes), a persistently mapped vertex pool buffer, and an indirect argument buffer as inputs, and outputs rendered geometry with updated buffer states for subsequent GPU-driven steps [S1, S3, unofficial].

### Data Structures
* **Vertex Struct:** Interleaved float arrays for `position[3]`, `normal[3]`, and `color[4]`. Total stride is `sizeof(Vertex)` [S1, unofficial].
* **DAIC Struct (Draw Elements Arrays Indirect Command):** Contains `cnt` (uint, total indices to draw), `instCnt` (uint, total instances), `start` (uint, first index to draw), `baseVert` (uint, first vertex to draw), `baseInst` (uint, hardcoded to 0), and `index` (pointer to index data) [S1, unofficial].
* **Free Queue:** A `std::deque<T*>` storing pointers to available bucket starts, used for FIFO allocation [S1, unofficial].
* **VBO:** A persistently mapped buffer created with `glBufferStorage` using flags `GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT` [S1, unofficial].

### Numbered Steps
1. **Initialize VAO and VBO:** Create a Vertex Array Object (VAO) and a Vertex Buffer Object (VBO) [S1, unofficial]. Call a templated `format()` function to enable vertex attribute arrays, set their formats via `glVertexAttribFormat`, set binding divisors to 0, and bind the VBO offsets for position, normal, and color using `glBindVertexBuffer` [S1, unofficial].
2. **Allocate Pool:** Allocate a fixed-size buffer of $N$ buckets, each holding $K$ vertices, using `glBufferStorage` with the persistent mapping flags [S1, unofficial].
3. **Map Buffer:** Map the buffer persistently to obtain a CPU-accessible pointer (`start`) to the entire pool [S1, unofficial].
4. **Initialize Free Queue:** Create a FIFO queue (`free`) [S1, unofficial]. Iterate from $i = 0$ to $N-1$ and push `start + i*K` to the front of the queue [S1, unofficial].
5. **Populate DAIC:** For each occupied bucket, fill the DAIC struct fields (`cnt`, `instCnt`, `start`, `baseVert`, `baseInst=0`, `index`) [S1, unofficial].
6. **Execute Indirect Draw:** Call `glMultiDrawElementsIndirect` to read the DAIC structs from the buffer and issue the draw commands internally [S1, unofficial].
7. **Kernel Launch (Variant):** For compute-like tasks, trigger a vertex shader with zero input vertex attributes [S3, unofficial]. Threads are identified using `gl_VertexID` [S3, unofficial]. Update launch parameters via a lightweight 1-thread kernel writing to global memory pointers [S3, unofficial].

### Formulas
* **Bucket Address:** $\text{bucket\_addr}_i = \text{start} + i \times K$ for $0 \le i < N$ [S1, unofficial].
* **Indirect Argument Setup:**
  $$ \text{indirectArgsBuffer}[0] = \text{indirectArgsBuffer}[0] \times \text{vertexCountMultiplier} $$
  $$ \text{indirectArgsBuffer}[1] = \text{indirectArgsBuffer}[1] \times \text{instanceCountMultiplier} $$
  $$ \text{indirectArgsBuffer}[2] = \text{startVertex} $$
  $$ \text{indirectArgsBuffer}[3] = \text{startInstance} $$
  $$ \text{indirectArgsBuffer}[4] = 0 $$
  Where `indirectArgsBuffer` is a GPU-accessible array of unsigned integers, `vertexCountMultiplier` and `instanceCountMultiplier` scale the base counts, and `startVertex`/`startInstance` set base offsets [S2, unofficial].

### Parameters
* **K:** Number of vertices per bucket (size of each bucket) [S1, unofficial].
* **N:** Number of maximum buckets in the pool [S1, unofficial].
* **flag:** Buffer storage flags combining `GL_MAP_WRITE_BIT`, `GL_MAP_PERSISTENT_BIT`, and `GL_MAP_COHERENT_BIT` [S1, unofficial].
* **vertexCountMultiplier, instanceCountMultiplier, startVertex, startInstance:** Scaling and offset constants for indirect arguments [S2, unofficial].
* Typical values: Not given in the sources.

### Edge Cases and Pitfalls
* **Double Buffering/Synchronization:** Reusing memory in the vertex pool can cause race conditions if the GPU is still reading from a bucket while the CPU writes to it [S1, unofficial]. This is mitigated by using a FIFO queue for bucket allocation, ensuring that reused buckets always point to memory regions cleared the longest ago [S1, unofficial].
* **Kernel Scheduling:** Successive kernels launched via indirect draw calls may be scheduled simultaneously on the GPU, meaning read/write ordering is not guaranteed [S3, unofficial]. Memory barriers (`glMemoryBarrier()`) are required to enforce dependency between kernels [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import collections

# Simulated API constants
GL_MAP_WRITE_BIT = 0x00001
GL_MAP_PERSISTENT_BIT = 0x00040
GL_MAP_COHERENT_BIT = 0x00080

class Vertex:
    def __init__(self, pos, norm, col):
        self.pos = list(pos)      # [x, y, z]
        self.norm = list(norm)    # [x, y, z]
        self.col = list(col) + [1.0] # [r, g, b, a]

def init_vertex_pool(K, N):
    """
    K: Number of vertices per bucket
    N: Number of maximum buckets
    Returns: vbo_array, start_ptr, free_queue
    """
    # 1. Allocate fixed-size buffer of N buckets, each holding K vertices
    vbo_array = [None] * (N * K)
    
    # 2. Map buffer persistently to obtain CPU-accessible pointer
    start_ptr = vbo_array
    
    # 3. Initialize FIFO queue with pointers to each bucket
    free_queue = collections.deque()
    for i in range(N):
        bucket_start = start_ptr[i * K : (i + 1) * K]
        free_queue.appendleft(bucket_start)
        
    return vbo_array, start_ptr, free_queue

def setup_indirect_args(indirect_args_buffer, vertex_count_mult, instance_count_mult, start_v, start_i):
    """
    indirect_args_buffer: list of uints representing the indirect argument buffer
    """
    # Multiply first element by vertex count multiplier
    indirect_args_buffer[0] *= vertex_count_mult
    # Multiply second element by instance count multiplier
    indirect_args_buffer[1] *= instance_count_mult
    # Set third element to start vertex
    indirect_args_buffer[2] = start_v
    # Set fourth element to start instance
    indirect_args_buffer[3] = start_i
    # Set fifth element to 0
    indirect_args_buffer[4] = 0

def execute_indirect_draw(vao, indirect_buffer, daic_count):
    # Bind VAO and indirect buffer
    # GPU reads DAIC structs and issues draw commands
    pass

def launch_kernel_indirect(kernel_params_buffer):
    # Vertex shader uses gl_VertexID for thread identification
    # Zero input vertex attributes
    pass
```

## Subtopics

### Synchronization-Free Compute-Like Kernel Launch Using Draw Indirect
A technique to launch GPU kernels with specific thread counts without CPU synchronization, using indirect draw calls triggered by a vertex shader with zero input vertex attributes [S3, unofficial]. It identifies threads using `gl_VertexID` and updates launch parameters via lightweight kernel launches writing to global memory pointers [S3, unofficial]. Unlike CUDA or OpenCL, this allows zero CPU synchronization for GPU-driven pipelines, though it requires explicit memory barriers to handle dependencies between successive kernels [S3, unofficial].

## Operating characteristics
* **Time Complexity:** Reduces CPU-side draw call overhead from $O(N)$ (where $N$ is the number of chunks/meshes) to $O(1)$ per batch, as the GPU processes the indirect buffer internally [S1, unofficial].
* **Memory Complexity:** Requires a fixed-size pool of $N \times K$ vertices plus an indirect argument buffer of size proportional to the number of batches [S1, unofficial].
* **Performance:** Performs better than regular chunk meshing in terms of garbage collection, getting data to the GPU, and CPU-based occlusion queries [S1, unofficial].
* **Strengths:** Reduces driver overhead from frequent state changes and draw calls; avoids resizing and re-uploading entire buffers when updating sub-regions; simplifies memory management via fixed-size buckets [S1, unofficial].
* **Limitations:** Requires careful management of buffer synchronization to avoid double-buffering issues; limited by the fixed size of the vertex pool ($N$ buckets) [S1, unofficial].
* **When to Use:** Procedural voxel world visualization and meshing systems where many small sub-meshes need to be rendered efficiently [S1, unofficial].
* **When Not to Use:** Not given in the sources.

## Background
The Vertex Pool Rendering technique was described as a solution to the trade-off between simplicity of mesh memory management and driver overhead in voxel engines [S1, unofficial]. It combines persistently mapped VBOs, fixed-size vertex buckets, and `glMultiDrawElementsIndirect` to optimize procedural meshing [S1, unofficial]. The Synchronization-Free Compute-Like Kernel Launch using draw indirect was proposed in the context of OpenGL sparse voxelization to enable GPU-driven pipelines without CPU stalls, highlighting the unique capabilities of OpenGL indirect commands compared to CUDA/OpenCL [S3, unofficial].

## Sources
[S1] High Performance Voxel Engine (2021), https://nickmcd.me/2021/04/04/high-performance-voxel-engine/, fetched 2026-10-26 (unofficial)
[S2] 2JacT/Marching-Cubes-Terrain, https://github.com/2JacT/Marching-Cubes-Terrain, fetched 2026-10-27 (unofficial)
[S3] PDF K14190_text - Icare3D, https://icare3d.org/research/OpenGLInsights-SparseVoxelization.pdf, fetched 2026-10-29 (unofficial)
