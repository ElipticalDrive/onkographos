# GPU Marching Cubes Terrain Pipeline with Indirect Rendering

Also called: GPU Marching Cubes with Indirect Rendering, Indirect Marching Cubes, Keijiro's GPU Marching Cubes (modified), Marching Cubes/MeshBuilderIndirect, TerrainMeshBuilderIndirect

## Overview
A GPU-accelerated pipeline that extracts an implicit terrain surface from voxel data using Marching Cubes, manages multiple LOD levels, and renders generated triangles via indirect draw calls to minimize CPU-GPU synchronization overhead [S1, unofficial]. Unlike the original CPU implementation or Keijiro's GPU version which read back to CPU, this method uses indirect rendering to keep the RenderThread time low (~1.5ms) and avoids CPU mesh copy, requiring custom physics/collision solutions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Voxel data buffer (scalar field), voxel resolution (`int3`), voxel size (`float`), chunk center in world space (`float3`), precomputed Marching Cubes triangle table (`ulong[256]`), and a list of `TerrainLod` structures defining resolution and radius for each LOD level [S1, unofficial].
*   **Outputs:** Triangle meshes rendered to screen via indirect draw calls; no CPU-side mesh data is generated [S1, unofficial].

**Data Structures:**
*   `TerrainLod`: Contains `LOD` (int), `VoxelResolution` (`int3`), and `chunkRadius` (int). LODs must be ordered highest-to-lowest resolution [S1, unofficial].
*   `VertexGPU`: Contains `float3 posWS`, `float3 nrmWS`, and `float2 uv` (32 bytes total) [S1, unofficial].
*   `Triangle`: Contains three `VertexGPU` structs (`v0`, `v1`, `v2`) (96 bytes total) [S1, unofficial].
*   `VertexBuffers`: An `AppendStructuredBuffer<Triangle>` for each LOD level. Size is calculated as `voxelRes.x * voxelRes.y * voxelRes.z * activeChunks` [S1, unofficial].
*   `IndirectArgBuffers`: A structured buffer of 5 `uint` values per LOD level. Index 0: total vertex count, Index 1: instance count, Index 2: start vertex, Index 3: start instance, Index 4: unused [S1, unofficial].
*   `triangleTable`: A `ComputeBuffer` of 256 `ulong` values, preloaded with the standard Marching Cubes edge configuration table [S1, unofficial].

**Parameters:**
*   `Isovalue`: `0.0f`. The scalar threshold for surface extraction [S1, unofficial].
*   `HalfVoxelOffset`: `voxelSize * -0.5f`. Applied to all three axes to center the voxel grid relative to the chunk origin [S1, unofficial].
*   `Shader Target`: Version 4.5 [S1, unofficial].

**Algorithm Steps:**
1.  **Buffer Allocation:** For each LOD level $i$, compute the active chunk count using a Manhattan distance flood fill (`ManhattanFloodFillCount3D`). For LOD 0, use the full count; for $i>0$, subtract the previous LOD's count. Allocate `VertexBuffers` and `IndirectArgBuffers` based on these counts [S1, unofficial].
2.  **Initialize Indirect Arguments:** Set `IndirectArgBuffers` to `{3, 1, 0, 0, 0}` (vertexCountPerInstance=3, instanceCount=1, startVertex=0, startInstance=0, unused=0) [S1, unofficial].
3.  **Dispatch Marching Cubes Compute Kernel:** Bind `Voxels` buffer, `TriangleTable`, and `g_Tris` (the `VertexBuffers` for the current LOD) to the compute shader. Set uniforms: `Dims` (voxel resolution), `Scale` (voxel size), `Isovalue` (0.0), `HalfVoxelOffset`, and `chunkCenter`. Dispatch the kernel with group counts $\lceil \text{res}/4 \rceil$ in each dimension, implying a 4x4x4 thread group [S1, unofficial]. The compute shader executes the Marching Cubes algorithm. For each voxel, it determines the cube index and uses `triangleTable` to identify edges. It generates triangles by appending `Triangle` structs to `g_Tris` [S1, unofficial].
4.  **Update Vertex Count:** Copy the triangle append counter from `VertexBuffers` to `indirectArgsBuffer` at byte offset 0. Dispatch a helper compute shader (`indirectArgumentSetter`) to multiply `args[0]` by 3 (vertices per triangle) and `args[1]` by 1 [S1, unofficial].
5.  **Enqueue Draw Call:** Create an `IndirectDrawCall` entry containing the `tris` buffer (the `VertexBuffers`), `args` buffer, terrain material, and an identity transform matrix. Register it with `GpuIndirectDrawRegistry.Add()` [S1, unofficial].
6.  **Reset Append Counter:** After enqueueing, call `vertexBuffer.SetCounterValue(0)` to clear the triangle append buffer for the next frame [S1, unofficial].

**Vertex Shader Logic:**
1.  Fetch the corner vertex: if corner index is 0, return `t.v0`; if 1, return `t.v1`; else return `t.v2` [S1, unofficial].
2.  Transform the world-space position to clip space using `TransformWorldToHClip(o.posWS)` [S1, unofficial].

**Fragment Shader Logic:**
1.  Normalize the normal vector `N`. If $\text{dot}(N, V) < 0$ (where $V$ is the view direction), flip `N` to ensure it points towards the camera [S1, unofficial].
2.  Calculate Lambertian lighting using a fixed light direction `float3(1,1,0)`. Return a value interpolated between 0.25 and 1.0 based on the dot product [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class float3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return float3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return float3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return float3(self.x*s, self.y*s, self.z*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def normalize(self):
        l = math.sqrt(self.dot(self))
        return float3(self.x/l, self.y/l, self.z/l) if l > 1e-6 else float3(0,0,0)

class VertexGPU:
    def __init__(self, pos_ws, nrm_ws, uv):
        self.pos_ws = pos_ws
        self.nrm_ws = nrm_ws
        self.uv = uv

class Triangle:
    def __init__(self, v0, v1, v2):
        self.v0, self.v1, self.v2 = v0, v1, v2

class TerrainLod:
    def __init__(self, lod, voxel_res, chunk_radius):
        self.lod = lod
        self.voxel_res = voxel_res
        self.chunk_radius = chunk_radius

class AppendStructuredBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = []
        self.counter = 0
    def append(self, tri):
        if self.counter < self.capacity:
            self.data.append(tri)
            self.counter += 1
    def set_counter_value(self, val): self.counter = val
    def get_counter_value(self): return self.counter

class ComputeBuffer:
    def __init__(self, size): self.size = size; self.data = [0] * size
    def set_data(self, vals):
        for i, v in enumerate(vals):
            if i < self.size: self.data[i] = v
    def get_data(self, idx): return self.data[idx]

class GpuIndirectDrawRegistry:
    _registry = []
    @staticmethod
    def add(entry): GpuIndirectDrawRegistry._registry.append(entry)
    @staticmethod
    def remove(entry): GpuIndirectDrawRegistry._registry.remove(entry)

def compute_active_chunk_count(lod, prev_lods):
    # Simulates ManhattanFloodFillCount3D logic
    return 1

def transform_world_to_hclip(pos_ws):
    # Applies view-projection matrix; simplified here
    return pos_ws

def get_view_direction():
    return float3(0, 0, 1)

def identity_matrix():
    return "IDENTITY"

def marching_cubes_kernel(voxel_buffer, vertex_buffer, triangle_table, dims, scale, isovalue, half_voxel_offset, chunk_center):
    # Thread group is 4x4x4. Each thread processes one voxel.
    for gx in range(math.ceil(dims[0] / 4)):
        for gy in range(math.ceil(dims[1] / 4)):
            for gz in range(math.ceil(dims[2] / 4)):
                for tx in range(4):
                    for ty in range(4):
                        for tz in range(4):
                            ix = gx * 4 + tx
                            iy = gy * 4 + ty
                            iz = gz * 4 + tz
                            
                            if ix >= dims[0] or iy >= dims[1] or iz >= dims[2]:
                                continue
                            
                            corners = []
                            for dx in range(2):
                                for dy in range(2):
                                    for dz in range(2):
                                        cx, cy, cz = ix + dx, iy + dy, iz + dz
                                        if 0 <= cx < dims[0] and 0 <= cy < dims[1] and 0 <= cz < dims[2]:
                                            corners.append(voxel_buffer[cx][cy][cz])
                                        else:
                                            corners.append(0.0)
                            
                            cube_index = 0
                            for i, val in enumerate(corners):
                                if val < isovalue:
                                    cube_index |= (1 << i)
                            
                            if cube_index == 0 or cube_index == 255:
                                continue
                            
                            # Sources do not provide the Marching Cubes edge interpolation math; standard MC algorithm applies here.
                            # Interpolate edge positions: pos = chunk_center + (voxel_pos + half_voxel_offset) * scale
                            # Compute normals and append Triangle structs to vertex_buffer.
                            pass

def main_pipeline():
    lods = [TerrainLod(0, (128, 128, 128), 10)] 
    vertex_buffers = []
    indirect_arg_buffers = []
    
    for i, lod in enumerate(lods):
        active_chunks = compute_active_chunk_count(lod, lods[:i])
        voxel_res = lod.voxel_res
        
        assert voxel_res[0] % 2 == 1 and voxel_res[1] % 2 == 1 and voxel_res[2] % 2 == 1
        assert voxel_res[0] == voxel_res[1] == voxel_res[2]
        
        buffer_size = voxel_res[0] * voxel_res[1] * voxel_res[2] * active_chunks
        vb = AppendStructuredBuffer(buffer_size)
        vertex_buffers.append(vb)
        
        iab = ComputeBuffer(5)
        iab.set_data([3, 1, 0, 0, 0])
        indirect_arg_buffers.append(iab)
        
    for i, lod in enumerate(lods):
        iab = indirect_arg_buffers[i]
        vb = vertex_buffers[i]
        
        triangle_count = vb.get_counter_value()
        iab.set_data([3 * triangle_count, 1, 0, 0, 0])
        
        entry = {"tris": vb, "args": iab, "material": "terrain_mat", "trs": identity_matrix()}
        GpuIndirectDrawRegistry.add(entry)
        
        vb.set_counter_value(0)
```

## Subtopics

### [Marching Cubes Chunk Generation Pipeline](3925-marching-cubes-chunk-generation-pipeline.md)
A procedural terrain generation pipeline that divides a 3D volume into overlapping chunks, populates them with noise-derived node values, and prepares chunk meshes for Marching Cubes surface extraction. It produces smoother terrain than block-based voxel worlds by converting voxel density values into triangle meshes. It differs from its parent [GPU Marching Cubes Terrain Pipeline with Indirect Rendering](3803-gpu-marching-cubes-terrain-pipeline-with-indirect-rendering.md) by focusing on the CPU-side data preparation, noise generation, and chunk matrix management required before GPU-based extraction can occur.

## Operating characteristics
*   **Time Complexity:** The rendering overhead is low, with RenderThread time reported at ~1.5ms [S1, unofficial]. The compute complexity is proportional to the number of voxels processed per chunk [S1, unofficial].
*   **Memory Complexity:** Memory scales linearly with voxel volume and active chunks per LOD: $O(\text{VoxelResolution.x} \times \text{VoxelResolution.y} \times \text{VoxelResolution.z} \times \text{activeChunks})$ [S1, unofficial]. Each triangle consumes 96 bytes in the append buffer [S1, unofficial].
*   **Strengths:** Avoids CPU-GPU synchronization stalls by keeping mesh generation and rendering on the GPU. Enables efficient LOD management.
*   **Limitations:** Requires custom physics/collision solutions since the mesh is not available on the CPU [S1, unofficial]. Voxel resolution must be odd, and chunk dimensions must be cube-like (x == y == z), otherwise validation errors occur [S1, unofficial].
*   **When to use:** Real-time terrain rendering in Unity where CPU overhead is a bottleneck and custom collision is acceptable [S1, unofficial].
*   **When not to use:** When CPU-side mesh data is required for physics or collision detection [S1, unofficial].

## Background
This method is implemented in Unity terrain rendering pipelines using ComputeShader for surface extraction and GpuIndirectDrawRegistry for batched rendering [S1, unofficial]. It is a modification of Keijiro's GPU Marching Cubes, adapted to use indirect rendering to bypass CPU readback [S1, unofficial].

## Sources
[S1] 2JacT/Marching-Cubes-Terrain, https://github.com/2JacT/Marching-Cubes-Terrain, fetched 2026-10-27 (unofficial)
