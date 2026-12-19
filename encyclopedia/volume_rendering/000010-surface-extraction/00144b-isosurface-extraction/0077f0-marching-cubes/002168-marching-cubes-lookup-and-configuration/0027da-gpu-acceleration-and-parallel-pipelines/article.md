# GPU Acceleration and Parallel Pipelines
## Overview
GPU Acceleration and Parallel Pipelines refers to the class of algorithms that extract isosurfaces from volumetric scalar fields by mapping the voxel-wise operations of Marching Cubes onto parallel compute units (GPUs) [G]. It solves the performance bottleneck of sequential CPU-based extraction, enabling real-time rendering of high-resolution volumes [G]. What sets this family apart from its siblings, such as [Marching Cubes 2](1393-marching-cubes-2.md) and [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md), is the use of parallel compute shaders or fragment shaders to process voxels simultaneously, often utilizing precomputed lookup tables for topology and specialized buffering strategies to handle variable output sizes [S1, unofficial][S2, unofficial].

## Shared principles
The family relies on two precomputed data structures derived from the 256 possible binary configurations of a voxel's eight corner signs relative to an isovalue [G].

1.  **Edge Intersection Table (`edgeTable`)**: An array of 256 integers (or shorts). Each entry is a 12-bit bitmask. Bit $k$ ($0 \le k \le 11$) is set to 1 if the isosurface intersects the $k$-th edge of the cube, and 0 otherwise [G]. The standard edge numbering convention is:
    *   Bottom face ($z=0$): $e_0=(0,1), e_1=(1,2), e_2=(2,3), e_3=(3,0)$ [G]
    *   Top face ($z=1$): $e_4=(4,5), e_5=(5,6), e_6=(6,7), e_7=(7,4)$ [G]
    *   Vertical edges: $e_8=(0,4), e_9=(1,5), e_{10}=(2,6), e_{11}=(3,7)$ [G]

2.  **Triangle Connection Table (`triangleTable`)**: A 2D array of size $256 \times 16$ [G].
    *   Rows are indexed by the case index $C \in [0, 255]$ [G].
    *   Columns store integer indices. Indices $0–11$ refer to the 12 cube edges [G].
    *   Indices are grouped in triplets $(a, b, c)$ to form triangles [G].
    *   The sequence is terminated by the value `-1` [G].
    *   The maximum number of triangles per voxel is 5, requiring 15 indices plus 1 terminator [G].

**Case Index Calculation**: For each voxel, the 8-bit case index $C$ is determined by the scalar field values $V$ at the 8 vertices $v_i$ ($i=0..7$) [G]. If $V(v_i) < I$ (or $> I$, depending on convention), bit $i$ of $C$ is set to 1; otherwise 0 [G]. The bit assignment must strictly match the vertex ordering assumed by the LUT generation [G].

**Ambiguity**: Cases 46, 47, 98, 99, 210, 213, 214, 215 contain saddle points where the topology is ambiguous (the isosurface passes through the cube center) [G]. The standard LUT uses a fixed triangulation for these, which can cause cracks or holes if adjacent voxels resolve the ambiguity differently [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard Marching Cubes lookup tables [G]
# edge_table: 256 integers, 12-bit bitmask
# triangle_table: 256x16 array, -1 terminated triplets of edge indices
edge_table = [0] * 256
triangle_table = [[-1] * 16 for _ in range(256)]

def compute_case_index(values, isovalue):
    case_index = 0
    for i in range(8):
        if values[i] < isovalue:
            case_index |= (1 << i)
    return case_index

def extract_triangles(case_index, triangle_table, edge_intersections):
    triangles = []
    tri_indices = triangle_table[case_index]
    for i in range(0, 16, 3):
        if tri_indices[i] == -1:
            break
        e1 = tri_indices[i]
        e2 = tri_indices[i+1]
        e3 = tri_indices[i+2]
        p1 = edge_intersections[e1]
        p2 = edge_intersections[e2]
        p3 = edge_intersections[e3]
        triangles.append((p1, p2, p3))
    return triangles
```

## Subtopics

### [GPU Marching Cubes with Histogram Pyramid](2317-gpu-marching-cubes-with-histogram-pyramid.md)
Extracts isosurfaces on the GPU by replacing sorting or atomic-compaction steps with a Histogram Pyramid (HP) to count triangles per voxel, enabling direct output index computation without intermediate sorting. Choose this when targeting OpenCL/OpenGL interop pipelines or when avoiding global memory contention is critical.

### [CPU Immediate Mode Marching Cubes](2463-cpu-immediate-mode-marching-cubes.md)
Computes the 3D scalar field and generates mesh geometry sequentially on the CPU, rendering directly to the GPU via immediate mode draw calls without persistent mesh buffers. Choose this for reference implementations, correctness verification, or low-resolution scenarios where CPU bottlenecks are acceptable.

### [Capacity-safe slab-based Marching Cubes](4595-capacity-safe-slab-based-marching-cubes.md)
Partitions the z-axis into slabs and uses a two-pass counting/exact allocation strategy to prevent slab-boundary omissions and output-buffer overflow. Choose this when extracting large scalar grids where topological discontinuities and holes must be resolved via boundary-consistent slab processing.

### [Capacity-Safe Marching Cubes Pipeline](4596-capacity-safe-marching-cubes-pipeline.md)
Prevents buffer overflow by determining the exact vertex count before geometry generation using a two-pass count/offset approach. Choose this when fixed-capacity single-pass buffers fail at high resolutions (e.g., $512^3$) and exact memory allocation is required.

### [GPU Marching Cubes (Compute Shader)](4687-gpu-marching-cubes-compute-shader.md)
Extracts an isosurface using a compute shader, outputting geometry directly to an append buffer for indirect drawing. Choose this when working within frameworks like Unity that support DX11 compute shaders and indirect draw calls.

### GPU Scalar Field Generation (Tiled Texture)
- [S1, unofficial] Computes the scalar field values on the GPU using a fragment shader over a full-screen quad, outputting to a tiled 2D texture.
- [S1, unofficial] Determine tiling based on gridSize: 16->4x4, 32->8x4, 64->8x8, 128->8x16.
- [S1, unofficial] Calculate texWidth = tilesX * gridSize, texHeight = tilesY * gridSize.
- [S1, unofficial] Create R32F texture with CLAMP_TO_EDGE wrapping and NEAREST filtering.
- [S1, unofficial] Pass blob parameters as Float32Array of size numBlobs * 4. Compute blob params on CPU: pos.x = sin(i + 1.26 * time * (1.03 + 0.5*cos(0.21*i))) * 0.27 + 0.5, pos.y = abs(cos(i + 1.12 * time * cos(1.22 + 0.1424*i))) * 0.77, pos.z = cos(i + 1.32 * time * 0.1*sin((0.92 + 0.53 * i))) * 0.27 + 0.5, strength = 1.2 / ((sqrt(numBlobs)- 1) / 4 + 1).
- [S1, unofficial] tilesX, tilesY: number of tiles in X and Y directions, determined by gridSize.
- [S1, unofficial] texWidth, texHeight: dimensions of the tiled texture.

### Incremental Chunk Re-meshing
- [S2, unofficial] A technique to keep deformation fast and seamless by only re-meshing chunks affected by edits, rather than the entire world.
- [S2, unofficial] Divide the world into chunks.
- [S2, unofficial] When a dig or build operation modifies the density field, mark only the affected chunks as 'dirty'.
- [S2, unofficial] In the `LateUpdate` phase of the frame, iterate through dirty chunks and re-mesh them using Marching Cubes.

### Adaptive Hull Subdivision for Linearization Error
- [S3] Approximate the error $E_T$ for a given triangle $T$ via numerical integration over its surface.
- [S3] Subdivide $T$ based on the magnitude of $E_T$ to ensure error stays below a given threshold. This is done via hardware tessellation when rendering the hull mesh.
- [S3] The linearization error at a point $p$ on the deformed surface is $E(p) = \| \mathbf{p} - D(\widetilde{D^{-1}}(\mathbf{p})) \|$, where $\widetilde{D^{-1}}$ is the approximate inverse from the hull.
- [S3] The error over the surface of a deformed space triangle $T$ is the integral of $E(p)$ over $T$: $E_T = \int_T E(\mathbf{p}) \, d\mathbf{p}$.
- [S3] Increasing grid resolution in Marching Cubes to reduce triangle size scales poorly (8x more cells for double resolution) and requires regenerating the hull every frame.
- [S3] Unlike methods that linearize deformation over volumetric space, this method only linearizes on a 2D manifold (the hull surface), allowing easier quantification of error.

### Python Marching Cubes Wrapper
- [S4, unofficial] Determine bounds: if `scale` is None, use `[0,0,0]` to grid shape; else use `scale_to_bound(scale)`.
- [S4, unofficial] If CPU mode or no CUDA: import `mcubes`, convert tensor to numpy, call `mcubes.marching_cubes(density_grid, thresh)`, then transform vertices: `vertices = vertices / scale + offset` where `scale = (upper - lower) / grid_shape`.
- [S4, unofficial] If GPU mode: convert numpy to CUDA float32 tensor, check dimensions >= 2, call C++ extension `_C.marching_cubes(density_grid, thresh, lower, upper)`.
- [S4, unofficial] If CPU mode: call `mcubes.marching_cubes_func(lower, upper, num_x, num_y, num_z, func, thresh)`.
- [S4, unofficial] If GPU mode: generate sample grid using `torch.meshgrid` with `indexing="ij"`, stack to `[num_x, num_y, num_z, 3]`, then call C++ extension `_C.marching_cubes_func(sample_points, thresh, lower, upper, func)`.

## Background
The transition from CPU to GPU for Marching Cubes began with implementations using fragment shaders to compute scalar field values and extract geometry in parallel [S1, unofficial]. Early GPU implementations often allocated fixed-size buffers based on the maximum possible triangles per voxel to simplify memory management [S1, unofficial]. Subsequent developments introduced Histogram Pyramids for contention-free compaction [GPU Marching Cubes with Histogram Pyramid](2317-gpu-marching-cubes-with-histogram-pyramid.md), and slab-based or prefix-sum approaches for capacity-safe allocation [Capacity-safe slab-based Marching Cubes](4595-capacity-safe-slab-based-marching-cubes.md) and [Capacity-Safe Marching Cubes Pipeline](4596-capacity-safe-marching-cubes-pipeline.md). These methods are now standard in real-time volumetric rendering, voxel terrain engines, and scientific visualization [G].

## Sources
[S1] 3merillon/WebGL2-GPU-Marching-Cubes, https://github.com/3merillon/WebGL2-GPU-Marching-Cubes, fetched 2026-10-28 (unofficial)
[S2] Rabidus4k/UnityVoxelTerrain, https://github.com/Rabidus4k/UnityVoxelTerrain, fetched 2026-10-28 (unofficial)
[S3] Non-linear sphere tracing for rendering deformed signed distance fields, https://doi.org/10.1145/3355089.3356502, fetched 2026-10-29
[S4] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
