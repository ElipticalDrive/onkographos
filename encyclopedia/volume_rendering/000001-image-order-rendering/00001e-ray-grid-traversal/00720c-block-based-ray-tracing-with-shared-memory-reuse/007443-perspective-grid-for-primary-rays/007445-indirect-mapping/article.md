# Indirect Mapping


## Overview
Indirect mapping is a thread-to-data mapping strategy used in GPU-based ray tracing to balance spatial coherence with SIMD (Single Instruction, Multiple Data) utilization [S1]. It addresses the conflict between sorting geometry into small tiles for efficient culling and the need for large thread blocks to saturate GPU hardware [S1]. Unlike standard direct mapping where thread indices align strictly with sorting tiles, indirect mapping decouples the sorting granularity from the ray-tracing granularity, allowing a larger number of threads to process a coarser area while maintaining coherence within sub-tiles [S1].

## How it works
**Inputs:**
- Triangle mesh data.
- Image dimensions (width $W$, height $H$) [G].
- Sorting tile dimensions ($kN \times kN$ pixels) [S1].
- Ray-tracing tile dimensions ($N \times N$ pixels) [S1].

**Outputs:**
- Rendered image with reduced triangle intersection overhead [S1].

**Data Structures:**
- **Sorting Tiles:** The image is divided into $kN \times kN$ pixel tiles in image space, and triangles are sorted into these tiles [S1].
- **Ray-Tracing Tiles:** The image is divided into $N \times N$ pixel tiles, where each ray-tracing tile contains a $k \times k$ group of sorting tiles [S1].
- **Shared Memory:** Partitioned equally among the $k \times k$ sorting tiles within a ray-tracing tile [S1].

**Parameters:**
- $k$: The factor by which sorting tiles are finer than ray-tracing tiles. A $2 \times 2$ configuration ($k=2$) provides the best results on current GPU hardware [S1].
- $N$: Base dimension of the ray-tracing tile [S1].

**Steps:**
1. Sort all triangles into $kN \times kN$ sorting tiles in image space [S1].
2. Divide the image into $N \times N$ ray-tracing tiles, such that a $k \times k$ group of sorting tiles fits into each ray-tracing tile [S1].
3. Launch a work group for each ray-tracing tile, using a larger number of threads than the sorting tile count to balance coherence and SIMD utilization [S1].
4. Partition the work group's shared memory equally among the $k \times k$ sorting tiles [S1].
5. Load triangles from each sorting tile into its corresponding region of shared memory [S1].
6. Threads within the work group trace rays corresponding to the pixels in the $N \times N$ ray-tracing tile [S1].
7. For each ray, intersect it with triangles loaded in shared memory, accessing the specific partition corresponding to the sorting tile that contains the relevant geometry [S1].
8. Accumulate intersection results and write the final color to the output image [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_tracing_tile_kernel(tile_x, tile_y, k, N, sorting_tiles):
    # Shared memory partitioned into k*k blocks for sorting tiles
    shared_mem = [[[] for _ in range(k)] for _ in range(k)]
    
    # Load triangles for each sorting tile into shared memory
    for st_x in range(k):
        for st_y in range(k):
            global_st_x = tile_x * k + st_x
            global_st_y = tile_y * k + st_y
            shared_mem[st_x][st_y] = sorting_tiles[global_st_x][global_st_y].triangles
            
    # Thread indices map to pixels in the N*N tile (runtime-provided)
    pixel_x = thread_x + tile_x * N
    pixel_y = thread_y + tile_y * N
    
    # Generate ray for this pixel [G]
    ray = generate_ray(pixel_x, pixel_y)
    
    # Determine which sorting tile this pixel falls into
    local_st_x = (pixel_x % (k * N)) // N
    local_st_y = (pixel_y % (k * N)) // N
    
    closest_hit = None
    min_t = float('inf')
    
    # Iterate over the k*k sorting tiles in shared memory
    for st_x in range(k):
        for st_y in range(k):
            tri_list = shared_mem[st_x][st_y]
            for tri in tri_list:
                t = intersect(ray, tri)  # Standard ray-triangle intersection [G]
                if t is not None and t < min_t:
                    min_t = t
                    closest_hit = tri
                    
    return closest_hit
```

**Edge Cases and Pitfalls:**
- **Shared Memory Limits:** The number of triangles loaded into shared memory must fit within the available shared memory per work group [S1].
- **SIMD Utilization:** Computing resources may be wasted if the number of threads used is below the SIMD width [S1].
- **Precision:** Standard ray-triangle intersection precision issues apply [G].

## Subtopics

### View-coherent Remapping
A technique to resolve uncoalesced memory access in subpixel-level rasterization by reordering GPU thread assignment to subpixels based on viewpoint indices [S2]. It ensures that warp threads process subpixels from the same or nearby viewpoints, restoring viewpoint monotonicity and enabling coalesced memory access [S2]. It is chosen when rendering light field displays or multi-view images where subpixel-level rasterization causes memory access inefficiencies due to scattered viewpoint indices [S2]. It differs from standard indirect mapping by operating on subpixel coordinates and viewpoint indices rather than triangle tiles and primary rays [S2]. The method precomputes a lookup table $\Psi$ once by linearizing subpixel coordinates $x$ in row-major order, sorting them by their viewpoint indices $V[x]$, and storing reordered indices in $\Psi$ [S2]. During rasterization, each thread accesses subpixels through this table, and the final subpixel intensity is accumulated as $\mathbf{C}(\hat{\mathbf{x}}) = \sum_{i \in \mathcal{N}} c_{i,k}^{(u)} \alpha_i \prod_{p=1}^{i-1} (1 - \alpha_p)$, where $\mathcal{N}$ is the ordered set of Gaussians in the list, $o_i$ is learned opacity, $\boldsymbol{\mu}_{i,j}^{2D}$ is the mean using viewpoint index $u$, and $\Sigma^{2D}$ is the covariance using cluster ID $k$ [S2]. The alpha value is computed as $\alpha_i = o_i \cdot \exp \left( -\frac{1}{2} (\hat{\mathbf{x}} - \boldsymbol{\mu}_{i,j}^{2D})^\top \Sigma^{2D-1} (\hat{\mathbf{x}} - \boldsymbol{\mu}_{i,j}^{2D}) \right)$ [S2]. The process terminates when accumulated opacity saturates or the list is exhausted, and the resulting intensity is written directly to the light-field image $I_{LF}$ at the subpixel location [S2].

## Operating characteristics
- **Performance:** On the Happy Buddha benchmark, indirect mapping provided a 10-30 percent speedup [S1].
- **Efficiency:** The maximum number of triangles checked dropped by more than half due to the finer sorting [S1].
- **Hardware Suitability:** Best results are observed with a $2 \times 2$ sorting tile configuration on current GPU hardware [S1].
- **Complexity:** The method adds overhead for sorting triangles into finer tiles and managing shared memory partitions, but reduces the computational cost of ray-triangle intersections [S1].
- **Limitations:** Requires sufficient shared memory to hold triangles for multiple sorting tiles. Performance is sensitive to the SIMD width and the distribution of triangles across tiles [S1].

## Background
Indirect mapping was introduced in the context of raytracing dynamic scenes on the GPU [S1]. It was developed to address the trade-off between spatial coherence (achieved by sorting geometry into tiles) and hardware utilization (achieved by using large thread blocks) [S1]. The method is particularly relevant for GPU architectures where shared memory and SIMD units are critical performance factors [S1].

## Sources
[S1] Raytracing dynamic scenes on the GPU using grids, https://ieeexplore.ieee.org/abstract/document/5728799/, fetched 2026-10-25
[S2] CoherentRaster: Efficient 3D Gaussian Splatting for Light Field Displays, https://doi.org/10.1145/3799902.3811217, fetched 2026-11-08
