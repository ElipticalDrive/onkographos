# Brick-based Volume Rendering with Overlap and LRU Swapping

Also called: Object Space Partitioning with Uniform Texture Bricks, Texture Bricking, Uniform texture bricks

## Overview
This method manages volumetric data larger than GPU memory by dividing the volume into smaller 3D texture bricks, rendering them individually, and composing the final image [S1, unofficial]. It sets itself apart from traditional bricking by using considerably smaller bricks combined with a Least Recently Used (LRU) swapping policy and void detection to alleviate bus bottlenecks [S1, unofficial]. Unlike [Dynamic Rebricking](2823-dynamic-rebricking.md) which adapts brick structure to data, this method uses uniform bricks [S2].

## How it works
**Inputs:** A volumetric dataset $V$ of dimensions $D_x \times D_y \times D_z$, a transfer function $T$, and a camera/view volume.
**Outputs:** A 2D rendered image.
**Data Structures:**
*   **Brick:** A 3D texture object of size $(b+2n) \times (b+2n) \times (b+2n)$ voxels (core size $b \times b \times b$ plus overlap padding $n$ on each side).
*   **Main Memory Buffer:** Stores the full volume data $V$.
*   **Texture Memory Pool:** Holds resident bricks.
*   **LRU List:** Tracks the usage order of resident bricks to determine eviction candidates.

**Parameters:**
*   $b$: Brick dimension in voxels (cubic bricks assumed). Sources recommend choosing $b$ considerably smaller than the maximum possible size to increase the probability of void bricks [S1, unofficial].
*   $n$: Overlap size in voxels.
    *   $n=0$ for nearest neighbor interpolation [S1, unofficial].
    *   $n=1$ for trilinear interpolation [S1, unofficial].
    *   $n=2$ for pre-integrated rendering or on-the-fly gradient calculation with trilinear interpolation [S1, unofficial].
*   $P$: Power-of-2 padding requirement for GPU hardware [S1, unofficial].

**Steps:**

1.  **Partitioning:** Split the volume data $V$ into uniform texture bricks [S2]. If $D_x, D_y, D_z$ do not divide evenly by $b$, add an additional layer of partially empty bricks in each direction or use smaller "rest-bricks" to cover the remaining volume [S1, unofficial].
2.  **Overlap Handling:** To ensure continuous tri-linear interpolation across brick boundaries, replicate boundary voxels into adjacent bricks [S2]. Specifically, duplicate a shell of voxels of thickness $n$ at each brick boundary [S1, unofficial]. This prevents artifacts such as black strips when the view vector is parallel to the cut plane [S1, unofficial].
3.  **Texture Upload:** Load bricks into video memory as 3D textures [S1, unofficial]. If the GPU requires power-of-2 dimensions, pad the bricks or adjust dimensions to satisfy this constraint [S1, unofficial].
4.  **Rendering Loop (Per Frame):**
    a.  **Visibility Check:** Determine which bricks intersect the current view volume or proxy geometry.
    b.  **LRU Swap:** If the requested brick is not resident in texture memory, load it from main memory. Replace a resident texture using the LRU policy (evict the least recently used brick) [S1, unofficial].
    c.  **Void Detection:** Apply the transfer function to the loaded brick. If the brick is completely void (no non-zero opacity), skip drawing it [S1, unofficial]. Void bricks, once swapped out, are never reloaded, reducing bus traffic [S1, unofficial].
    d.  **Raycasting:** Process each brick as a separate volume. Draw the front faces of the proxy geometry of each brick in depth-sorted order [S2].
    e.  **Compositing:** Compute the final image by alpha-blending the resulting fragments from all bricks [S2]. Clamp outbound rays to prevent sampling errors at brick borders [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume_data, view_origin, view_direction, step_size, brick_size_b, overlap_n, max_texture_memory_capacity):
    vol_dims = volume_data.shape
    grid_x = (vol_dims[0] + brick_size_b - 1) // brick_size_b
    grid_y = (vol_dims[1] + brick_size_b - 1) // brick_size_b
    grid_z = (vol_dims[2] + brick_size_b - 1) // brick_size_b
    
    # 1. Partitioning and Overlap Setup
    bricks = []
    for z in range(grid_z):
        for y in range(grid_y):
            for x in range(grid_x):
                x_start, y_start, z_start = x * brick_size_b, y * brick_size_b, z * brick_size_b
                x_end, y_end, z_end = min(x_start + brick_size_b, vol_dims[0]), min(y_start + brick_size_b, vol_dims[1]), min(z_start + brick_size_b, vol_dims[2])
                core = volume_data[x_start:x_end, y_start:y_end, z_start:z_end]
                padded = pad_with_overlap(core, overlap_n)
                bricks.append({'id': (x, y, z), 'data': padded, 'offset': (x_start, y_start, z_start)})
                
    # 2. Texture Memory Management
    texture_memory = {}
    lru_list = []
    
    # 3. Raycasting Loop
    image = []
    for py in range(100):
        for px in range(100):
            ray_o = view_origin
            ray_d = view_direction
            alpha_acc = 0.0
            color_acc = [0.0, 0.0, 0.0, 0.0]
            t = 0.0
            
            while t < 1.0:
                vx, vy, vz = int(ray_o[0] + ray_d[0]*t), int(ray_o[1] + ray_d[1]*t), int(ray_o[2] + ray_d[2]*t)
                bx, by, bz = vx // brick_size_b, vy // brick_size_b, vz // brick_size_b
                
                if 0 <= bx < grid_x and 0 <= by < grid_y and 0 <= bz < grid_z:
                    bid = (bx, by, bz)
                    if bid not in texture_memory:
                        if len(texture_memory) >= max_texture_memory_capacity:
                            evict_id = lru_list.pop(0)
                            del texture_memory[evict_id]
                        texture_memory[bid] = bricks[bid]['data']
                        lru_list.append(bid)
                        
                    brick_data = texture_memory[bid]
                    # Void detection
                    if not any(brick_data):
                        t += step_size
                        continue
                        
                    local_x = (vx - bricks[bid]['offset'][0]) + overlap_n
                    local_y = (vy - bricks[bid]['offset'][1]) + overlap_n
                    local_z = (vz - bricks[bid]['offset'][2]) + overlap_n
                    local_x = max(0, min(local_x, len(brick_data)-1))
                    local_y = max(0, min(local_y, len(brick_data[0])-1))
                    local_z = max(0, min(local_z, len(brick_data[0][0])-1))
                    
                    val = brick_data[local_z][local_y][local_x]
                    opacity = val
                    color = [val, val*0.5, val*0.2, 1.0]
                    
                    alpha_acc += (1.0 - alpha_acc) * opacity
                    color_acc = [color_acc[i] + (1.0 - alpha_acc) * color[i] for i in range(4)]
                    if alpha_acc >= 0.99: break
                t += step_size
            image.append(color_acc)
    return image

def pad_with_overlap(core_data, n):
    padded = []
    for i in range(len(core_data)):
        row = []
        for j in range(len(core_data[0])):
            row.append(core_data[i][j])
        padded.append(row)
    return padded
```

**Formulas:**
*   **Memory Overhead:** The memory overhead percentage due to overlap is approximately:
    $$ \text{Overhead} \approx \frac{3 \cdot n}{b} \cdot 100\% $$
    where $b$ is the brick dimension in voxels (assuming cubic bricks $b \times b \times b$) and $n$ is the overlap size in voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Power-of-2 Constraints:** Many graphics cards require 3D texture sizes to be a power of 2 in every direction. Non-power-of-2 dimensions must be handled via padding or rest-bricks [S1, unofficial].
*   **Interpolation Artifacts:** If boundary replication is not used and the view vector is parallel to the cut plane, a black strip appears at each cut boundary in the composited image [S1, unofficial].
*   **Bus Bottleneck:** Traditional bricking loads large bricks sequentially, transferring the entire volume over the bus per frame. Using smaller bricks with LRU swapping and void detection alleviates this [S1, unofficial].

## Subtopics

### [Bricking with Boundary Voxel Duplication](4198-bricking-with-boundary-voxel-duplication.md)
Bricking with Boundary Voxel Duplication solves artifacts caused by hardware texture interpolation at the boundaries of subdivided volume bricks. When a volume is split into independent 3D texture tiles, standard trilinear filtering fails to access neighboring voxels across tile edges, resulting in incorrect sample values. This method duplicates a plane of voxels at each brick boundary to ensure that texture units have sufficient data for consistent interpolation. If the view vector is parallel to the cut plane and boundary replication is not used, a black strip appears at each cut boundary in the composited image.

### [Level-wise Texture Merging](5274-level-wise-texture-merging.md)
Level-wise texture merging minimizes texture memory overhead in hierarchical volume rendering by merging the texture data of adjacent bricks into single, larger texture maps. It creates an octree-like hierarchy where the number of bricks sharing a single texture map is multiplied by a factor of 8 on each consecutive level. This method reduces the number of distinct texture objects required for coarse levels of detail compared to assigning individual textures to every brick.

### [Wang Cubes for Volume Rendering](6980-wang-cubes-for-volume-rendering.md)
Wang Cubes is a texture synthesis and memory optimization technique that uses non-periodic 3D tiling to represent high-resolution volume data and segmentation masks within a limited texture memory footprint. It solves the problem of excessive memory requirements for large volumetric datasets by replacing full-resolution 3D textures with a small set of pre-synthesized Wang Cubes (cubes with colored faces) that are tiled together to form a seamless, non-repeating appearance. Unlike standard bricking which simply partitions data, Wang Cubes synthesize new texture detail from a sample volume, allowing arbitrary-sized textures to be composed quickly while using significantly less memory.

### [Virtual Texture Management with Bricking](12603-virtual-texture-management-with-bricking.md)
Virtual Texture Management with Bricking handles textures larger than available texture memory by virtually partitioning them into bricks, managing their loading and sorting transparently to prevent fragmentation. It sets itself apart from its siblings by automating the padding of non-power-of-two dimensions and the virtualization of oversized textures without requiring manual brick creation or management from the application layer.

### View-dependent brick upload
The unit of texture copy is a brick (e.g., 64 × 64 × 64 voxels), allowing the render to copy only the bricks that the view needs, avoiding copying whole slices for oblique views [S3, unofficial]. The render copies only the out-of-date bricks that its view crosses: MPR views copy bricks crossed by the plane or slab; 3D views copy bricks in the view volume [S3, unofficial]. The copy respects the limit for each render (rendering.reducedTextureFill) and copies bricks nearest to the centre of the view first [S3, unofficial]. The `texSubImage3D` function takes an offset and a size on each axis, so a brick copy needs no new GL feature [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of visible bricks and the cost of LRU swaps. Void detection can significantly reduce rendering time for sparse data by skipping raycasting for empty bricks [S1, unofficial].
*   **Memory Complexity:** $O(N_{bricks} \cdot b^3)$ for main memory storage. Texture memory usage is bounded by the GPU's capacity, with LRU swapping managing resident bricks [S1, unofficial].
*   **Measured Performance:** Smaller bricks increase the chance of void detection, reducing bus traffic compared to traditional large-brick approaches [S1, unofficial]. However, smaller bricks introduce overhead due to the required overlap for interpolation [S1, unofficial].
*   **Strengths:** Reduces bus bottleneck by avoiding reloading void bricks; improves data locality on the graphics card; supports volumes larger than GPU memory [S1, unofficial].
*   **Limitations:** Overlap increases memory usage and texture size; power-of-2 constraints may require padding; LRU swapping can cause latency if the working set exceeds memory [S1, unofficial].
*   **When to Use:** Large volumetric datasets that exceed GPU memory; scenes with significant empty space (voids); when bus bandwidth is a bottleneck [S1, unofficial].
*   **When Not to Use:** Small volumes that fit entirely in GPU memory (overhead may outweigh benefits); dense volumes with few voids (LRU thrashing may occur) [S1, unofficial].

## Background
The method originated from the need to render volumetric data sets exceeding the texture memory of graphics hardware [S1, unofficial]. Traditional bricking loaded large bricks sequentially, transferring the entire volume over the bus per frame [S1, unofficial]. This approach improved upon that by using smaller bricks, LRU swapping, and void detection to alleviate the bus bottleneck [S1, unofficial]. It also applies bricking to volumes that fit in memory to improve data locality and reduce cache trashing on the graphics card [S1, unofficial]. The concept of subdividing volume data into smaller blocks is widely used for distributed processing and empty-space-skipping [S2].

## Sources
[S1] Optimizing GPU Volume Rendering - Danny Ruijters, https://dannyruijters.nl/docs/OptimizingGPUVolumeRendering_final.pdf, fetched 2026-10-26 (unofficial)
[S2] Optimized volume raycasting for graphics-hardware-based cluster systems, https://doi.org/10.2312/EGPGV/EGPGV06/059-066, fetched 2026-10-27
[S3] Volume textures: brick copies in the render, a recorded update copy, paced renders, and a preload that states its loader, https://github.com/cornerstonejs/cornerstone3D/issues/2966, fetched 2026-10-27 (unofficial)
