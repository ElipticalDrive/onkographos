# Brick-based storage and caching

Also called: Bricking, Brick Caching, Brick-based Volume Rendering

## Overview
Brick-based storage and caching decomposes a volumetric dataset into smaller, fixed-size 3D blocks called bricks to manage memory constraints and improve cache coherence during rendering [G]. It solves the problem of volumetric datasets exceeding the capacity of GPU or CPU memory by enabling out-of-core rendering and localized data access [G]. Unlike [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md), which often implies hierarchical or sparse indexing for world editing, standard bricking typically uses uniform, equally-sized bricks [S1, unofficial][S3, unofficial]. It sets itself apart from [Brick-based Volume Raycasting](3341-brick-based-volume-raycasting.md) by focusing on the data partitioning and memory management strategy rather than the specific ray-casting traversal algorithm, though it is a prerequisite for the latter [S1, unofficial][S4, unofficial].

## Shared principles
All brick-based implementations share the following mechanisms:

1.  **Brick Partitioning:** The volume is partitioned into a grid of bricks of size $B_x \times B_y \times B_z$ [G]. If global dimensions are not divisible by brick size, residual bricks at boundaries are sized to the remainder ($global\_dim \pmod{brick\_size}$) [G].
2.  **Overlap (Ghost Voxels):** To ensure correct interpolation and gradient calculation at brick boundaries, voxels from neighboring bricks are duplicated into the current brick [G].
    *   For non-lit visualization (tri-linear filtering), 1 voxel is duplicated in each direction [G].
    *   For lit visualization (gradient calculation), 2 voxels are duplicated in each direction [G].
    *   The physical storage size for a logical brick of size $B_x \times B_y \times B_z$ with overlap $O$ is $(B_x + 2O) \times (B_y + 2O) \times (B_z + 2O)$ [G].
3.  **Clipping:** To prevent double-counting of overlapping voxels during rendering, a clipping box excluding the overlap region is passed to the shader [G].
4.  **Metadata:** Each brick stores its global origin, logical dimensions, and clipping box [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_bricks(volume_data, global_dims, brick_size, overlap_count):
    """
    volume_data: 3D list of shape (Sx, Sy, Sz)
    global_dims: tuple (Sx, Sy, Sz)
    brick_size: tuple (Bx, By, Bz)
    overlap_count: int, number of voxels to duplicate at each boundary
    """
    Sx, Sy, Sz = global_dims
    Bx, By, Bz = brick_size
    
    # Calculate number of bricks in each dimension using ceiling division
    num_bricks_x = (Sx + Bx - 1) // Bx
    num_bricks_y = (Sy + By - 1) // By
    num_bricks_z = (Sz + Bz - 1) // Bz
    
    bricks = []
    
    for k in range(num_bricks_z):
        for j in range(num_bricks_y):
            for i in range(num_bricks_x):
                # Determine logical start and end indices in global volume
                x_start = i * Bx
                y_start = j * By
                z_start = k * Bz
                
                x_end = min(x_start + Bx, Sx)
                y_end = min(y_start + By, Sy)
                z_end = min(z_start + Bz, Sz)
                
                l_x_len = x_end - x_start
                l_y_len = y_end - y_start
                l_z_len = z_end - z_start
                
                # Physical size includes overlap on all sides
                phys_x = l_x_len + 2 * overlap_count
                phys_y = l_y_len + 2 * overlap_count
                phys_z = l_z_len + 2 * overlap_count
                
                # Initialize physical brick with zeros
                physical_brick = [[[0 for _ in range(phys_x)] for _ in range(phys_y)] for _ in range(phys_z)]
                
                # Copy logical data to center of physical brick
                p_x_start = overlap_count
                p_y_start = overlap_count
                p_z_start = overlap_count
                
                for dz in range(l_z_len):
                    for dy in range(l_y_len):
                        for dx in range(l_x_len):
                            physical_brick[p_z_start + dz][p_y_start + dy][p_x_start + dx] = volume_data[z_start + dz][y_start + dy][x_start + dx]
                            
                # Fill overlap regions with neighbor data
                # The sources do not specify the exact neighbor-fetching algorithm [S1, unofficial].
                
                brick_meta = {
                    'origin_global': (x_start, y_start, z_start),
                    'logical_size': (l_x_len, l_y_len, l_z_len),
                    'physical_size': (phys_x, phys_y, phys_z),
                    'overlap': overlap_count,
                    'clipping_box': (overlap_count, overlap_count, overlap_count, 
                                     overlap_count + l_x_len, overlap_count + l_y_len, overlap_count + l_z_len)
                }
                
                bricks.append({'data': physical_brick, 'meta': brick_meta})
                
    return bricks
```

## Subtopics

### [Bricking](914-bricking.md)
Bricking is an object-space decomposition method that subdivides a volumetric dataset into smaller, box-shaped sub-volumes called bricks, facilitating out-of-core rendering by allowing individual bricks to be loaded and rendered as required. It solves the problem of volumetric datasets exceeding the memory capacity of the GPU or CPU cache by partitioning the data into manageable chunks. Unlike [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md), which often implies hierarchical or sparse indexing, standard bricking typically uses uniform, equally-sized bricks. It sets itself apart from [Brick-based Volume Raycasting](3341-brick-based-volume-raycasting.md) by focusing on the data partitioning and memory management strategy rather than the specific ray-casting traversal algorithm, though it is a prerequisite for the latter.

### [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md)
The Chunk-based Voxel Data Structure manages memory and update locality in large or infinite voxel worlds by dividing the 3D space into fixed-size 3D blocks called chunks. It solves the problem of unbounded memory usage and inefficient global mesh regeneration by enabling localized editing, efficient frustum culling, and incremental mesh updates. Unlike monolithic dense grids, it allows the world to be processed in independent units, and unlike hierarchical structures like [Sparse Voxel Octree Representation](2340-sparse-voxel-octree-representation.md), it relies on flat, fixed-size arrays for predictable access patterns.

### [Brick-based Volume Raycasting](3341-brick-based-volume-raycasting.md)
Brick-based volume raycasting is a CPU-based rendering technique that decomposes dense volume data into small, fixed-size 3D blocks (bricks) to exploit spatial locality and improve CPU cache coherence. Unlike linear memory layouts, which suffer from severe view-dependent performance drops due to cache thrashing when rays traverse long distances, brick-based processing maintains constant performance regardless of viewing direction. It achieves this by ensuring that only the relevant portion of the volume resides in the cache at any given time, avoiding the memory overhead associated with spread memory layouts.

### [N³-tree with Brick Pool and Node Pool](3407-n-tree-with-brick-pool-and-node-pool.md)
The N³-tree with Brick Pool and Node Pool is a hierarchical data structure for voxel rendering that combines an N³-tree for spatial subdivision with a brick pool for volume data and a node pool for tree structure, allowing efficient Level-of-Detail (LOD) and visibility culling. It differs from sibling methods like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by integrating the tree traversal logic directly into the GPU shader using a compact, cache-coherent node representation, and from [Bricked Volume Hierarchy](5036-bricked-volume-hierarchy.md) by using a single pointer per node to reduce memory overhead and improve cache coherence.

### [Bricked Volume Hierarchy](5036-bricked-volume-hierarchy.md)
The Bricked Volume Hierarchy is a data organization scheme where a volume dataset is partitioned into chunks called bricks across multiple resolution levels. It solves the problem of managing multi-resolution volume data by decoupling the logical resolution levels from the geometric subdivision of the space. What sets it apart from its siblings, such as the [N³-tree with Brick Pool and Node Pool](3407-n-tree-with-brick-pool-and-node-pool.md), is that the downsampling ratio between resolution levels is flexible, whereas the geometric subdivision in residency octrees is fixed.

### [Homogeneous Brick Optimization](5151-homogeneous-brick-optimization.md)
Homogeneous Brick Optimization reduces memory bandwidth and traversal overhead in brick-based volume rendering by replacing pointers to brick data with compact scalar values when a brick's content is uniform. Builds on [Brick-based storage and caching](4138-brick-based-storage-and-caching.md), it sets itself apart from general brick caching methods and alternatives like [Bricking](914-bricking.md) by exploiting data redundancy at the node level, storing the average value directly in the traversal structure rather than fetching the full brick from cache.

### [Brick Caching and Memory Management](17878-brick-caching-and-memory-management.md)
Brick Caching and Memory Management addresses the bottleneck of limited on-board or fast memory capacity when rendering volumetric datasets by decoupling the logical volume size from physical memory constraints. It enables rendering of arbitrarily large datasets by maintaining a fixed-size cache pool of volume data blocks and evicting blocks based on access patterns or configuration limits. This family differs from sibling methods like [Bricking](914-bricking.md) (which splits rendering into separate passes) and [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) (which focuses on storage layout) by explicitly managing cache residency and eviction policies to handle memory pressure.

### [Brick Type Selection](20192-brick-type-selection.md)
Brick Type Selection constructs a memory-efficient volumetric data structure by partitioning a volume into constant-sized bricks and independently assigning one of four elemental representations (Empty, Dense, Voxel List, or Octree) to each brick based on local sparsity. Unlike conventional bricking, which only distinguishes between empty and non-empty regions and stores full dense data for any non-empty brick, this approach adapts to varying sparsity levels to significantly reduce memory footprint while maintaining high-performance access. It serves as the foundational construction phase for hybrid bricking systems, preceding performance optimization strategies like JiTTree.

### Cyclic Buffer for Smoke Volume
#### definition
- [S1, unofficial] A cyclic buffer structure used to store layers of smoke volume data, where the first layer (Index 0) is duplicated to the end to enable smooth transitions at the seeding step.
- [S1, unofficial] A buffer where the first layer is duplicated to the end to depict cyclic property, allowing overwriting of the oldest layer.
#### step
- [S1, unofficial] Each layer has an age relative to the time it was seeded. The oldest layer is overwritten next. When a layer at index 4 is overwritten, it becomes the youngest, and the seeding indicator moves one step forward [S1, unofficial].
- [S1, unofficial] To enable smooth transitions at the seeding step, the volumes of cubic cells between two layers are multiplied by a fade-in/out modifier based on the age of the cell [S1, unofficial].
- [S1, unofficial] Overwrite the oldest layer (indicated by an arrow) with new data, moving the seeding indicator one step forward. The overwritten layer becomes the youngest [S1, unofficial].
- [S1, unofficial] Multiply volumes of cubic cells between two layers by a fade-in/out modifier depending on cell age to enable smooth transitions at the seeding step [S1, unofficial].

### Data Subdivision for Cache Friendliness
#### definition
- [S2, unofficial] A technique to counteract strong view-dependence of data access patterns by subdividing and reorganizing 3D volume data into small contiguous blocks.
#### step
- [S2, unofficial] Combine empty blocks into larger ones to reduce total memory used and increase cache friendliness.
#### pitfall
- [S2, unofficial] Requires reorganizing internal data structures, which may not be possible with in situ processing.

### Backing Store Memory System
#### definition
- [S3, unofficial] A secondary storage system built from VRAMs, deeply linked to custom logic-enhanced memory chips, used to save and retrieve pixel values for context switching between patches.
#### step
- [S3, unofficial] Renderer uses backing store to save pixel values when ceasing operations on one patch and retrieve them when moving to another, effectively allowing context switches.
#### layout
- [S3, unofficial] Backing Store Composition: Array of VRAMs. Each VRAM is 1MB. Provides 4Kbits of storage per pixel.
- [S3, unofficial] Access: Available through the VRAM random I/O port to the rest of the system, allowing conventional read/write of pixel values.

### GVDB
#### definition
- [S4, unofficial] A CUDA-based volumetric rendering system using a brick-based topology and texture storage.
#### layout
- [S4, unofficial] Memory consumption calculated as the sum of allocated texture sizes for bricks and topology.
#### pitfall
- [S4, unofficial] Crashes due to GPU memory access violations at certain camera angles. Root cause identified as a bug in its implementation [S4, unofficial].
#### number
- [S4, unofficial] Snake (cd 70): 1.73 Mray/s, 0.77 Std Dev, 0.67 fps. Failed on TNG300 and TNG100.

## Background
Bricking was introduced to address the memory limitations of early GPU architectures when rendering large volumetric datasets [G]. The concept of subdividing data into blocks to improve cache locality was proposed by Parsonson, Bai, Bourn, Bajwa, and Grimm (2011) to counteract view-dependent cache thrashing [S2, unofficial]. Early implementations, such as those by Levoy (1990), suggested techniques like early ray termination to reduce memory accesses, but bricking specifically addressed the physical memory constraint by enabling out-of-core rendering [G]. The technique has since evolved to include hierarchical structures like the N³-tree and hybrid type-selection methods to optimize both memory footprint and rendering performance [S1, unofficial].

## Sources
[S1] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S2] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA208089: A Heterogeneous Multiprocessor Graphics System Using Processor-Enhanced Memories, https://archive.org/details/DTIC_ADA208089, fetched 2026-10-26 (unofficial)
[S4] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
