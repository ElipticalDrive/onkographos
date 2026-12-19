# Bricking

Also called: Hierarchical grids (bricking), Re-bricking, Uniform grids (bricking), Volume Bricking, Volume Bricks, Voxel bricking

## Overview
Bricking is an object-space decomposition method that subdivides a volumetric dataset into smaller, box-shaped sub-volumes called bricks, facilitating out-of-core rendering by allowing individual bricks to be loaded and rendered as required [S1][S3, unofficial][S4, unofficial][S7, unofficial]. It solves the problem of volumetric datasets exceeding the memory capacity of the GPU or CPU cache by partitioning the data into manageable chunks [S1][S3, unofficial][S4, unofficial]. Unlike [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md), which often implies hierarchical or sparse indexing, standard bricking typically uses uniform, equally-sized bricks [S1][S3, unofficial]. It sets itself apart from [Brick-based Volume Raycasting](3341-brick-based-volume-raycasting.md) by focusing on the data partitioning and memory management strategy rather than the specific ray-casting traversal algorithm, though it is a prerequisite for the latter [S1][S4, unofficial].

## How it works
**Inputs:** A 3D volumetric dataset of dimensions $S_x \times S_y \times S_z$ (in voxels) and a target brick size $B_x \times B_y \times B_z$ [S1][S3, unofficial].
**Outputs:** A set of bricks, each containing voxel data and metadata, ready for GPU upload and rendering [S4, unofficial].

**Data Structures:**
Each brick stores:
1. **Origin Voxel:** The $(x, y, z)$ index of the first voxel in the global volume [S4, unofficial].
2. **Dimensions:** The logical size of the brick (e.g., $n \times n \times n$) [G].
3. **Overlap Count:** The number of ghost voxels duplicated at each boundary for interpolation [S4, unofficial].
4. **Bounding Box (Full):** The extent of the brick including overlap [S4, unofficial].
5. **Bounding Box (Clipping):** The extent of the brick excluding overlap, used to prevent double-counting at boundaries [S4, unofficial].
6. **Voxel Data:** Stored as a continuous memory block [S2]. For an $n^3$ logical brick with 1-voxel overlap, the physical storage is $(n+1)^3$, resulting in ~10% overhead [S6, unofficial]. For 2-voxel overlap, it is $(n+2)^3$ [S4, unofficial].

**Numbered Steps:**

1. **Padding and Division:**
   If the global volume dimensions are not divisible by the brick size, the volume is conceptually padded or the residual bricks at the boundaries are sized to the remainder ($global\_dim \pmod{brick\_size}$) [S1][S4, unofficial].
   
2. **Subdivision:**
   The volume is partitioned into a grid of bricks [S3, unofficial]. For automatic bricking, if the number of sub-volumes is not specified, divisors $d_x, d_y, d_z$ are calculated to minimize the number of bricks while keeping each brick within hardware limits (e.g., max texture size) [S15, unofficial].
   
3. **Overlap (Ghost Voxels) Generation:**
   To ensure correct interpolation (e.g., tri-linear or tri-cubic filtering) and gradient calculation at brick boundaries, voxels from neighboring bricks are duplicated into the current brick [S6, unofficial].
   *   For non-lit visualization (tri-linear filtering), 1 voxel is duplicated in each direction [S4, unofficial].
   *   For lit visualization (gradient calculation), 2 voxels are duplicated in each direction [S4, unofficial].
   *   The number of overlap voxels $O$ is defined as $O = N + 1$, where $N$ is the distance to the neighbor voxel accessed in the gradient/filtering formula [S4, unofficial].
   
4. **Metadata Assignment:**
   Each brick is assigned its global origin, logical dimensions, and clipping box (brick size minus overlap) [S4, unofficial].

5. **Storage/Transfer:**
   Bricks are stored individually. Empty bricks (all zero) may be omitted to save memory, though this requires careful handling during rendering [S5, unofficial][S9]. Bricks are uploaded to the GPU memory as needed [S3, unofficial][S4, unofficial].

6. **Rendering Preparation:**
   Bricks are sorted by distance from the observer (far to near) to ensure correct back-to-front compositing [S4, unofficial][S9].

**Pseudocode:**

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
                # The sources do not specify the exact neighbor-fetching algorithm [S1].
                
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

**Parameters:**
*   **Brick Size:** Typically $32^3$, $64^3$, $128^3$, or $256^3$ voxels [S1][S9]. Small bricks ($32^3$) allow fine-grained culling but increase overhead and brick count [S1]. Large bricks ($128^3$ or $256^3$) reduce rendering passes but offer coarser culling [S1].
*   **Overlap:** 1 voxel for unlit, 2 voxels for lit rendering [S4, unofficial].
*   **Hardware Limits:** Brick dimensions must fit in GPU texture memory [S4, unofficial]. NVIDIA cards allow any size; ATI cards historically required power-of-2 dimensions [S4, unofficial]. Maximum block size is often limited to 256 voxels per edge in older hardware [S12, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts:** Without ghost voxels, interpolation and gradients are incorrect at boundaries [S1][S8, unofficial].
*   **Double Counting:** If overlap regions are rendered without clipping, voxels at boundaries are counted twice. A clipping box excluding the overlap must be passed to the shader [S4, unofficial].
*   **Ray Border Exit:** If a ray exits exactly on a block border, samples may be blended twice. VolumePro excludes these duplicated samples [S12, unofficial].
*   **I/O Bottleneck:** Transferring bricks is a major bottleneck. Caching is crucial [S3, unofficial].
*   **Memory Overhead:** Bricking does not compress data; it increases memory usage due to ghost voxels [S4, unofficial][S7, unofficial].

## Subtopics

### [Dynamic Rebricking](2823-dynamic-rebricking.md)
Dynamic Rebricking decouples the physical storage size of bricks from their logical rendering size to optimize disk I/O and ray-casting efficiency. It generates small logical bricks from large physical bricks on demand, solving the conflict where large bricks maximize disk throughput but hinder early ray termination, while small bricks enable empty-space skipping but incur I/O overhead. Unlike standard bricking, which uses fixed sizes for both, this method adapts the structure.

### [Brick-based Volume Rendering with Overlap and LRU Swapping](3782-brick-based-volume-rendering-with-overlap-and-lru-swapping.md)
This method manages volumes larger than GPU memory by dividing data into smaller 3D texture bricks, rendering them individually, and composing the final image. It uses considerably smaller bricks combined with an LRU swapping policy and void detection to alleviate bus bottlenecks. Unlike Dynamic Rebricking, it uses uniform bricks.

### [Scalable Multi-field Bricking](6847-scalable-multi-field-bricking.md)
This method partitions data only in the temporal dimension to overcome GPU memory limitations for video datasets. It supports dynamic updates by cycling through a fixed number of texture objects, treating the temporal axis as the primary dimension for subdivision.

### [Brick-based volume rendering with packed textures](7106-brick-based-volume-rendering-with-packed-textures.md)
This technique stores only non-transparent bricks into a compact "Packed-Texture" and uses a separate "Index-Texture" to map spatial coordinates to brick indices. It reduces memory usage for sparse datasets compared to standard bricking.

### [Parallel Bricking](10366-parallel-bricking.md)
This method partitions data into blocks, renders each block in a separate pass or process, and composites the results back-to-front. It distributes the workload across multiple processes or GPUs to handle large datasets.

### Brick-based View-Aligned Rendering
An approach by Weiskopf et al. (2004) that breaks volumes into bricks and reorganizes them into different orientations to average out performance variations from viewing angles [S17]. It requires the entire volume to be within the viewing frustum and involves a pre-processing stage [S17].

### GPU-based Brick Assembly
A CUDA kernel that assembles compressed bricks into a 3D texture format, distributing work across 64-thread blocks for memory coalescing [S2]. It assigns each thread an x-coordinate to process all voxels in that column, ensuring adjacent threads access adjacent memory [S2].

### Custom Bricking with Overlap
Involves creating one `vzShape` per brick with a volume texture, managing geometry ROIs to match boundaries [S18]. It requires a one-voxel overlap to prevent artifacts with linear filtering [S18].

### Multi-resolution Bricked Representation
Divides volumes into bricks with multiple resolution levels, managing memory residency based on the view frustum and camera parameters [S19]. It precomputes brick data on the server to reduce client latency [S19].

## Operating characteristics
*   **Time Complexity:** Rendering time increases with the number of bricks due to the overhead of sorting, uploading, and compositing [S4, unofficial][S12, unofficial].
*   **Memory Complexity:** Memory usage is $O(V)$ where $V$ is the volume size, plus overhead for ghost voxels (approx. 10% for $32^3$ bricks) [S6, unofficial]. It does not reduce the total memory required to represent the original data [S4, unofficial][S7, unofficial].
*   **Performance:** Performance depends on the transfer speed between RAM and GPU memory [S4, unofficial]. Caching loaded blocks is crucial to mitigate I/O bottlenecks [S3, unofficial].
*   **Strengths:** Enables rendering of volumes larger than GPU memory; supports fine-grained culling (with small bricks); improves memory locality for caching [S1][S5, unofficial].
*   **Limitations:** Does not compress data; boundary artifacts require ghost voxels or complex filtering; small bricks increase overhead and brick count, making multi-pass rendering infeasible [S1][S4, unofficial][S7, unofficial].
*   **When to Use:** When the dataset exceeds GPU texture memory limits (e.g., >256 voxels per edge or >4096x4096 texture limits) [S12, unofficial][S16, unofficial].
*   **When Not to Use:** When the dataset fits in GPU memory, as the overhead of bricking (sorting, clipping, overlap) is unnecessary [S4, unofficial].

## Background
Bricking was introduced to circumvent the limitation of fixed available memory when handling large datasets [S13, unofficial]. It is a divide-and-conquer strategy that partitions data into smaller parts to alleviate memory constraints and allow parallelization [S1]. It is used in various systems, including ParaView (for data parallelism and compositing with IceT) [S7, unofficial], and in research for interactive volume rendering [S10, unofficial][S14]. The technique is view-independent and facilitates scalability by storing and handling data subsets separately [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data, https://doi.org/10.2312/vg/vg10/109-116, fetched 2026-10-26
[S3] Interactive Multiresolution and Multiscale Visualization of Large Volume Data, https://doi.org/10.2312/diss.20138322, fetched 2026-10-26 (unofficial)
[S4] Visualización de grandes volúmenes vía bricking y texturas 3D, https://core.ac.uk/works/79987515, fetched 2026-10-27 (unofficial)
[S5] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
[S6] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S7] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S8] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S9] Advanced GPU-based ray casting for bricked datasets, https://doi.org/10.1145/2342896.2343038, fetched 2026-11-03
[S10] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
[S11] Image-space sheet-buffered splatting on the GPU, https://openalex.org/W2419486389, fetched 2026-10-27 (unofficial)
[S12] [PDF] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S13] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S14] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S15] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
[S16] PDF Image-space Sheet-buffered Splatting on The Gpu, https://iadisportal.org/ijcsis/papers/2007110210.pdf, fetched 2026-10-29 (unofficial)
[S17] A cache-friendly sampling strategy for texture-based volume rendering on GPU, https://doi.org/10.1016/j.visinf.2017.08.001, fetched 2026-10-26
[S18] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S19] docs(volume3d): analysis of the three Volume3D render paths and an improvement plan, https://github.com/cornerstonejs/cornerstone3D/pull/2853, fetched 2026-10-26
