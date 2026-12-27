# Dense grids and memory layout


## Overview
Dense grids store volumetric data in a fixed, regular lattice where every position in the domain $\Omega$ maps to a memory location, ensuring $O(1)$ spatial access at the cost of allocating memory for empty space [S2, unofficial][S4]. Unlike sparse structures that discard empty regions, dense grids prioritize computational simplicity and cache locality for fully occupied or high-density domains [S4]. This family encompasses the fundamental storage format upon which optimizations like compression, spatial indexing, and brick-based caching are built [G].

## Shared principles
All dense grid representations share the following mechanisms:

1.  **Regular Lattice Discretization:** The continuous domain is discretized into a 3D array of voxels indexed by integer coordinates $(i, j, k)$ [G]. The position of a voxel center is given by $\mathbf{x}_{ijk} = \mathbf{x}_0 + i\Delta x \hat{i} + j\Delta y \hat{j} + k\Delta z \hat{k}$, where $\mathbf{x}_0$ is the origin and $\Delta x, \Delta y, \Delta z$ are the cell sizes [G].
2.  **Linear Memory Mapping:** The 3D array is flattened into a 1D contiguous memory buffer [G]. The standard mapping is row-major (a-order), where the index $I$ for $(i, j, k)$ in a grid of dimensions $(N_x, N_y, N_z)$ is:
    $$ I = i + j \cdot N_x + k \cdot N_x \cdot N_y $$
    [G]. This layout maximizes spatial locality along the X-axis but suffers from cache misses when traversing along Y or Z [G].
3.  **Uniform Data Types:** Each voxel stores a fixed-size data type (e.g., 8-bit integer, 16-bit float, 32-bit float) [G]. The choice of precision determines the dynamic range and quantization error [G].
4.  **Implicit Connectivity:** Adjacency is implicit in the grid structure; neighbors of $(i, j, k)$ are $(i\pm1, j, k)$, $(i, j\pm1, k)$, and $(i, j, k\pm1)$ [G].

## Subtopics

### [Evaluation Cache](874-evaluation-cache.md)
Eliminates redundant geometric evaluations by caching computed scalar values and gradients at shared grid corners. It solves the problem of repeated interpolation or isosurface intersection calculations for adjacent voxels that share common vertices. Unlike sibling methods that optimize memory access patterns, it optimizes computational redundancy by ensuring each unique geometric corner is evaluated only once.

### [Dual Grid Traversal](1233-dual-grid-traversal.md)
Traverses over cubes in a dual grid formed by placing a vertex in the center of each cube in a primal grid and connecting adjacent vertices into cubes. Each 2×2×2 cube in the dual grid spans a 3×3×3 region in the primal grid. It provides a cell-centered representation for volumetric data traversal and isosurface generation.

### [Level-of-Detail Volume Rendering via 3D Textures](1706-level-of-detail-volume-rendering-via-3d-textures.md)
Decomposes the volume into 3D bricks and constructs a local multi-resolution hierarchy for each brick. It solves the problem of limited texture memory and excessive texture lookups by rendering regions of interest at high resolution and distant regions at lower resolutions. Unlike spherical shell approaches, this method uses slicing planes parallel to the image plane and guarantees consistent interpolation and opacity continuity at brick boundaries and level transitions through explicit texture adaptation and polygon clipping.

### [Spatial Indexing and Ordering](1797-spatial-indexing-and-ordering.md)
Maps multi-dimensional spatial coordinates into one-dimensional linear indices to optimize memory access patterns and cache locality in dense volume grids [G]. It solves the problem of scattered memory access inherent in multi-dimensional array traversal by ensuring that geometrically adjacent points have close linear indices [G]. This family is distinct from sparse indexing as it operates on dense, regular grids, and from pure storage formats by focusing on the algorithmic transformation of coordinates rather than file layout alone [G].

### [Memory Layout Optimization](1798-memory-layout-optimization.md)
Encompasses techniques for organizing dense volumetric data in contiguous arrays or specialized structures to maximize memory bandwidth utilization, cache hit rates, and hardware-specific parallelism [G]. It solves the problem of inefficient memory access patterns that arise when 3D spatial locality is ignored during linear storage or when hardware bank conflicts occur during simultaneous access [G]. Unlike sibling methods that focus on traversal algorithms or compression, this family focuses strictly on the physical arrangement of voxels in memory, ranging from simple loop reordering to complex bit-interleaving and bank-skewing.

### [Global Uniform Data Layout](2955-global-uniform-data-layout.md)
Defines the memory layout for a GPU uniform buffer that transmits global rendering state—such as camera matrices, lighting parameters, and volume texture size—from the CPU to shaders. It differs from sibling layouts like the [Camera Uniform Layout](3619-camera-uniform-layout.md) by aggregating lighting and material settings alongside camera data, and from the [Instance Data Layout](3992-instance-data-layout.md) by focusing on global frame state rather than per-object transforms [G].

### [3D Texture Storage and Sampling](3064-3d-texture-storage-and-sampling.md)
Stores volumetric voxel data in a GPU 3D texture resource (`GL_TEXTURE_3D` or equivalent), leveraging hardware-accelerated caching and interpolation to enable efficient data access by rendering shaders. It solves the problem of transferring host-side volumetric representations into device-local memory structures that support high-throughput, spatially coherent sampling, serving as an alternative to CPU-side linear arrays or sparse structures like octrees. Unlike [Z-order Curve Flattening](4433-z-order-curve-flattening.md), which manually optimizes memory layout for cache locality, this method relies on the GPU's internal texture unit optimizations, which are described as "heavily optimized for data locality using sophisticated methods beyond Z-order curves".

### [Tiled Volume Textures](3195-tiled-volume-textures.md)
Are a Direct3D 11.3/12 hardware feature that decouples a 3D texture resource object from its backing memory, enabling virtual addressing for high-resolution volume data. This allows the GPU to stream texture data and maintain performance by loading only a subset of the volume onto the GPU at any given time, addressing memory capacity limits while preserving the filtering and sampling capabilities of 3D textures. Unlike software-managed virtual texturing, which requires the CPU to manage all page mappings and incur significant overhead, tiled resources offload the virtual-to-physical mapping to the hardware, reducing CPU workload.

### [FCC Dataset Indexing Scheme](3200-fcc-dataset-indexing-scheme.md)
Is a method for storing Face-Centered Cubic (FCC) volume datasets as four-channel (RGBA) 3D textures on standard graphics hardware. It solves the problem that most GPU texture units lack native support for non-Cartesian (e.g., FCC or BCC) lattice sampling, which would otherwise require complex coordinate transformations or multiple texture lookups. By mapping the FCC lattice points into a compact Cartesian RGBA texture, the scheme reduces memory footprint by half compared to a naive one-channel storage approach, at the cost of increased computational overhead during sampling due to hardware limitations on selective channel fetching.

### [Density Bitfield Packing](3788-density-bitfield-packing.md)
Compresses a floating-point density grid into a binary bitfield to accelerate ray marching by enabling efficient skipping of empty space. It differs from sibling methods like [Evaluation Cache](874-evaluation-cache.md) or [Dual Grid Traversal](1233-dual-grid-traversal.md) by operating directly on the raw density values to create a binary occupancy mask, rather than caching sampled results or traversing hierarchical structures [G]. This method is primarily used in NeRF-based rendering pipelines to reduce the number of expensive density evaluations during ray casting.

### [Brick-based storage and caching](4138-brick-based-storage-and-caching.md)
Decomposes a volumetric dataset into smaller, fixed-size 3D blocks called bricks to manage memory constraints and improve cache coherence during rendering [G]. It solves the problem of volumetric datasets exceeding the capacity of GPU or CPU memory by enabling out-of-core rendering and localized data access [G]. Unlike [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md), which often implies hierarchical or sparse indexing for world editing, standard bricking typically uses uniform, equally-sized bricks. It sets itself apart from [Brick-based Volume Raycasting](3341-brick-based-volume-raycasting.md) by focusing on the data partitioning and memory management strategy rather than the specific ray-casting traversal algorithm, though it is a prerequisite for the latter.

### [Z-order Curve Flattening](4433-z-order-curve-flattening.md)
Is a locality-preserving memory layout technique that maps 3D voxel coordinates to a 1D linear index using a space-filling curve, placing spatially adjacent voxels in contiguous memory. It solves the index-space locality problem inherent in standard row-major (a-order) layouts, where coordinates adjacent in higher dimensions are separated by large memory strides. By improving spatial locality, it increases cache hit rates during ray traversal and reduces memory bandwidth pressure when nearby rays access similar data. It is chosen over other space-filling curves like the Hilbert curve primarily because Z-order indices are computationally inexpensive to calculate.

### [Single-Pass GPU Ray Casting with Spherical Textures](17757-single-pass-gpu-ray-casting-with-spherical-textures.md)
Renders a 3D volume dataset stored in spherical coordinates by mapping the data to a 3D texture and performing ray marching entirely within a fragment shader. It casts rays from a camera position through a screen-covering quad, converting ray positions to spherical coordinates for texture lookups.

### [Sparse Voxel Data Structures](21071-sparse-voxel-data-structures.md)
Store volumetric data by explicitly recording only the coordinates and values of active voxels, discarding empty space [G]. This family encompasses methods ranging from flat coordinate lists to hierarchical tile structures, bridging CPU-side sparse formats with GPU rendering pipelines [G]. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which allocate fixed contiguous blocks, sparse structures dynamically allocate resources proportional to content density, enabling efficient storage of unbounded or highly heterogeneous volumes [G].

### Frustum-shaped voxel buffers
A voxel buffer where voxel size adapts to distance from camera: voxels close to camera are small, those far away are large [S5, unofficial]. Tied to a camera and follow camera animation [S5, unofficial]. Resolution in XY plane is normally locked to camera resolution times a multiplier [S5, unofficial]. Number of Z slices is a user parameter, usually on the order of a few hundred [S5, unofficial]. When viewed from camera, each row of voxels lines up perfectly with the projection of a pixel into the scene [S5, unofficial]. Can be combined with sparse buffers to optimize memory use [S5, unofficial]. Since the coordinate transform is independent of the data structure, this is straightforward, combining finer detail close to camera with empty space optimization [S5, unofficial].

### Z-curve Texture Memory Layout
A memory layout for 3D texture memory where z-curves (Morton order) are applied in each 2D slice to enhance spatial locality [S6]. Memory stride ratio along X, Y, Z axes is $1 : 2 : 6$ [S6]. Taking samples across different 2D slices results in a big memory stride and low texture cache hit rates [S6]. Taking samples on the same 2D slice is expected to yield good texture cache performance [S6].

### Regular Grid (rgridb) Renderer
A renderer for regular grids (rgridb) that separates primitive generation and rendering into two distinct steps, regenerating all primitives if the volume changes [S7, unofficial]. Unlike the hgridf renderer, it does not support partial updates of dirty cells; it regenerates the entire primitive set upon volume change [S7, unofficial].

### Original Volume Rendering
A rendering mode that loads the entire volume dataset into a single 3D texture, bypassing page tables and masking, used for comparison or when the volume fits within memory constraints [S8, unofficial]. Load the original file data into an array [S8, unofficial]. Create original texture as `TEXTURE_3D` with dimensions `source.dimensions_xyz`, internal format `R16UI` or `R8UI`, type `UNSIGNED_SHORT` or `UNSIGNED_BYTE`, unit 2 [S8, unofficial]. Create packed, pages, and maskTexture as 1x1x1 placeholder textures [S8, unofficial]. Original mode does not use page tables or masks, simplifying the shader logic but requiring the entire volume to fit in GPU memory, unlike compact mode which uses indirection to fit subsets [S8, unofficial].

## Background
Dense grids are the foundational representation for volumetric data, preferred when analytical equations are too slow to evaluate or when efficient disk storage and random access are required [S2, unofficial]. Early implementations, such as those by Levoy (1988), utilized 3D textures for ray-casting, leveraging hardware interpolation [S6]. In modern applications, dense grids are used in fluid simulation storage, where specific byte layouts optimize for shared vs. exclusive data (e.g., 32 bytes/cell for fluid simulation) [S3, unofficial]. They are also used in voxel-based games like Teardown, where uncompressed regular grids allow for fast editing and simple ray tracing, though they do not scale to planetary sizes due to memory constraints [S4].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S2] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S4] https://github.com/theHimanshuShekhar/bhayanakvoxel/blob/research/voxel-data-structures/docs/research/voxel-data-structures.md, fetched 2026-10-28
[S5] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S6] A cache-friendly sampling strategy for texture-based volume rendering on GPU, https://doi.org/10.1016/j.visinf.2017.08.001, fetched 2026-10-26
[S7] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
[S8] Winson-L/VolumeSegmenter, https://github.com/Winson-L/VolumeSegmenter, fetched 2026-10-27 (unofficial)
