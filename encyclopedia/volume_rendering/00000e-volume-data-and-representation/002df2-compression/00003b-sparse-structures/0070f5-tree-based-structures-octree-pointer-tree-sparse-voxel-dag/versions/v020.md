# Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)


## Overview
Tree-based structures solve the memory and bandwidth inefficiency of dense 3D grids by recursively subdividing space into octants, storing data only in non-empty or active regions [G]. They set themselves apart from sibling methods like [Hash Grids](936-hash-grids.md) by providing hierarchical spatial locality and Level-of-Detail (LOD) capabilities, and from [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) by allowing variable-depth subdivision rather than fixed-size blocks [G]. Unlike [SparseGrid](904-sparsegrid.md) which may use flat sparse arrays, these structures explicitly model the spatial hierarchy, enabling efficient traversal for ray casting and isosurface extraction [G].

## Shared principles
All tree-based structures in this family share the following mechanism:

1.  **Recursive Spatial Subdivision:** The 3D domain is partitioned recursively into $N^3$ sub-volumes (typically $2^3=8$ for octrees) [G].
2.  **Sparsity via Occupancy:** Empty or homogeneous regions are represented by a single node (or a null pointer) rather than storing individual voxel values [G].
3.  **Hierarchical Traversal:** Rendering or querying involves traversing the tree from the root [G].
4.  **Variable Resolution:** The depth of the tree adapts to the detail required in different regions [G].

## Subtopics

### [Compact pointer tree](844-compact-pointer-tree.md)
A tree-based structure designed for interactive visualization of terabyte-scale RGBA volumetric data. It combines sparse voxel representation with wavelet-based color compression and compact 8-bit child pointers. Unlike standard octrees that may use full pointers, it uses relative offsets to enable efficient on-demand reconstruction of voxel values, achieving interactive frame rates (e.g., 33 ms per frame for 8K resolution) by streaming data efficiently to the GPU.

### [Implicit Octree Storage](939-implicit-octree-storage.md)
A memory-efficient serialization technique that eliminates explicit node pointers by storing the tree structure in a linear array sorted in an implicit order, such as breadth-first. It solves the high memory overhead of pointer-based structures, making it suitable for streaming or persistent storage. Unlike [Compact pointer tree](844-compact-pointer-tree.md) which uses compacted pointers for traversal, this method prioritizes storage density, as the implicit ordering does not support efficient random access without reconstruction.

### [Implicit Octree Traversal](1220-implicit-octree-traversal.md)
A method for extracting isosurfaces from sparse volumetric data by building a sparse octree using Morton coordinates to represent nodes. It samples the distance field to find surface crossings and traverses leaf nodes to invoke callbacks for 2x2x2 cubes of neighboring leaf vertices. It is distinct from general storage methods by focusing on the traversal logic for surface extraction rather than just data compression.

### [OpenVDB (VDB)](1508-openvdb-vdb.md)
A sparse voxel data structure and file format designed for the efficient storage, modification, and rendering of large-scale volumetric data. It uses a shallow, wide, height-balanced B+tree structure with large, variable branching factors (e.g., $8^3 \rightarrow 16^3 \rightarrow 32^3$) to reduce tree depth and enable constant-time random access. Unlike standard octrees which are tall due to small branching factors, VDB is the de facto industry standard for visual effects, originally developed at DreamWorks Animation.

### [Time-Variant Volume Rendering with Octrees](2232-time-variant-volume-rendering-with-octrees.md)
Addresses GPU memory limitations by compressing multiple timesteps of volumetric data into a single octree structure stored in CPU main memory. It explicitly exploits temporal coherence to fit full sequences of medium-sized time-variant data into limited main memory, enabling interactive frame rates on commodity hardware. It differs from standard sparse structures by handling temporal sequences as a unified compressed entity rather than separate spatial grids.

### [Sparse Voxel DAGs](2791-sparse-voxel-dags.md)
Generalizes the Sparse Voxel Octree (SVO) structure into a Directed Acyclic Graph to improve memory efficiency. Unlike standard trees that store redundant copies of identical non-empty regions, DAGs allow multiple parent nodes to reference the same child node instance, reducing memory footprint [G]. This structure is chosen when memory bandwidth or capacity is the primary bottleneck, particularly for large-scale scenes with repetitive geometry [G].

### [Tree64](3486-tree64.md)
A sparse voxel tree structure with a $4^3$ (64-way) branching factor, designed to reduce tree depth and memory overhead compared to standard octrees. It achieves higher traversal throughput by skipping more voxels per node visit and storing nodes in a compact 12-byte layout. It is distinct from its siblings by its specific wide branching factor and the trade-off of reduced deduplication capability compared to DAGs.

### [Span Space Tree](4379-span-space-tree.md)
A spatial data structure designed to accelerate isosurface extraction (specifically Marching Cubes) by mapping volumetric data into a 2D "span space" where queries for active cells can be performed efficiently. It reduces the search for active geometry from 3D spatial coordinates to 2D value-range intervals, enabling interactive visualization of large volumes. The concept was refined by Livnat et al. as an extension of the interval tree to manage scene complexity for larger volume data.

### [Sparse Voxel Tree (SVO Tree)](4983-sparse-voxel-tree-svo-tree.md)
A hierarchical data structure for representing sparse volumetric data, partitioning 3D space recursively into octants and storing density or occupancy samples only in leaf nodes where data exists. It avoids the massive memory overhead of dense 3D grids by adapting to the location of scene geometry, storing only the active volume. OpenVDB, a popular implementation, is inspired by B+ trees used in databases.

### [Vector-based Octree Storage](6859-vector-based-octree-storage.md)
Packs sparse octree nodes into standard floating-point vectors to reduce memory overhead compared to pointer-based structures. Each node stores its spatial center and a flags field in a single vector, enabling efficient serialization into GPU textures or linear buffers. It differs from pointer-based methods by encoding child occupancy and metadata into the $w$ component of the vector.

### [NerfTree](7559-nerftree.md)
A two-level sparse voxel structure designed to accelerate Neural Radiance Fields (NeRF) by localizing surface geometry and refining radiance estimation only in relevant regions. It distinguishes itself from standard NeRF and other sparse methods by explicitly decoupling coarse geometry caching from fine radiance refinement using a fixed two-level octree hierarchy, achieving significant training and inference speedups at the cost of increased memory usage.

### [Adaptively Sampled Distance Fields](7773-adaptively-sampled-distance-fields.md)
A hierarchical data structure for representing 3D shapes and vector outlines by storing signed distance fields (SDFs) in an adaptive spatial hierarchy. Unlike traditional binary-valued trees that store occupancy flags, ADFs store continuous distance values, allowing the representation to exploit the smoothness of shape boundaries. This approach precisely encodes the zero set (the shape boundary) while maintaining compact storage, enabling resolution-independent antialiasing and high-quality magnification.

### [Sparse Octree Terrain Representation](8349-sparse-octree-terrain-representation.md)
Replaces dense heightmap diffusion with a sparse octree structure that stores only occupied voxels, aligning with the Voxy schema to avoid wasting compute on empty cells. Unlike previous methods that diffuse all 256 values of a full 16x16 heightmap regardless of terrain presence, this method operates only over the occupied 8x8 patch surface, storing non-empty octree nodes to reduce memory and processing overhead.

### [Traversal Acceleration](10779-traversal-acceleration.md)
A family of techniques that optimize the navigation of hierarchical volume data structures (such as octrees, pointer trees, and sparse voxel DAGs) during rendering or querying [G]. It solves the problem of excessive computational cost when traversing large, sparse 3D domains by skipping empty or homogeneous regions that do not contribute to the final image or result [G]. What sets this family apart from its siblings is the specific mechanism used to prune the traversal path—ranging from spatial bounding boxes and range-space bounds to pre-computed shadow grids and summed area tables—rather than the storage format of the tree itself [G].

### [RBF Volume Encoding and Adaptive Octree Spatial Decomposition](14683-rbf-volume-encoding-and-adaptive-octree-spatial-decompositio.md)
Encodes volumetric scalar data as a weighted sum of Radial Basis Functions (RBFs) to eliminate the need for large computational grids and reduce CPU-to-GPU data transfer bottlenecks. It differs from sibling methods like [Interactive RBF Reconstruction via Volume Slicing](14698-interactive-rbf-reconstruction-via-volume-slicing.md) primarily in its reconstruction strategy: while splatting with varying footprint sizes is incompatible with hierarchical decomposition due to significant overlap of RBF influence regions, this method mandates a per-fragment procedural reconstruction approach.

### [Sparse Voxel Octree Ray Tracing with Heterogeneous Refraction](16978-sparse-voxel-octree-ray-tracing-with-heterogeneous-refractio.md)
A real-time GPU ray tracing method that represents volumetric scenes as a sparse voxel octree (SVO) and simulates light bending through see-through objects with spatially varying indices of refraction (IOR). It differs from standard SVO renderers by storing per-voxel IOR and reflectivity data, enabling heterogeneous refraction where light is re-bent at every voxel boundary with a different IOR, rather than treating the volume as a homogeneous medium.

### [TSDF-to-Opacity Pruning](18607-tsdf-to-opacity-pruning.md)
Converts Signed Distance Field (SDF) values into volumetric opacity and removes voxels with low opacity to reduce memory usage and rendering cost. It solves the problem of excessive voxel density in surface reconstruction by retaining only voxels contributing significantly to the visual appearance. It differs from density-based pruning by using a geometric prior (TSDF) to determine occupancy, making it suitable for surface-centric representations rather than homogeneous volume data.

### [JiTTree Construction](20217-jittree-construction.md)
A method for generating GPU-executable code from a sparse voxel tree representation to accelerate volume rendering. It solves the problem of inefficient tree traversal on GPUs by unrolling the hierarchical structure into a single kernel function where each node becomes a conditional branch. It moves the traversal decision logic from runtime data structures to static compiled code, reducing dynamic branching overhead, though leaf nodes still use pointer arrays for volume bricking.

### [Leaf Octree for Iso Mesh](21159-leaf-octree-for-iso-mesh.md)
A compact spatial data structure for storing iso-surface mesh elements (quads and points) in a leaf node of an octree, using a 30-bit index and 1-bit flags per node entry. It stores explicit geometric primitives rather than volumetric density values, optimizing for surface rendering rather than volume integration.

### [Brick-based structures](21349-brick-based-structures.md)
Partition the 3D domain into fixed-size cubic blocks ("bricks") rather than variable-sized octree nodes [G]. They solve the trade-off between dense grid memory overhead and tree traversal complexity by using uniform granularity [G]. Unlike variable-depth octrees, they prioritize cache coherency and real-time constructibility, often enabling hardware-accelerated linear filtering [G].

### [Voxel simplification and LOD](22459-voxel-simplification-and-lod.md)
This family builds on [Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)](4139-tree-based-structures-octree-pointer-tree-sparse-voxel-dag.md) and encompasses methods for reducing the computational and memory cost of volumetric rendering by generating hierarchical level-of-detail (LOD) structures from sparse volumetric data or implicit surfaces [G]. It solves the problem of rendering high-resolution volumetric data efficiently by allowing the renderer to select an appropriate resolution based on viewer distance or error constraints [G]. It differs from sibling methods like [Compact pointer tree](844-compact-pointer-tree.md) or [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by explicitly focusing on the simplification of the volumetric function values (e.g., Signed Distance Fields or opacity fields) into coarser representations, rather than just optimizing the storage or traversal of existing voxel grids [G].

#### Dynamic Adaptive Octree Grid (DAOG)
- **Definition:** A voxel representation structure that offers significant memory savings compared to Regular Grid and standard Octree, allowing representation of large surfaces with little space [S1, unofficial].
- **Metrics:** For a $1024 \times 1024 \times 1024$ Cornell Box model: Regular Grid uses 1048576 KB, Octree uses 158087 KB, DAOG uses 269 KB [S1, unofficial]. For a Batman model: Regular Grid uses 1048576 KB, Octree uses 106303 KB, DAOG uses 813 KB [S1, unofficial]. Construction time for Cornell Box: Octree takes 5.153s, DAOG takes 67.680s, DAOG serialized takes 0.142ms [S1, unofficial].

#### Tensor Approximation Rendering
- **Definition:** Rendering method using tensor approximation combined with a multiresolution octree hierarchy, decompressing the full working set before rendering [S2].
- **Steps:** Reconstruction is based on the Tucker formulation. Implement tensor times matrix (TTM) multiplications [S2]. GPU Kernel: Each kernel thread decompresses one voxel [S2].
- **Formula:** Computational complexity per voxel: $O(M)$, where $M$ is the rank. This grows linearly with $M$, instead of $O(M^3)$ [S2].
- **Comparison:** Differs from naive tensor reconstruction by reducing complexity from cubic to linear in rank $M$ via optimized kernel threading [S2].
- **Usage:** Proposed by Suter et al. [SIM*11] [S2].

#### Sparse Octree with Interval Evaluation
- **Definition:** An optimization for volume rendering/meshing that uses a sparse octree and interval arithmetic to quickly discard large empty or full regions, reducing the number of cubes evaluated [S3, unofficial].
- **Parameter:** Bounding volume: The voxel evaluation bounding volume must be large enough to encompass the entire object, otherwise the output mesh is truncated [S3, unofficial].

#### Sparse Spatial Octree
- **Definition:** A pointer-based Sparse Spatial Octree optimized for volumetric data such as entity trails and scent fields, featuring efficient storage via recursive subdivision for fine resolution in active areas while remaining memory-sparse [S4, unofficial].
- **Steps:** Diffusion: Spreads density between neighboring voxels [S4, unofficial]. Decay: Fades density over time [S4, unofficial]. Drift: Simulates uniform environmental motion (e.g., wind) by shifting the octree's world-space reference frame in $O(1)$ time [S4, unofficial]. Gradient Following: Enables entities to navigate using the density field's gradient, supporting ant-colony-style behaviors [S4, unofficial]. Pruning Optimization: Internal nodes store the maximum density of their children, preventing dilution and ensuring correct hierarchical traversal even for faint trails [S4, unofficial].
- **Code:** Added `SpatialOctree` class in `include/spatial_octree.h` and `src/spatial_octree.cpp` [S4, unofficial]. Supported density deposition, sampling, and gradient calculation [S4, unofficial]. Implemented physics updates: diffusion (neighbor redistribution), decay, and $O(1)$ drift [S4, unofficial]. Ensured `SpatialOctree` uses robust density pruning and subdivision logic [S4, unofficial].

#### Sparse Voxel DAG Chunk
- **Definition:** A technique to reduce memory access bottlenecks in SVDAG ray marching by dividing the open-world map into axis-aligned cubic regions (chunks) of size $C^3$, each maintaining a resolution of $256^3$ voxels and its own SVDAG, rather than using a single deep SVDAG for the entire scene [S5].
- **Parameter:** Chunk resolution: Each chunk maintains a resolution of $256^3$ voxels [S5].

#### Octree Geometric Compression
- **Definition:** Using octrees to compress the geometric structure, specifically the 3D positions of Gaussians [S6].

#### Balanced Gaussian Search Structure (BVH)
- **Definition:** Builds a balanced search structure over Gaussian splats for efficient spatial queries during voxelization [S7, unofficial].

#### 3D Dyadic Tree Structure
- **Definition:** A 3D Dyadic Tree Structure that represents the direct related 2D Dyadic decomposition [S8].
- **Pitfall:** The system offering an alternate level clustering system is not scalable and does not offer a good centralized perspective because the nature of the image is not predictable [S8].

## Background
Tree-based sparse structures originated from the need to handle large volumetric datasets that exceed the memory capacity of dense grids [G]. OpenVDB (VDB) was developed at DreamWorks Animation for visual effects, adapting database B+ tree concepts to volumetric data [S3, S4, unofficial]. These structures are widely used in scientific visualization, medical imaging, and modern neural rendering techniques like NeRF and 3D Gaussian Splatting [S1, unofficial][S6][S7, unofficial].

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] 2025-03-24, https://incoherency.co.uk/notes/20250324.html, fetched 2026-10-30 (unofficial)
[S4] Sparse Spatial Octree for Trails and Diffusion, https://github.com/ricecake/boidsish/pull/7, fetched 2026-10-26 (unofficial)
[S5] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S6] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S7] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
[S8] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
