# Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)
## Overview
Tree-based structures address the memory inefficiency of dense 3D grids by recursively subdividing the spatial domain, storing data only in active regions [S1, S3, unofficial]. Unlike siblings like [Hash Grids](936-hash-grids.md) which use flat hashing, or [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) which uses fixed blocks, this family relies on explicit or implicit hierarchical pointers to navigate variable-depth trees [G].
## Shared principles
All children in this family share the following core mechanisms:
1. **Hierarchical Subdivision:** The 3D domain is recursively divided into sub-volumes (typically octants for octrees, or other branching factors like 64 for Tree64) [G]. Each internal node represents a bounding box, and its children represent the sub-regions [G].
2. **Sparsity via Null Nodes:** Empty or homogeneous regions are represented by null pointers or absence of child nodes, rather than storing zero-value data [G].
3. **Adaptive Resolution:** The depth of the tree is determined by the local detail of the data [G]. Fine details are stored in deep leaves, while large empty areas are represented by shallow internal nodes [G].
4. **Coordinate Mapping:** Spatial positions are mapped to tree paths using coordinate encoding (e.g., Morton/Z-order codes) or relative offsets, enabling traversal from root to leaf based on input ray or query coordinates [G].
## Subtopics

### [Compact pointer tree](844-compact-pointer-tree.md)
A tree-based data structure and traversal algorithm designed for the interactive visualization of terabyte-scale RGBA volumetric data with voxel-level detail. It solves the problem of rendering massive, dense volumes on GPUs by combining sparse hierarchical subdivision with wavelet-based color compression and compact 8-bit relative pointers. Unlike implicit octrees that rely on fixed coordinate encoding, this method uses explicit but compressed offsets to navigate a tree where internal nodes store statistical color bounds (min, avg, max) used to reconstruct leaf values on demand. It sets itself apart from siblings like [OpenVDB](1508-openvdb-vdb.md) by prioritizing extreme compression ratios for scientific data over topological mesh generation, and from [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by using a strict hierarchical tree with wavelet reconstruction rather than graph sharing.

### [Implicit Octree Storage](939-implicit-octree-storage.md)
A serialization technique that eliminates explicit node pointers by storing a sparse voxel octree hierarchy in a linear array using a deterministic traversal order. It solves the memory overhead of pointer-based trees for streaming and out-of-core storage scenarios. Unlike sibling methods that use relative offsets or compacted pointer arrays, it trades traversal speed for a minimal storage footprint by relying on a fixed visitation sequence.

### [Implicit Octree Traversal](1220-implicit-octree-traversal.md)
A method for extracting isosurfaces from sparse distance field data by building a sparse octree using Morton coordinates and traversing leaf nodes to invoke a callback for each 2x2x2 cube of neighboring leaf vertices.

### [OpenVDB (VDB)](1508-openvdb-vdb.md)
A sparse voxel data structure and library for hierarchical encoding, compression, and efficient random access of volumetric grids. It solves the problem of storing and accessing extremely large, sparse 3D datasets by allocating memory only for non-empty regions, significantly reducing the footprint compared to dense grids. Unlike standard octrees which are tall and narrow, VDB uses a shallow, wide B+tree-like structure with large, variable branching factors to achieve constant-time random access and cache-coherent sequential traversal. It is the de facto industry standard for exchanging volumetric data between simulation tools and renderers.

### [Time-Variant Volume Rendering with Octrees](2232-time-variant-volume-rendering-with-octrees.md)
Addresses the limitation of GPU memory and bus bandwidth when rendering sequences of time-variant volume data. By compressing multiple timesteps into a sparse octree representation, the method allows large datasets to reside in limited CPU main memory, enabling interactive rendering of full sequences that would otherwise exceed GPU capacity. It sets itself apart from standard sparse structures by storing the entire compressed time sequence in CPU main memory rather than GPU VRAM, overcoming bus bandwidth limitations.

### [Sparse Voxel DAGs](2791-sparse-voxel-dags.md)
Generalizes the Sparse Voxel Octree (SVO) structure into a directed acyclic graph to improve memory efficiency by eliminating structural redundancy. When measured memory requirements are high, the structure can be used as a deferred or disk-based storage solution for far levels.

### [Tree64](3486-tree64.md)
A sparse voxel tree data structure with a 4³ (64-way) branching factor, also known as a contree. It achieves this by storing only existing children via a bitmask, resulting in a compact 12-byte node layout. It is used for real-time ray tracing of large voxel scenes, offering significantly lower memory consumption than Sparse Voxel Octrees (SVOs). It builds on [Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)](4139-tree-based-structures-octree-pointer-tree-sparse-voxel-dag.md) and differs from siblings like [Compact pointer tree](844-compact-pointer-tree.md) and [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by using a fixed 4×4×4 block subdivision with bitmask-driven traversal rather than pointer arrays or subtree merging [G].

### [Span Space Tree](4379-span-space-tree.md)
A hierarchical data structure designed to manage scene complexity and accelerate isosurface extraction for large volume datasets. It refines the interval tree concept to efficiently identify active cells intersecting a specific isovalue by mapping volume data into a 2D span-space representation. It is distinct from its siblings in the tree-based structures family by focusing on the value domain (minimum and maximum scalar values per cell) rather than purely spatial occupancy.

### [Sparse Voxel Tree (SVO Tree)](4983-sparse-voxel-tree-svo-tree.md)
A hierarchical data structure for representing sparse volumetric data, typically using an octree topology where each internal node has 8 children. It solves the memory inefficiency of dense 3D grids by storing data only in leaf nodes where geometry or density exists, allowing ray marching to skip empty space efficiently. Unlike dense grids which require $O(N^3)$ memory, SVOs adapt resolution to local detail, storing only non-empty leaves. OpenVDB popularized this structure, drawing inspiration from B+ trees used in databases.

### [Vector-based Octree Storage](6859-vector-based-octree-storage.md)
Packs sparse octree node geometry and branching flags into fixed-size floating-point vectors to reduce memory overhead. It explicitly stores node centers and child masks in vector components rather than deriving positions from traversal depth or using separate pointer fields.

### [NerfTree](7559-nerftree.md)
A two-level sparse voxel structure designed to accelerate the training and inference of Neural Radiance Fields (NeRF) by localizing geometry and radiance estimation to surface-adjacent regions. It distinguishes itself from standard NeRF and other sparse methods by explicitly decoupling coarse geometry caching from fine radiance refinement using a fixed two-level octree hierarchy.

### [Adaptively Sampled Distance Fields](7773-adaptively-sampled-distance-fields.md)
A hierarchical data structure for representing 3D shapes and vector outlines by storing signed distance fields in an adaptive spatial hierarchy. Unlike traditional binary-valued trees that store discrete occupancy bits, ADFs store continuous distance values, allowing the representation to exploit the smoothness of shape boundaries. This approach solves the problem of efficiently encoding complex vector outlines and 3D shapes with high geometric accuracy while supporting resolution-independent operations such as antialiasing and magnification. It sets itself apart from traditional binary-valued trees by storing scalar distance metrics rather than binary data, enabling precise zero-set extraction for shape boundaries.

### [Sparse Octree Terrain Representation](8349-sparse-octree-terrain-representation.md)
Replaces dense heightmap diffusion with a sparse octree structure that stores only occupied voxels, aligning with the Voxy schema to avoid wasting compute on empty cells. It operates exclusively over the occupied $8 \times 8$ patch surface rather than diffusing all $256$ values of a full $16 \times 16$ heightmap.

### [Traversal Acceleration](10779-traversal-acceleration.md)
Refers to techniques that optimize the navigation of hierarchical volume data structures (such as octrees) to skip empty or homogeneous regions, thereby reducing the computational cost of ray casting, surface extraction, and shadow ray calculations. It sets itself apart from sibling articles by focusing specifically on the query and navigation logic (e.g., space leaping, bounding box tests) rather than the storage format (e.g., implicit storage, vector-based storage) or the construction algorithm (e.g., JITTree construction) [G].

### [RBF Volume Encoding and Adaptive Octree Spatial Decomposition](14683-rbf-volume-encoding-and-adaptive-octree-spatial-decompositio.md)
Encodes volumetric scalar data as a weighted sum of Radial Basis Functions (RBFs) to eliminate the need for large computational grids. It uses an adaptive octree to store lists of relevant basis functions per spatial region, reducing the evaluation count during rendering. It builds on [Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)](4139-tree-based-structures-octree-pointer-tree-sparse-voxel-dag.md).

### [Sparse Voxel Octree Ray Tracing with Heterogeneous Refraction](16978-sparse-voxel-octree-ray-tracing-with-heterogeneous-refractio.md)
A real-time GPU ray tracing method that represents volumes as a sparse voxel octree and bends light through see-through objects with spatially varying indices of refraction. It differs from standard sparse voxel renderers by storing per-voxel index of refraction and reflectivity, enabling heterogeneous refraction where light bends at every voxel boundary with a different IOR, rather than treating the volume as a homogeneous medium.

### [TSDF-to-Opacity Pruning](18607-tsdf-to-opacity-pruning.md)
Converts signed distance field (TSDF) values into volumetric opacity and removes voxels below a predefined threshold. It reduces the number of voxels rendered, which can approximately double the frame rate in bounded scenes.

### [JiTTree Construction](20217-jittree-construction.md)
A method for generating GPU-executable code from a hierarchical volume representation to optimize traversal and data access for sparse volumetric datasets. It solves the problem of inefficient memory access and branch divergence in traditional sparse voxel structures by unrolling the tree traversal logic into a single, optimized kernel at runtime. The generated code contains explicit coordinate comparison statements for internal nodes and direct pointer-based volume bricking for leaf nodes.

### [Leaf Octree for Iso Mesh](21159-leaf-octree-for-iso-mesh.md)
A compact spatial data structure for storing iso-surface mesh elements (quads and points) in octree leaf nodes, using a 30-bit index and 1-bit flags per node entry. It differs from general volume octrees by storing explicit mesh primitives rather than scalar field values, and from standard pointer trees by using a fixed 32-bit node layout that eliminates pointer indirection for leaf data.

### [Brick-based structures](21349-brick-based-structures.md)
Sparse volume representations that organize data into fixed-size cubic blocks ("bricks") rather than variable-sized tree nodes [G]. This approach balances memory efficiency and real-time constructibility.

### [Voxel simplification and LOD](22459-voxel-simplification-and-lod.md)
Methods reduce the memory footprint and rendering cost of volumetric data by constructing hierarchical representations where coarser levels approximate finer details [G]. This family solves the problem of managing large-scale or high-resolution volumetric datasets by enabling efficient traversal and rendering based on viewer distance or error constraints [G]. It is distinct from sibling methods like [Compact pointer tree](844-compact-pointer-tree.md) or [Implicit Octree Storage](939-implicit-octree-storage.md) by explicitly focusing on the simplification of voxel values or geometry to achieve Level-of-Detail (LOD) transitions, rather than solely optimizing storage layout or traversal speed [G].

### Dynamic Adaptive Octree Grid (DAOG)
- **Definition:** A voxel representation structure that offers significant memory savings compared to Regular Grid and standard Octree, allowing representation of large surfaces with little space [S1, unofficial].
- **Metrics:** For a $1024 \times 1024 \times 1024$ Cornell Box model: Regular Grid uses 1048576 KB, Octree uses 158087 KB, DAOG uses 269 KB [S1, unofficial]. For a Batman model: Regular Grid uses 1048576 KB, Octree uses 106303 KB, DAOG uses 813 KB [S1, unofficial]. Construction time for Cornell Box: Octree takes 5.153s, DAOG takes 67.680s, DAOG serialized takes 0.142ms [S1, unofficial].

### Tensor Approximation Rendering
- **Definition:** Rendering method using tensor approximation combined with a multiresolution octree hierarchy, decompressing the full working set before rendering [S2].
- **Steps:** Reconstruction is based on the Tucker formulation. Implement tensor times matrix (TTM) multiplications [G]. GPU Kernel: Each kernel thread decompresses one voxel [S2].
- **Formula:** Computational complexity per voxel: $O(M)$, where $M$ is the rank. This grows linearly with $M$, instead of $O(M^3)$ [S2].
- **Comparison:** Differs from naive tensor reconstruction by reducing complexity from cubic to linear in rank $M$ via optimized kernel threading [S2].
- **Usage:** Proposed by Suter et al. [SIM*11] [S2].

### Sparse Octree with Interval Evaluation
- **Definition:** An optimization for volume rendering/meshing that uses a sparse octree and interval arithmetic to quickly discard large empty or full regions, reducing the number of cubes evaluated [S3, unofficial].
- **Parameter:** Bounding volume: The voxel evaluation bounding volume must be large enough to encompass the entire object, otherwise the output mesh is truncated [S3, unofficial].

### Sparse Spatial Octree
- **Definition:** A pointer-based Sparse Spatial Octree optimized for volumetric data such as entity trails and scent fields, featuring efficient storage via recursive subdivision for fine resolution in active areas while remaining memory-sparse [S4, unofficial].
- **Steps:** Diffusion: Spreads density between neighboring voxels. Decay: Fades density over time. Drift: Simulates uniform environmental motion (e.g., wind) by shifting the octree's world-space reference frame in $O(1)$ time [G]. Gradient Following: Enables entities to navigate using the density field's gradient, supporting ant-colony-style behaviors [G]. Pruning Optimization: Internal nodes store the maximum density of their children, preventing dilution and ensuring correct hierarchical traversal even for faint trails [S4, unofficial].
- **Code:** Added `SpatialOctree` class in `include/spatial_octree.h` and `src/spatial_octree.cpp`. Supported density deposition, sampling, and gradient calculation [G]. Implemented physics updates: diffusion (neighbor redistribution), decay, and $O(1)$ drift [G]. Ensured `SpatialOctree` uses robust density pruning and subdivision logic [S4, unofficial].

### Sparse Voxel DAG Chunk
- **Definition:** A technique to reduce memory access bottlenecks in SVDAG ray marching by dividing the open-world map into axis-aligned cubic regions (chunks) of size $C^3$, each maintaining a resolution of $256^3$ voxels and its own SVDAG, rather than using a single deep SVDAG for the entire scene [S5].
- **Parameter:** Chunk resolution: Each chunk maintains a resolution of $256^3$ voxels [S5].

### Octree Geometric Compression
- **Definition:** Using octrees to compress the geometric structure, specifically the 3D positions of Gaussians [S6].

### Balanced Gaussian Search Structure (BVH)
- **Definition:** Builds a balanced search structure over Gaussian splats for efficient spatial queries during voxelization [S7, unofficial].

### 3D Dyadic Tree Structure
- **Definition:** A 3D Dyadic Tree Structure that represents the direct related 2D Dyadic decomposition [S8].
- **Pitfall:** The system offering an alternate level clustering system is not scalable and does not offer a good centralized perspective because the nature of the image is not predictable [S8].

## Background
Tree-based structures solve the problem of storing and accessing extremely large, sparse 3D datasets (such as fluid simulations) by allocating memory only for non-empty regions [S3, S1, unofficial]. They are used in volume rendering, meshing, and scientific visualization [G]. Not given in the sources.

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] 2025-03-24, https://incoherency.co.uk/notes/20250324.html, fetched 2026-10-30 (unofficial)
[S4] Sparse Spatial Octree for Trails and Diffusion, https://github.com/ricecake/boidsish/pull/7, fetched 2026-10-26 (unofficial)
[S5] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S6] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S7] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
[S8] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
