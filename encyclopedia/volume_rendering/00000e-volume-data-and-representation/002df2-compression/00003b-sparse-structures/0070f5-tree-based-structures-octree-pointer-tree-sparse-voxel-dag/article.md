# Tree-based structures (Octree, Pointer Tree, Sparse Voxel DAG)


## Overview
Tree-based structures address the memory inefficiency of dense 3D grids by recursively subdividing the spatial domain, storing data only in active regions [S1, S3, unofficial]. This adaptive resolution allows ray marching to skip empty space efficiently, reducing memory footprint from $O(N^3)$ to $O(k)$ where $k$ is the number of active voxels [S3, unofficial]. Unlike siblings like [Hash Grids](936-hash-grids.md) which use flat hashing, or [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) which uses fixed blocks, this family relies on explicit or implicit hierarchical pointers to navigate variable-depth trees [G].

## Shared principles
All children in this family share the following core mechanisms:
1. **Hierarchical Subdivision:** The 3D domain is recursively divided into sub-volumes (typically octants for octrees, or other branching factors like 64 for Tree64) [G]. Each internal node represents a bounding box, and its children represent the sub-regions [G].
2. **Sparsity via Null Nodes:** Empty or homogeneous regions are represented by null pointers or absence of child nodes, rather than storing zero-value data [G].
3. **Adaptive Resolution:** The depth of the tree is determined by the local detail of the data [G]. Fine details are stored in deep leaves, while large empty areas are represented by shallow internal nodes [G].
4. **Coordinate Mapping:** Spatial positions are mapped to tree paths using coordinate encoding (e.g., Morton/Z-order codes) or relative offsets, enabling traversal from root to leaf based on input ray or query coordinates [G].

## Subtopics

### [Compact pointer tree](844-compact-pointer-tree.md)
Uses compact 8-bit relative pointers and wavelet reconstruction for extreme compression of terabyte-scale RGBA data [G].

### [Implicit Octree Storage](939-implicit-octree-storage.md)
Serializes the tree hierarchy into a linear array using deterministic ordering to eliminate pointer overhead [G].

### [Implicit Octree Traversal](1220-implicit-octree-traversal.md)
Extracts isosurfaces by traversing Morton-coded leaves and invoking callbacks for 2x2x2 cubes [G].

### [OpenVDB (VDB)](1508-openvdb-vdb.md)
Industry standard shallow B+tree-like structure with large variable branching factors for constant-time random access [G].

### [Time-Variant Volume Rendering with Octrees](2232-time-variant-volume-rendering-with-octrees.md)
Stores compressed time sequences in CPU memory to overcome GPU VRAM limits [G].

### [Sparse Voxel DAGs](2791-sparse-voxel-dags.md)
Generalizes SVOs into a directed acyclic graph to eliminate structural redundancy via subtree merging [G].

### [Tree64](3486-tree64.md)
4³ (64-way) branching factor with bitmask-driven traversal for real-time ray tracing [G].

### [Span Space Tree](4379-span-space-tree.md)
Focuses on the value domain (min/max scalar values) rather than spatial occupancy to accelerate isosurface extraction [G].

### [Sparse Voxel Tree (SVO Tree)](4983-sparse-voxel-tree-svo-tree.md)
Standard hierarchical octree topology storing data only in non-empty leaves [G].

### [Vector-based Octree Storage](6859-vector-based-octree-storage.md)
Packs node geometry and branching flags into fixed-size floating-point vectors [G].

### [NerfTree](7559-nerftree.md)
Two-level sparse voxel structure decoupling coarse geometry caching from fine radiance refinement for NeRF [G].

### [Adaptively Sampled Distance Fields](7773-adaptively-sampled-distance-fields.md)
Stores continuous signed distance values instead of binary occupancy to preserve shape boundaries [G].

### [Sparse Octree Terrain Representation](8349-sparse-octree-terrain-representation.md)
Replaces dense heightmaps with sparse occupied voxels for terrain generation [G].

### [Traversal Acceleration](10779-traversal-acceleration.md)
Optimizes navigation logic (space leaping, bounding box tests) to skip empty regions [G].

### [RBF Volume Encoding and Adaptive Octree Spatial Decomposition](14683-rbf-volume-encoding-and-adaptive-octree-spatial-decompositio.md)
Encodes scalar data as weighted Radial Basis Functions stored in adaptive octree cells [G].

### [Sparse Voxel Octree Ray Tracing with Heterogeneous Refraction](16978-sparse-voxel-octree-ray-tracing-with-heterogeneous-refractio.md)
Stores per-voxel index of refraction for spatially varying light bending [G].

### [TSDF-to-Opacity Pruning](18607-tsdf-to-opacity-pruning.md)
Converts TSDF values to opacity and prunes voxels below a threshold to reduce rendering cost [G].

### [JiTTree Construction](20217-jittree-construction.md)
Generates GPU-executable code from hierarchical representations to optimize traversal [G].

### [Leaf Octree for Iso Mesh](21159-leaf-octree-for-iso-mesh.md)
Stores explicit mesh primitives (quads/points) in octree leaf nodes [G].

### [Brick-based structures](21349-brick-based-structures.md)
Organizes data into fixed-size cubic blocks ("bricks") rather than variable-sized nodes [G].

### [Voxel simplification and LOD](22459-voxel-simplification-and-lod.md)
Reduces memory footprint by aggregating fine-grained voxels into coarser levels [G].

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
Tree-based structures solve the problem of storing and accessing extremely large, sparse 3D datasets (such as fluid simulations) by allocating memory only for non-empty regions [S3, unofficial][S1, unofficial]. They are used in volume rendering, meshing, and scientific visualization [G]. Not given in the sources.

## Sources
[S1] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S2] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] 2025-03-24, https://incoherency.co.uk/notes/20250324.html, fetched 2026-10-30 (unofficial)
[S4] Sparse Spatial Octree for Trails and Diffusion, https://github.com/ricecake/boidsish/pull/7, fetched 2026-10-26 (unofficial)
[S5] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S6] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S7] feat(collision): add compact GPU voxelization and pair export, https://github.com/MrNeRF/LichtFeld-Studio/pull/3789, fetched 2026-10-26 (unofficial)
[S8] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
