# Spatial Indexing and Ordering
## Overview
Spatial Indexing and Ordering maps multi-dimensional spatial coordinates (and optionally discrete attributes) into one-dimensional linear indices to optimize memory access patterns and cache locality in dense volume grids [G]. It solves the problem of scattered memory access inherent in multi-dimensional array traversal by ensuring that geometrically adjacent points have close linear indices [G]. This family is distinct from sparse indexing (e.g., [Sparse Voxel Data Structures](21071-sparse-voxel-data-structures.md)) as it operates on dense, regular grids, and from pure storage formats (e.g., [IDX Multiresolution File Format](17942-idx-multiresolution-file-format.md)) by focusing on the algorithmic transformation of coordinates rather than file layout alone [G].

## Shared principles
All spatial indexing and ordering methods in this family share the following mechanisms:

1.  **Coordinate Linearization:** Multi-dimensional integer coordinates $(c_0, c_1, \dots, c_{n-1})$ are mapped to a single 1D integer index $I$ [G].
2.  **Space-Filling Curves (SFC):** The most common technique for linearization is the use of Space-Filling Curves, specifically the Z-order (Morton) curve and the Hilbert curve [G].
3.  **Bitwise Interleaving (Z-Order):** The Z-order curve is implemented by interleaving the bits of the coordinate components [G].
4.  **Row-Major Stride (Arithmetic):** For simple dense grids without reordering, linear indexing uses arithmetic strides based on grid dimensions [G].
5.  **Inverse Mapping:** Decoding the linear index back to spatial coordinates is supported via bitwise extraction (for SFCs) or integer division/modulo (for arithmetic strides) [G].

## Subtopics

### [Grid Density Data Structure](998-grid-density-data-structure.md)
Represents a volumetric scalar field as a dense, axis-aligned 3D array of voxels. It provides $O(1)$ direct memory access to any voxel, avoiding the indirection overhead of sparse structures. Unlike sparse alternatives which offer memory efficiency and bounding box culling but slower sampling, dense grids trade higher memory consumption for faster sampling speeds and the ability to easily store precomputed auxiliary data (e.g., lighting). It uses standard row-major arithmetic indexing.

### [Morton Code Encoding/Decoding](1700-morton-code-encoding-decoding.md)
A method to rearrange voxels from an $n$-dimensional regular grid into a linear 1D form using the Morton Space Filling Curve (MSFC), also known as the Z-order curve. It converts multi-dimensional integer coordinates into a single 1D Morton index by interleaving their binary representations, thereby preserving spatial locality such that geometrically adjacent points have close linear indices. This ordering reduces the number of disk seek operations required to access subsets of data with similar properties, as indices are sorted by value and similar data points are placed contiguously in memory or on disk. It builds on the parent principle of space-filling curves to optimize cache performance [G].

### [Voxel Grid Indexing](1719-voxel-grid-indexing.md)
Maps 3D voxel coordinates $(i, j, k)$ to a 1D linear memory index to facilitate storage in contiguous arrays. It solves the problem of translating logical spatial positions into physical memory offsets for dense grids, which provide the fastest possible query performance via simple arithmetic operations. It supports optional padding for boundary handling to simplify neighbor access without explicit clamping checks.

### [Z-Order and Hilbert Encoding/Decoding](3013-z-order-and-hilbert-encoding-decoding.md)
Z-Order (Morton) and Hilbert encoding convert $N$-dimensional spatial coordinates into a 1D linear index using space-filling curves to preserve spatial locality [G]. They solve the problem of scattered memory access in dense grids by ensuring that points close in Euclidean distance have close linear indices, optimizing cache performance compared to arithmetic strides [G]. Z-order uses bit-interleaving for $O(1)$ computation, while Hilbert uses recursive traversal to minimize the maximum distance between adjacent indices [G]. CPU and CUDA implementations exist for serialization and sorting.

### [Spatial Indexing and Compound Ordering](3096-spatial-indexing-and-compound-ordering.md)
Maps multidimensional data, combining spatial coordinates with discrete non-spatial dimensions (e.g., time, channel), into a 1D linear array to optimize cache locality and network fetching. It solves the problem of poor spatial coherence in multidimensional datasets by hierarchically sorting elements: first by discrete non-spatial coordinates, and then by a space-filling curve (SFC) index within each discrete slice. Unlike standard Morton or Hilbert encoding that only handles spatial coordinates, this method structures data so that contiguous memory blocks correspond to both spatial proximity and discrete slice membership, enabling efficient range queries for specific time steps or channels.

### [Bucket-based Spatial Indexing](12914-bucket-based-spatial-indexing.md)
Maps 3D primitives to a 3D grid of buckets using bounding box indices, enabling fast spatial queries during rendering by iterating only over relevant buckets. It is used for rendering primitives rather than dense scalar fields, allowing for efficient culling of non-intersecting geometry.

### [IDX Multiresolution File Format](17942-idx-multiresolution-file-format.md)
IDX is a hierarchical multiresolution data format designed for fast, efficient, and cache-oblivious access to large-scale scientific datasets. It solves the problem of high-latency I/O in interactive visualization by enabling progressive access from coarse to fine resolutions without storing redundant data for different levels. Unlike classical database approaches that use standard Z-order indexing, IDX utilizes a specific Hierarchical Z (HZ) order that allows conversion via simple bit-string manipulations and ensures data locality independent of out-of-core block structures.

### Block ID Assignment for Composite Time Ordering
- **Definition:** An algorithm to assign unique integer IDs to data blocks to determine the rendering/compositing order, ensuring correct depth ordering during parallel volume rendering [S1, unofficial].
- **Steps:** Assign a unique ID to each block during the data division phase to determine the correct spatial order for compositing [S1, unofficial]. The ID assignment starts at $(0,0,0)$ with ID 1, then increments along the X axis, then Y, then Z [S1, unofficial]. Use these IDs to sort the returned partial images from processors before compositing them into the final image [S1, unofficial]. Start from block at coordinates $(0, 0, 0)$ and assign it an ID of 1 [S1, unofficial]. Iterate through blocks in the x-direction, incrementing the ID by 1 for each subsequent block, until no more blocks exist in the current y-z plane [S1, unofficial]. Reset x to 0, increment y to the next block, and repeat the x-direction iteration until the entire y-dimension is covered [S1, unofficial]. Reset x and y to 0, increment z to the next block, and repeat the process until all blocks in the 3D grid have an ID [S1, unofficial]. Assign each partial image the ID corresponding to its source data block for composite time ordering [S1, unofficial].

### Spatial vs Data Domain Indexed Point Computation
- **Definition:** Two variants for computing indexed points: Spatial domain computation (filters out false positives outside spatial neighborhoods) and Data domain computation (creates more spread-out signatures) [S2].
- **Pitfall:** Data domain computation creates signatures that are more spread-out, selecting more noisy volume samples which are false positives [S2].
- **Comparison:** Spatial domain computation is more reliable and robust for data with spatial embedding, whereas data domain computation introduces more noisy volume samples (false positives) [S2].

### Spatial Extents Optimization
- **Definition:** An optimization using spatial extents meta-data to reduce the amount of data processed, specifically limiting patches processed to those that intersect a slice when rendering a slice of a three-dimensional data set [S3, unofficial].
- **Comparison:** This functionality is difficult to implement in a richly featured, module based framework, enabled by the contract methodology described in Childs et al. (2005) [S3, unofficial].

## Background
Block ID assignment algorithms were developed to handle the compositing order of partial images generated from subdivided data blocks in parallel volume rendering [S1, unofficial]. Spatial vs. data domain indexed point computation variants were introduced to handle local correlation computation, with spatial domain computation filtering out false positives outside spatial neighborhoods [S2]. Spatial extents optimization uses metadata to reduce processed data by limiting patches to those intersecting a slice during rendering [S3, unofficial].

## Sources
[S1] Volume visualization of time-varying data using parallel, multiresolution and adaptive-resolution techniques, https://scholars.unh.edu/cgi/viewcontent.cgi?article=1245&context=thesis, fetched 2026-10-27 (unofficial)
[S2] Continuous Indexed Points for Multivariate Volume Visualization, https://doi.org/10.26599/cvm.2025.9450496, fetched 2026-10-26
[S3] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
