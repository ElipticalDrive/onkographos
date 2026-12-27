# Volume data and representation
## Overview
Volume data and representation defines how continuous volumetric fields are discretized, stored, and accessed for rendering or analysis [G]. It solves the fundamental problem of mapping infinite 3D space and continuous physical properties into finite, computable memory structures [G]. This family is distinguished from [Image-order rendering](16-image-order-rendering.md) and [Object-order rendering](22-object-ordering.md) by focusing on the data storage layer rather than the sampling or traversal algorithm, and from [Producing volume data](11-producing-volume-data.md) by focusing on the static or dynamic representation rather than the acquisition pipeline [G].

## Shared principles
All volume representations share the goal of approximating a continuous scalar or vector field $f: \mathbb{R}^3 \rightarrow \mathbb{R}^k$ using a finite set of parameters [G]. The core challenge is balancing three competing constraints: memory footprint, spatial resolution (accuracy), and access speed (latency) [G].
1. **Discretization:** The continuous domain $\Omega$ is mapped to a discrete set of indices or parameters. This involves defining a coordinate system (Cartesian, spherical, etc.) and a sampling strategy (uniform, adaptive, or implicit) [G].
2. **Interpolation/Query:** To evaluate the field at arbitrary points (e.g., ray origins), the representation must support interpolation. The choice of basis functions (nearest-neighbor, trilinear, higher-order splines) determines the smoothness and computational cost of queries [G].
3. **Memory Hierarchy:** Representations are optimized for specific memory hierarchies. Some prioritize cache locality (dense grids), others prioritize sparsity (sparse structures), and others prioritize compression ratios (neural or transform-based) [G].

## Subtopics

### [Dense grids and memory layout](3-dense-grids-and-memory-layout.md)
Dense grids store volumetric data in a fixed, regular lattice where every position in the domain $\Omega$ maps to a memory location, ensuring $O(1)$ spatial access at the cost of allocating memory for empty space. Unlike sparse structures that discard empty regions, dense grids prioritize computational simplicity and cache locality for fully occupied or high-density domains. Choose this method when computational simplicity and cache locality are critical for fully occupied or high-density domains.

### [Compression](4-compression.md)
Compression reduces the memory footprint and transmission bandwidth of volumetric datasets by exploiting spatial redundancy, statistical regularities, or structural sparsity [G]. It solves the bottleneck where large-scale volumes exceed available GPU memory or I/O bandwidth [G]. What sets this family apart from [Sparse structures](5-sparse-structures.md) (which organize empty space) and [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md) (which decorrelate via linear bases) is the broad spectrum of techniques ranging from lossless entropy coding to lossy quantization and geometric deformation, often tailored to specific data types like scalar fields, segmentation masks, or neural representations [G]. Choose this method when large-scale volumes exceed available GPU memory or I/O bandwidth.

### [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md)
Multiresolution and level of detail (LOD) techniques manage volumetric data at varying spatial resolutions to balance rendering fidelity against memory and computational constraints. By representing data hierarchically, these methods allow the renderer to select the most economical resolution for each feature or viewing distance, making hierarchical structures explicit and efficient. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which focuses on static storage, or [Compression](4-compression.md) which focuses on bitstream efficiency, this family focuses on the structural hierarchy and dynamic selection of resolution levels during rendering. Choose this method when rendering fidelity must adapt to viewing distance or hardware constraints.

### [Out-of-core, streaming and distributed data](8-out-of-core-streaming-and-distributed-data.md)
This family addresses the rendering of volumetric datasets that exceed the capacity of a single machine's memory or computational resources by partitioning data across storage hierarchies, networked clusters, or time. It solves the bottleneck where static in-core representations fail for massive scientific or medical volumes, enabling interactive visualization of data ranging from gigabytes to petabytes. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which optimizes fit within available RAM, or [Compression](4-compression.md) which reduces size but often requires full loading, these methods manage data residency dynamically, streaming only the necessary subsets to the renderer. Choose this method when datasets exceed single-machine memory or require interactive visualization of petabyte-scale data.

### [Non-regular volumes](9-non-regular-volumes.md)
Non-regular volumes represent volumetric data where the domain is discretized into elements (tetrahedra, hexahedra, or arbitrary polyhedra) with arbitrary vertex positions, rather than a regular lattice. Irregular gridded data come in a large variety, including curvilinear data or unstructured (scattered) data, where no explicit connectivity is defined between cells. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which assumes uniform spacing, non-regular methods must handle arbitrary connectivity, local refinement, and complex element shapes, requiring specialized ray-element intersection and interpolation routines [G]. Choose this method when the domain requires arbitrary connectivity, local refinement, or complex element shapes.

### [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md)
Neural and primitive-based representations define volumetric scene functions $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using neural networks or parameterized primitives instead of explicit voxel grids. This approach solves the memory scaling and discretization artifacts inherent in grid-based methods by providing an infinite-resolution, compact implicit representation [G]. Unlike siblings like [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which store values at fixed lattice points, these methods rely on the non-linear interpolation capacity of network weights or the analytic integration of primitives to store scene information [G]. Choose this method when compact, differentiable representations and novel view synthesis are required.

## Background
Not given in the sources.

## Sources
Not given in the sources.
