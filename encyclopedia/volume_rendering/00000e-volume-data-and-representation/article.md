# Volume data and representation


## Overview
Volume data and representation defines how continuous physical fields or discrete scalar/vector values are discretized, stored, and accessed for volume rendering [G]. It solves the fundamental problem of mapping infinite or massive continuous domains into finite memory structures that support efficient ray traversal, interpolation, and shading [G]. Unlike [Producing volume data](11-producing-volume-data.md) which focuses on acquisition, or [Image-order rendering](16-image-order-rendering.md) which focuses on pixel accumulation, representation focuses on the spatial organization and data layout [G]. The choice of representation dictates the trade-offs between memory footprint, access latency, interpolation accuracy, and support for adaptive resolution [G].

## Shared principles
All volume representations share the goal of approximating a continuous field $f(\mathbf{x})$ over a domain $\Omega$ using a discrete set of parameters [G]. The core mechanism involves three steps: discretization, storage, and query [G].

1. **Discretization:** The domain $\Omega$ is partitioned into elements (voxels, cells, or basis function supports) [G].
2. **Storage:** The attributes are stored in a memory hierarchy [G].
3. **Query:** During rendering, rays sample the field at arbitrary points $\mathbf{x}$ [G].

The mathematical foundation relies on the approximation error $\epsilon = \| f(\mathbf{x}) - I(\mathbf{x}) \|$ [G]. This error depends on the grid spacing, the order of the interpolation kernel, and the smoothness of the underlying field [G].

## Subtopics

### [Dense grids and memory layout](3-dense-grids-and-memory-layout.md)
Dense grids store volumetric data in a fixed, regular lattice where every position in the domain $\Omega$ maps to a memory location, ensuring $O(1)$ spatial access at the cost of allocating memory for empty space. Unlike sparse structures that discard empty regions, dense grids prioritize computational simplicity and cache locality for fully occupied or high-density domains. This family encompasses the fundamental storage format upon which optimizations like compression, spatial indexing, and brick-based caching are built [G].

### [Compression](4-compression.md)
Compression reduces the memory footprint and transmission bandwidth of volumetric datasets by exploiting spatial redundancy, sparsity, or statistical regularities, enabling the visualization of data that exceeds available hardware resources [G]. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which focuses on spatial organization for access speed, or [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md) which focuses on hierarchical representation for adaptive rendering, compression specifically targets the reduction of bit-depth or data volume, often introducing decoding latency or reconstruction artifacts [G].

### [Multiresolution and level of detail](7-multiresolution-and-level-of-detail.md)
Multiresolution and level of detail (LOD) techniques manage volumetric data at varying spatial resolutions to balance rendering fidelity against memory and computational constraints. Multiresolution representations provide a simple hierarchical framework for interpreting image information, allowing the most economical resolution to be used for each feature. At different resolutions, details characterize different physical structures, making hierarchical structures more explicit. At a coarse resolution, details correspond to larger structures that provide image context, making it natural to analyze content at coarse resolution first and gradually increase it. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which focuses on static storage, or [Compression](4-compression.md) which focuses on bitstream efficiency, this family focuses on the structural hierarchy and dynamic selection of resolution levels during rendering.

### [Out-of-core, streaming and distributed data](8-out-of-core-streaming-and-distributed-data.md)
This family addresses the rendering of volumetric datasets that exceed the capacity of a single machine's memory or computational resources by partitioning data across storage hierarchies, networked clusters, or time. It solves the bottleneck where static in-core representations fail for massive scientific or medical volumes, enabling interactive visualization of data ranging from gigabytes to petabytes. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which optimizes fit within available RAM, or [Compression](4-compression.md) which reduces size but often requires full loading, these methods manage data residency dynamically, streaming only the necessary subsets to the renderer.

### [Non-regular volumes](9-non-regular-volumes.md)
Non-regular volumes represent volumetric data where the domain is discretized into elements (tetrahedra, hexahedra, or arbitrary polyhedra) with arbitrary vertex positions, rather than a regular lattice. Irregular gridded data come in a large variety, including curvilinear data or unstructured (scattered) data, where no explicit connectivity is defined between cells. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which assumes uniform spacing, non-regular methods must handle arbitrary connectivity, local refinement, and complex element shapes, requiring specialized ray-element intersection and interpolation routines [G].

### [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md)
Neural and primitive-based representations define continuous volumetric fields using neural networks or parameterized primitives rather than explicit voxel grids. They solve the memory scaling and discretization artifacts inherent in grid-based methods by providing infinite-resolution reconstruction with constant memory footprint relative to spatial resolution. Unlike sibling methods like [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which store values in fixed memory structures, these methods store parameters (weights or primitive attributes) and evaluate the field on demand [G].

## Background
The concept of volume data representation originated with the development of medical imaging technologies such as CT and MRI in the 1970s and 1980s, which produced regular 3D grids of voxel data [G]. Early volume rendering algorithms, such as those by Levoy, relied heavily on dense grid storage due to the regularity of the data and the simplicity of linear interpolation [G]. As data sizes grew with high-resolution scientific simulations, the limitations of dense grids (memory consumption) led to the development of sparse structures, compression, and multiresolution techniques [G]. The recent advent of neural rendering has introduced implicit representations, shifting the paradigm from explicit storage to parametric function approximation [G].

## Sources
Not given in the sources.
