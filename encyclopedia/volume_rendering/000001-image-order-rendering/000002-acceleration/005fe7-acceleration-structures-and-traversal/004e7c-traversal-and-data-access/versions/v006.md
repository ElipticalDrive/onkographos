# Traversal and Data Access


## Overview
Traversal and Data Access determines the sequence of data elements (voxels, cells, or bricks) intersected by a ray and retrieves values from those elements [G]. This family solves the performance bottleneck of processing every data element along a ray regardless of transparency or redundancy [G]. It sets itself apart from siblings like [Acceleration Structure Rebuild](3266-acceleration-structure-rebuild.md) and [Empty Space Skipping via Acceleration Structures](17387-empty-space-skipping-via-acceleration-structures.md) by focusing on the specific mechanics of stepping through the volume data structure—whether via sweep planes, hierarchical skips, or coherence prediction—rather than structure management or empty-space culling [G].

## Shared principles
Builds on [Acceleration Structures and Traversal](18004-acceleration-structures-and-traversal.md) [G]. The core mechanism shared by all children is the determination of the sequence of data elements intersected by a ray, and the retrieval of values from those elements [G]. This involves: (1) Path Parameterization: Representing the ray as $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ and computing intersection intervals $[t_{\text{entry}}, t_{\text{exit}}]$ with data boundaries [G]. (2) Coordinate Mapping: Transforming the continuous ray parameter $t$ into discrete data indices (e.g., voxel coordinates, cell IDs, or brick IDs) [G]. (3) Data Retrieval: Fetching the value at the mapped index from the appropriate memory structure (texture, buffer, or mesh) [G]. Mathematically, for a uniform grid, this is often a Digital Differential Analyzer (DDA) step [G]. For irregular grids, it involves explicit boundary intersection tests [G]. For hierarchical data, it involves Level of Detail (LoD) selection and cache residency checks [G].

## Subtopics

### [Lazy Sweep Ray Casting](1649-lazy-sweep-ray-casting.md)
A hybrid rendering algorithm for unstructured polyhedral grids that uses a sweep plane orthogonal to the view to process cells in 2D, avoiding scan-plane buffer discretization [G]. It sets itself apart from [Span-Buffer Ray-Casting](23259-span-buffer-ray-casting.md) by using an object-then-image traversal that maintains image-space coherency without discretization artifacts [G]. Choose this for grids with large cell-size variation.

### [Ray-guided volume rendering with missing brick reporting](2815-ray-guided-volume-rendering-with-missing-brick-reporting.md)
An out-of-core rendering technique that dynamically determines the working set during ray-casting, streaming only bricks actually accessed by rays [G]. It sets itself apart from methods that estimate working sets conservatively by minimizing memory utilization and reporting missing bricks on the GPU for subsequent loading [G]. Choose this for large-scale volume rendering to avoid memory bottlenecks.

### [Adaptive Depth Sampling with Voxel Layer Alignment](11257-adaptive-depth-sampling-with-voxel-layer-alignment.md)
An acceleration technique that aligns sample points with voxel layers to enable bilinear interpolation, while skipping intermediate samples via adaptive depth sampling [G]. It sets itself apart from standard trilinear interpolation by exploiting ray direction to align samples with layers, allowing bilinear interpolation for half the points [G]. Choose this to reduce interpolation costs on regular grids.

### [Optimized Ray Casting](11373-optimized-ray-casting.md)
A volume rendering algorithm that accelerates image-order rendering by combining hierarchical octree data structures with adaptive image sampling and early ray termination [G]. It sets itself apart from [Lazy Sweep Ray Casting](1649-lazy-sweep-ray-casting.md) by using explicit octree traversal to skip transparent regions rather than relying on sweep-line methods [G]. Choose this for hierarchical regular grids with high transparency.

### [Prediction Buffer Voxel Traversal](13167-prediction-buffer-voxel-traversal.md)
A GPU-accelerated dataset traversal technique that exploits frame-to-frame coherence during camera rotation to accelerate isosurface volume rendering [G]. It sets itself apart from C-buffer or image cache techniques by storing depth distances in a prediction buffer designed for high-performance GPU parallelism [G]. Choose this for interactive isosurface rendering with rotating cameras.

### [Wave Surfing Optimisations](13513-wave-surfing-optimisations.md)
A technique for accelerating the rendering of 3D landscapes by reducing computation time in the rendering loop when the landscape is flat, specifically by minimizing interpolation overhead [G]. It sets itself apart from standard 3D volume rendering acceleration structures by operating directly on a 2D height map to exploit terrain geometry coherence [G]. Choose this for real-time visualization of 3D terrains on low-end hardware.

## Background
Not given in the sources.

## Sources
