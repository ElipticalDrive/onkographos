# Hierarchical, Graph-Based, and Adaptive Structures

Also called: Adaptive 3DGS Structures, Gaussian Hierarchy and Graphs

## Overview
This family of methods extends standard 3D Gaussian Splatting (3DGS) by organizing the flat set of Gaussian primitives into structured representations—such as graphs, trees, grids, or multi-level hierarchies—to solve problems of scalability, memory efficiency, aliasing, and geometric coherence [G]. While standard 3DGS treats Gaussians as an unstructured list, these methods introduce connectivity or hierarchy to enable features like large-scale scene partitioning [TraGraph-GS](14454-tragraph-gs.md), dynamic compression [FlexGS](16110-flexgs.md), planar abstraction [Gaussian Mixture Tree Construction](16717-gaussian-mixture-tree-construction.md), scale-adaptive rendering [Mipmap-GS](16893-mipmap-gs.md), cross-level feature coupling [Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md), compact storage [Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md), frequency-separated training [Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md), surface-aware connectivity [Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md), and accelerated caching [Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md) [G].

## Shared principles
The core principle across this family is the replacement or augmentation of the flat Gaussian list with a structured data organization that imposes constraints or relationships between primitives [G]. Common mechanisms include:
1. **Connectivity/Adjacency:** Defining edges between Gaussians based on spatial proximity, surface manifold intersection, or camera visibility to enable graph-based operations (e.g., Laplacian deformation, region segmentation) [TraGraph-GS](14454-tragraph-gs.md), [Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md) [G].
2. **Hierarchy/Partitioning:** Grouping Gaussians into levels, regions, or tree nodes to manage complexity, enable multi-resolution rendering, or facilitate compression [FlexGS](16110-flexgs.md), [Gaussian Mixture Tree Construction](16717-gaussian-mixture-tree-construction.md), [Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md), [Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md), [Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md), [Hierarchical 3D Gaussian BVH Construction](22458-anchor-based-and-coupled-primitives.md) [G].
3. **Adaptive Transformation:** Modifying Gaussian parameters (position, scale, opacity) dynamically based on the structure, zoom level, or target compression ratio to maintain visual quality under constraints [FlexGS](16110-flexgs.md), [Mipmap-GS](16893-mipmap-gs.md) [G].

## Subtopics

### [TraGraph-GS](14454-tragraph-gs.md)
Replaces flat lists with a camera connectivity graph to segment large scenes into balanced, connected regions for independent local training and progressive rendering, eliminating boundary artifacts. Choose for large-scale scenes with memory constraints.

### [FlexGS](16110-flexgs.md)
Uses a learnable selector and transformation field to dynamically adapt a single trained model to varying computational constraints at inference time, avoiding costly re-training for different compression ratios. Choose when hardware flexibility is required.

### [Gaussian Mixture Tree Construction](16717-gaussian-mixture-tree-construction.md)
Organizes Gaussians into a tree using Bhattacharya distance and plane descriptor similarity to identify distinct 3D plane instances, reducing spatial redundancy. Choose for planar scene abstraction.

### [Mipmap-GS](16893-mipmap-gs.md)
Deforms pre-trained Gaussians into scale-adaptive primitives using mipmap-like pseudo ground-truth to eliminate aliasing artifacts (zoom-in spikes, zoom-out thickness) without static smoothing filters. Choose for zoom-varying novel view synthesis.

### [Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md)
Establishes cross-level gradient pathways in anchor-based octree pipelines by aggregating context from adjacent levels and broadcasting residual adjustments, solving feature isolation. Choose for octree-based anchor representations.

### [Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md)
Organizes Gaussian parameters into a 2D grid via competitive learning to preserve topological relationships, enabling efficient image-based compression with 17x–42x storage reduction. Choose for compact storage and transmission.

### [Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md)
Decomposes training into a hierarchy of frequency-specific Gaussian fields, optimizing sequentially from low to high frequencies to reduce memory usage and accelerate convergence at high resolutions. Choose for high-resolution training efficiency.

### [Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md)
Establishes connectivity between Gaussians exclusively along the underlying surface manifold using occupancy region intersection, filtering out spurious Euclidean neighbors. Choose for surface-aligned deformation and geometry processing.

### [Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md)
Maintains multiple independent levels of Gaussian splats rasterized against cached reference radiance samples, enabling progressive refinement and accelerated training. Choose for accelerated training pipelines.

### KoalaGS
A deformation technique that builds a Laplacian operator directly on the collection of Gaussian kernel means $\{p_i\}_{i=1}^N$, treating them as a point cloud, using geodesic distance on the splat graph to reflect the underlying surface faithfully [S1]. It constructs the Laplacian operator $\Delta$ on the means, integrating the surface-aware splat graph into off-the-shelf point cloud Laplacian methods [S1]. It uses graph geodesic distance rather than raw graph connectivity for robustness against missing edges, computing the cotangent Laplacian on a local triangulation using NonManifold [S1]. It deforms the means through a Laplacian-based deformation map $\phi_\Delta$ obtained by solving a system such as ARAP [1] or BBW [2] using $\Delta$ [S1]. A key pitfall is that simply displacing the positions of the primitives leads to severe visual artifacts because the covariances of the Gaussian kernels are not adapted properly [S1]. Choose for proxy-free surface deformation.

### Hierarchical 3D Gaussian BVH Construction
A hierarchical representation where the resulting BVH tree ensures that the children of each interior node are spatially compact [S2]. It initializes the root node as the Axis-Aligned Bounding Box (AABB) of all Gaussians, using 3x their stored size to capture extent [S2]. It recursively performs a binary median split on the current node to obtain child nodes [S2]. It projects the means of all Gaussians in a group onto the longest axis of their bounding box [S2]. It partitions the group by assigning each primitive based on the position of its projected mean with respect to the median of all projections [S2]. Finally, it computes intermediate node Gaussians from their respective children, starting from the leaves and recursively merging up the tree [S2]. Choose for real-time rendering of very large datasets.

## Background
The standard 3D Gaussian Splatting method [Kerbl et al. 2023] uses a flat list of Gaussians, which becomes inefficient for very large datasets or specific constraints like dynamic compression and aliasing [G]. Subsequent research introduced hierarchical and graph-based structures to address these limitations [G]. Surface-Aware Splat Graph Construction [S1] refines connectivity for deformation by defining occupancy regions and computing normal-wise offsets. KoalaGS [S1] leverages this connectivity for proxy-free deformation using Laplacian operators. Hierarchical 3D Gaussian BVH Construction [S2] provides a top-down spatial partitioning strategy for real-time rendering of large datasets. TraGraph-GS [14454-tragraph-gs.md] handles large-scale partitioning, FlexGS [16110-flexgs.md] enables adaptive inference-time compression, Gaussian Mixture Tree Construction [16717-gaussian-mixture-tree-construction.md] focuses on planar abstraction, Mipmap-GS [16893-mipmap-gs.md] tackles scale-adaptive rendering, Hierarchical Anchor Coupling [17260-hierarchical-anchor-coupling.md] improves feature propagation in octree-based methods, Self-Organizing Gaussian Grids [19022-self-organizing-gaussian-grids.md] explores compact storage, Laplacian Frequency Hierarchies [20304-laplacian-frequency-hierarchies.md] optimizes training via frequency decomposition, and Multi-Level Gaussian Caching Pipeline [23421-multi-level-gaussian-caching-pipeline.md] accelerates training through caching.

## Sources
[S1] Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation, https://doi.org/10.1109/3DV69130.2026.00155, fetched 2026-10-30
[S2] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://inria.hal.science/hal-04568786v1, fetched 2026-10-27
