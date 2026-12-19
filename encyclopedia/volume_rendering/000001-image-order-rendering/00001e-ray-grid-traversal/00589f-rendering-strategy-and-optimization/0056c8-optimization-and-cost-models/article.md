# Optimization and Cost Models


## Overview
Optimization and Cost Models encompasses techniques that optimize the execution cost of ray-grid traversal or determine optimal rendering parameters (such as grid resolution or sampling rates) without altering the fundamental geometric traversal logic [G]. It addresses excessive memory bandwidth, computation overhead, and network latency by dynamically skipping empty space, adapting to hardware architectures, or mathematically balancing computational and transmission costs [G]. Unlike [Coherent and Connectivity Traversal](14777-coherent-and-connectivity-traversal.md) which optimizes traversal order, or [Rendering Order and Strategy](14814-rendering-order-and-strategy.md) which determines pixel processing order, this family focuses on reducing the *amount* of work or the *cost* of the work performed [G].

## Shared principles
All methods in this family build on [Ray-grid traversal](17-ray-grid-traversal.md), which advances analytically from one cell boundary to the next [G]. The core mechanism determines the next cell by comparing distances to upcoming boundaries on the x, y, and z axes, selecting the minimum distance to advance [G]. Optimization and cost models do not alter this fundamental geometric logic but instead optimize the *cost* of executing it or the *parameters* (like grid resolution) under which it runs [G].

## Subtopics

### [Ray Marching Optimization](10233-ray-marching-optimization.md)
Performs ray marching with space skipping capabilities using occupancy grids or density functions to avoid evaluating expensive volumetric material graphs for empty space. It solves the problem of excessive memory bandwidth and computation costs when rendering large-scale volume datasets by avoiding uniform high-resolution sampling. Unlike static Level-of-Detail (LOD) approaches, this method allows rays to dynamically determine the locally required data resolution, either on a per-sample or per-brick basis.

### [Hardware-Specific Optimization](10277-hardware-specific-optimization.md)
Encompasses techniques that adapt volume rendering algorithms to exploit the architectural characteristics of target execution platforms (CPU, GPU, TPU, or specialized accelerators) to maximize throughput and minimize latency. It differs from general optimization methods by directly addressing hardware constraints such as cache hierarchy, memory bandwidth, instruction-level parallelism, and execution models, rather than solely optimizing algorithmic complexity or geometric traversal costs.

### [Grid Resolution Cost Model](12776-grid-resolution-cost-model.md)
Determines the optimal subdivision factor $m$ for a uniform grid in volume rendering or ray tracing by minimizing the average ray traversal time. Unlike [Ray Marching Optimization](10233-ray-marching-optimization.md) which optimizes step size or [Image-based Rendering Cost Model](17116-image-based-rendering-cost-model.md) which optimizes pixel sampling, this model optimizes the spatial data structure's granularity based on scene complexity. It distinguishes itself from [Uniform Subsampling Cost Model](17119-uniform-subsampling-cost-model.md) by evaluating the cost of the grid resolution $m$ itself, weighted by primitive occupancy, rather than subsampling the final image.

### [Image-based Rendering Cost Model](17116-image-based-rendering-cost-model.md)
Estimates the total time cost for remote visualization where a parallel server computes isosurfaces and transmits either six depth images per isosurface (Model 1) or mesh geometry (Model 2) to a local workstation for reconstruction. It differs from [Grid Resolution Cost Model](12776-grid-resolution-cost-model.md) and [Uniform Subsampling Cost Model](17119-uniform-subsampling-cost-model.md) by assuming the full original dataset is processed on the server, focusing instead on the trade-off between parallel computation time and network transmission overhead.

### [Uniform Subsampling Cost Model](17119-uniform-subsampling-cost-model.md)
Estimates the total latency for remote visualization tasks where the original volumetric data is subsampled onto a uniform grid, and the reduced grid data is transmitted to a local workstation for isosurface generation. It differs from its siblings by assuming a fixed grid topology with no additional spatial or coordinate overhead beyond the grid parameters, unlike the Multiresolution Subsampling Cost Model which accounts for variable vertex counts and connectivity in octree structures. It builds on [Ray-grid traversal](17-ray-grid-traversal.md) by optimizing the parameters under which the rendering strategy runs, rather than altering the traversal logic itself.

### [Workload-Centric Analysis Framework](18712-workload-centric-analysis-framework.md)
Connects individual rendering optimizations to their system effects by tracing the forward rendering path through five specific workload counts: $N_{resident}$, $N_{active}$, $N_{pair}$, $N_{eval}$, and $N_{blend}$. It solves the problem of predicting how a specific optimization impacts overall performance by accounting for the non-linear ratios between stages, which vary with scene content, viewpoint, resolution, tile configuration, selection policy, and backend semantics.

#### Workload Model for Ray Tracing
- **Definition**: A model estimating the work performed by a single ray to analyze bottlenecks in Voronoi tracing [S1, unofficial].
- **Formula**: Work per ray: $W(\mathbf{r}) \approx C_{\text{init}}(\mathbf{r}) + K(\mathbf{r})(C_{\text{next}} + C_{\text{appearance}} + C_{\text{composite}})$, where $C_{\text{init}}$ is initialization cost, $K(\mathbf{r})$ is cells traversed, $C_{\text{next}}$ is neighbor search/exit-face cost, $C_{\text{appearance}}$ is appearance load/eval cost, and $C_{\text{composite}}$ is alpha compositing cost [S1, unofficial].
- **Parameters**: $K(\mathbf{r})$ is the number of cells traversed before termination; reducing this shortens traversal [S1, unofficial]. $C_{\text{next}}$ covers neighbor search and exit-face tests [S1, unofficial]. $C_{\text{appearance}}$ covers loading and evaluating appearance [S1, unofficial].
- **Comparison**: In Radiant Foam profiling on Mip-NeRF 360 Garden, neighbor search accounts for ~75% of renderer kernel time, while compositing is comparatively small [S1, unofficial].

#### Filter Cost Analysis
- **Definition**: Analysis of the computational cost of filters based on their radius and the rendering algorithm used [S2].
- **Formula**: For simple ray tracing, run time increases as the cube of the filter radius $r$ (e.g., trilinear uses 8 samples, tricubic uses 64) [S2]. For splatting algorithms, run time increases as the square of the filter radius $r$ [S2]. For resampling on a parallel lattice using separable filters, complexity is linear with respect to filter radius using a multi-pass algorithm [S2].

## Background
Not given in the sources.

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
[S2] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
