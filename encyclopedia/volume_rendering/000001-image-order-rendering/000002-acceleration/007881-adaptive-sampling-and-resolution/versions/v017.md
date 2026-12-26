# Adaptive Sampling and Resolution


## Overview
Adaptive Sampling and Resolution is a family of volume rendering acceleration techniques that dynamically adjust the sampling density (step size along rays) or the spatial resolution of the output buffer to balance visual fidelity against computational cost [G]. Unlike uniform sampling, which allocates resources equally regardless of scene complexity, these methods use local metrics—such as gradient magnitude, opacity, or training loss—to coarsen steps in empty or smooth regions and refine them in high-detail areas [G]. This family is distinct from sibling methods like [Early Ray Termination and Culling](19061-early-ray-termination-and-culling.md) (which stops rays early) or [Acceleration Structures and Traversal](18004-acceleration-structures-and-traversal.md) (which skips empty space) by actively modulating the *density* of samples or the *granularity* of the image grid based on local signal complexity [G].

## Shared principles
The core mechanism shared by all children is the deviation from a fixed, uniform sampling strategy [G]. Instead of casting a constant number of rays or samples per pixel/ray, the method computes a metric (such as gradient magnitude, rendering error, or temporal difference) and uses it to modulate the sampling rate or resolution [G].

Mathematically, this often involves a control loop:
1. **Metric Evaluation:** Compute a scalar value $M$ representing local complexity or error [G].
2. **Adaptation:** Adjust a parameter $P$ (step size $\Delta t$, resolution $R$, or sampling probability $w$) based on $M$ [G].
3. **Rendering/Training:** Execute the volume integral or loss computation with the adjusted parameter [G].

Common adaptation laws include:
* **Step Size Adaptation:** $\Delta t \propto \frac{1}{M}$ or $\Delta t = \min(\Delta t_{max}, \max(\Delta t_{min}, \frac{k}{M}))$ [G].
* **Resolution Control:** $R_{new} = R_{old} + \alpha \cdot (t_{target} - t_{actual})$ or threshold-based switching [G].
* **Probability Weighting:** $w_i \propto M_i$ for importance sampling [G].

All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].

## Subtopics

### [Random Pixel Subsampling](1668-random-pixel-subsampling.md)
Random Pixel Subsampling is a training optimization technique that selects a random subset of pixel coordinates from a full image grid for each iteration, rather than rendering the entire image. It solves the problem of excessive GPU memory consumption during the backward pass of neural volume rendering and NeRF optimization, where storing intermediate tensors for all pixels exceeds hardware limits. Unlike [Resolution Adaptation](3063-resolution-adaptation.md), which varies the spatial resolution of the output, or [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md), which biases selection based on error metrics, this method selects pixels uniformly at random [G].

### [Resolution Adaptation](3063-resolution-adaptation.md)
Resolution Adaptation encompasses techniques that modulate the spatial sampling rate or output resolution of a volume rendering pipeline to balance visual fidelity against computational cost [G]. This family is distinct from sibling methods like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) or [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md) because it primarily targets the *spatial resolution* of the output buffer or the *grid resolution* of the volume representation, rather than just the number of samples per ray or the temporal stability of the image [G].

### [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md)
Spatiotemporal importance sampling is a strategy that assigns higher sampling probabilities to tissue pixels occluded by tools or exhibiting extensive motion ranges, and lower probabilities to stationary tissues, to improve convergence and efficiency. It addresses the challenge of tool occlusion and stationary tissue redundancy, which exacerbate learning complexity and reduce efficiency compared to uniform sampling.

### [Adaptive Image Sampling with Pixel Sharing](8159-adaptive-image-sampling-with-pixel-sharing.md)
Adaptive Image Sampling with Pixel Sharing is a parallel volume rendering optimization that reduces computational cost by casting rays only from the corners of square image regions and interpolating untraced pixels, while handling synchronization dependencies between adjacent regions. Unlike non-ray-dependent optimizations (e.g., early ray termination) or methods that replicate ray casting for shared pixels, this method communicates pixel values to avoid redundant computation. It sets itself apart from siblings like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) by using deterministic spatial subdivision based on color variance, and from [Resolution Adaptation](3063-resolution-adaptation.md) by operating on fixed square tiles rather than global resolution changes [G].

### [Spatial Subdivision and Hierarchical Sampling](10997-spatial-subdivision-and-hierarchical-sampling.md)
Spatial Subdivision and Hierarchical Sampling encompasses techniques that accelerate volume rendering and radiance field training by partitioning the spatial or image domain into hierarchical structures (e.g., quadtrees, octrees, or multi-resolution rasters) to guide non-uniform sampling [G]. It distinguishes itself from sibling methods like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) and [Resolution Adaptation](3063-resolution-adaptation.md) by explicitly using hierarchical data structures or multi-resolution raster pyramids to allocate computational effort, rather than relying solely on screen-space variance or fixed resolution tiers, as detailed in [Adaptive Refinement for Volume Rendering](1892-adaptive-refinement-for-volume-rendering.md), [Adaptive Screen Sampling](5838-adaptive-screen-sampling.md), [Adaptive Ray Shooting & Quadtree Subdivision](8158-adaptive-ray-shooting-quadtree-subdivision.md), and [Octree-based Sampling Optimization for PINNs](20866-octree-based-sampling-optimization-for-pinns.md). All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].

### [Temporal and Progressive Rendering](11267-temporal-and-progressive-rendering.md)
Temporal and Progressive Rendering encompasses methods that distribute rendering workload across multiple frames or refine an image iteratively to reduce per-frame computational cost [G]. It solves the problem of interactive latency and high rendering costs by trading per-frame noise or resolution for temporal stability and eventual convergence [G]. It distinguishes itself from static adaptive sampling by accumulating history or refining iteratively rather than computing a final image in a single pass [G].

### [Adaptive Volume Renderer (AVR)](11608-adaptive-volume-renderer-avr.md)
The Adaptive Volume Renderer (AVR) is a rendering procedure that combines adaptive ray sampling with standard volume rendering to reduce computational cost while maintaining visual quality [G]. It addresses the high computational expense of standard volume rendering in Neural Radiance Fields (NeRFs) by using a Long Short-Term Memory (LSTM) network to predict a surface intersection point, then sampling points around that point for volume rendering [G]. It sets itself apart from its sibling [Raymarcher](14469-adaptive-ray-sampling.md) by performing local volume integration rather than outputting a single color point, and from Standard Volume Rendering by reducing the number of neural network queries through adaptive depth prediction [G].

### [Iterative Adaptive Sampling Rendering](14451-iterative-adaptive-sampling-rendering.md)
Iterative Adaptive Sampling Rendering is an image-order volume rendering method that processes rays in chunks and dynamically adjusts the number of samples per ray based on remaining opacity budget [G]. Unlike fixed-step marching, it stops sampling a ray early if it becomes sufficiently opaque, and reduces sample counts for rays that have already accumulated significant color, thereby concentrating queries on transparent or complex regions [G]. It builds on [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) by implementing a control loop that modulates step size via sample count limits rather than spatial resolution changes [G].

### [Adaptive Ray Sampling](14469-adaptive-ray-sampling.md)
Adaptive Ray Sampling encompasses methods that dynamically adjust the sampling density or step size along a ray during volume rendering or neural radiance field (NeRF) training to optimize the trade-off between visual fidelity and computational cost [G]. Unlike uniform sampling, which allocates resources equally regardless of scene complexity, this family uses local metrics (such as opacity, gradient magnitude, or training loss) to coarsen steps in empty or smooth regions and refine them in high-detail areas [G]. It sets itself apart from [Resolution Adaptation](3063-resolution-adaptation.md) by operating in ray-space (parameter $t$) rather than image-space (pixel resolution), and from [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md) by focusing on geometric or density-based adaptation rather than temporal or multi-view consistency [G].

### [Fixed-Resolution Surface Rendering with View Bounds](17115-fixed-resolution-surface-rendering-with-view-bounds.md)
This method renders medical volumes (CT, MR, PET, RT Dose) as surfaces at a fixed spatial resolution of 2 mm, regardless of the volume's length, provided it stays within strict physical bounds. It solves the problem of coarse sampling in long volumes (e.g., whole-body scans), where previous methods limited the voxel count per side to 256, resulting in resolutions as coarse as ~7 mm for a 1,800 mm long scan. This method enforces a uniform 2 mm grid for visual consistency in medical review, specifically ensuring facial features are rendered with the same fidelity in whole-body scans as in head scans.

### [Neural Radiance Field (NeRF) Optimization](19666-neural-radiance-field-nerf-optimization.md)
NeRF Optimization trains a continuous volumetric scene representation, typically parameterized by a Multi-Layer Perceptron (MLP), to predict density and color from 3D coordinates and viewing directions [G]. It solves novel view synthesis by learning a differentiable volume rendering function that maps camera parameters to pixel colors via ray marching [G]. It sets itself apart from discrete mesh-based rendering by modeling geometry as a continuous density field, allowing for high-fidelity reconstruction of complex, unstructured scenes without explicit topology [G].

### [Top-k Efficient Evaluation](20461-top-k-efficient-evaluation.md)
Top-k Efficient Evaluation is a sparse evaluation strategy for local radiance field representations (specifically Nerflets) that reduces computational cost by evaluating only the most influential neural network components for each volumetric sample [G]. It solves the problem of excessive MLP evaluations in scenes with many local fields by filtering out distant or low-influence contributors [G]. It differs from general adaptive sampling by operating at the component level (MLP selection) rather than the spatial sampling level, leveraging the spatial sparsity of basis functions [G].

### [Saliency-Driven Adaptive Sampling](20780-saliency-driven-adaptive-sampling.md)
Saliency-Driven Adaptive Sampling is a method for intelligently selecting an optimized subset from a dense, colored point cloud to serve as a high-quality initial point cloud for 3D Gaussian Splatting (3DGS), replacing unstable Structure-from-Motion (SfM) point clouds [G]. It solves the problem of initializing 3DGS with legacy data consisting solely of high-precision laser scans without registered images [G]. Unlike uniform downsampling, this method preserves global structure and critical details by dynamically adjusting retention probability based on comprehensive saliency scores derived from multi-modal geometric and color features [G]. It sets itself apart from siblings like [Random Pixel Subsampling](1668-random-pixel-subsampling.md) by operating on 3D point geometry rather than 2D image pixels, and from [Spatial Subdivision and Hierarchical Sampling](10997-spatial-subdivision-and-hierarchical-sampling.md) by using a learned saliency metric rather than simple spatial density or error bounds to drive the selection [G].

### [Adaptive Sampling with Variance-Based Step Size](23117-adaptive-sampling-with-variance-based-step-size.md)
This method controls sampling density in unstructured volumes by adjusting the ray-marching step size based on the normalized variance of the spatial partition being traversed, allowing users to tune the trade-off between image quality and frame rate [G]. It sets itself apart from sibling methods by explicitly linking the step size to a precomputed statistical metric (variance) of the underlying data partition, rather than relying on runtime gradient estimates or fixed heuristics, and it includes a specific opacity correction term to maintain visual consistency when step sizes vary across partitions [G].

### Volume Extent-based Resolution and Culling
Volumes with an extent greater than 510 mm are rendered with increased height and finer sampling resolution [S1, unofficial]. Volumes with a length greater than 2,000 mm OR a cross-sectional width greater than 1,000 mm are not rendered or projected; instead, their slices beyond the 'cine strip' are held (preserved without rendering) [S1, unofficial]. This prevents rendering long volumes at unnecessarily coarse resolutions by excluding them from standard projection when they exceed specific dimensional thresholds [S1, unofficial].

### Outlier Resampling
A processing step that handles outliers during rendering, with a resampling ratio that increases as scene complexity increases [S2]. The resampling ratio increases when camera views change and certain objects occupy a larger portion of the frame, directly increasing processing time [S2]. The flag 'rs' in performance tables stands for resampling (outlier processing) [S2].

### Unbounded Scene Handling
For samples outside a large scene bounding box, M additional samples are drawn and a single far-field MLP $f_{far}$ (with semantics branch) is evaluated to generate distant content [S3].

### Adaptive Polygon Generation
This method alters the number of polygons produced from each cut plane to reduce complexity per cut plane [S4, unofficial]. It adaptively samples each cut plane similar to Whitted's adaptive supersampling of ray-traced scenes [S4, unofficial]. The process involves performing sparse point samples in the cut plane, adaptively adding additional point samples based on complexity, and tessellating the samples into polygons [S4, unofficial]. A potential pitfall is that this method is likely based on floating point operations, whereas one-polygon-per-voxel can use integer operations, meaning the overhead may make it no faster than generating one polygon per voxel [S4, unofficial].

### Adaptive Cut Plane Sampling Distance
This method reduces complexity by altering the distance between cut planes. Fewer cut planes result in faster rendering [S4, unofficial]. The interval at which cut planes are produced along the view ray can be varied, including regular intervals, denser sampling near the eye point (closer portion), or other devised methods [S4, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Render surfaces from behind too, and at 2 mm however long the volume, https://github.com/pymedphys/pymedphys/pull/2434, fetched 2026-10-26 (unofficial)
[S2] A General Implicit Framework for Fast NeRF Composition and Rendering, https://doi.org/10.1609/aaai.v38i3.27952, fetched 2026-10-29
[S3] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S4] PDF Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
