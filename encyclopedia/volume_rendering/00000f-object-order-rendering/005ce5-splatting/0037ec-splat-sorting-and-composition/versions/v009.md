# Splat Sorting and Composition

Also called: Splat Composition

## Overview
Splat Sorting and Composition is the fundamental object-order rendering mechanism that transforms a set of transformed volumetric primitives into a 2D image by ordering them by depth and accumulating their contributions via alpha blending [S1]. It solves the problem of correct transparency rendering in splat-based volume visualization, where the visual result depends strictly on the depth order of overlapping primitives [S1]. It is distinguished from its siblings by its reliance on explicit depth sorting (or order-independent approximations) to resolve occlusion, whereas alternatives like [Detached Hybrid Transparency](10048-detached-hybrid-transparency.md) use early termination heuristics, and [Order Independent Transparency for Point-Based Models](2150-order-independent-transparency-for-point-based-models.md) uses iterative depth peeling [G].

## Shared principles
All children implement a variation of the following pipeline:

1.  **Depth Metric Calculation:** For each primitive (splat) $k$, a depth value $d_k$ is computed to determine its position relative to the camera. The standard metric is the Euclidean distance between the camera position $\mathbf{c}$ and the splat's mean position $\mathbf{p}_k$ in global space [S1]:
    $$ d_k = \| \mathbf{p}_k - \mathbf{c} \| $$
    [G] In perspective projections, this may be replaced by the depth along the view ray or the $z$-component in clip space, but the logical order remains "far to near" for back-to-front compositing.

2.  **Sorting:** The set of splats $\mathscr{G}$ is sorted in descending order of depth (back-to-front) [S1]. This ensures that when compositing, the furthest splats are processed first, allowing subsequent splats to occlude them correctly via alpha blending [G]. Sorting typically uses a radix sort for performance [S1]. Incorrect sorting leads to visual popping artifacts when the camera moves, as the relative depth order of splats changes [S2, unofficial].

3.  **Opacity Evaluation:** For a splat $i$ contributing to a pixel at center $x$, the opacity $\alpha_i$ is calculated by evaluating the projected 2D kernel $G(x)$ (typically a Gaussian) at the pixel center and scaling it by the splat's intrinsic opacity attribute $\alpha$:
    $$ \alpha_i = \alpha \cdot G(x) $$
    [S1] The kernel $G(x)$ is derived from the 3D covariance matrix $\Sigma$ transformed by the view and projection matrices [G].

4.  **Alpha Blending (Compositing):** The final color $C$ of a pixel is computed by summing the contributions of all splats $\mathscr{N}$ that overlap the pixel, processed in sorted order (from back to front):
    $$ C = \sum_{i \in \mathscr{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    [S1] Where:
    *   $C$ is the final color of the pixel [S1].
    *   $\mathscr{N}$ is the set of splats contributing to the pixel [S1].
    *   $c_i$ is the color of the $i$-th splat [S1].
    *   $\alpha_i$ is the opacity of the $i$-th splat at the pixel location [S1].
    *   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance from all previous (further) splats [S1].

5.  **Buffer Formats and Clamping:**
    *   Intermediate results are not explicitly limited to any range, so blending should be performed using floating-point color buffer formats [S1].
    *   Negative color values $c_i$ MUST be clamped to zero unless specified otherwise by extensions [S1].
    *   If using unsigned normalized color buffers, clamping of $c_i < 0$ and $C > 1$ happens automatically [S1].
    *   If using normalized buffers for performance, blending should be performed with alpha-premultiplied values ($c_i \alpha_i$) and source blend factor set to one [S1].

## Subtopics

### [Stop-the-pop](1472-stop-the-pop.md)
A hierarchical sorting and blending technique designed to mitigate temporal popping artifacts in volume splatting that arise from view-inconsistent depth ordering of Gaussians across frames. Unlike global per-tile sorting, which causes visual glitches when Gaussian depths shift relative to one another, STP groups splats into coarse depth bins and performs fine-grained sorting only within bins containing depth discontinuities, thereby eliminating popping without sacrificing rendering speed. Choose this when rendering animated sequences with 3D Gaussians where temporal stability is critical and full global sorting is too expensive.

### [Order Independent Transparency for Point-Based Models](2150-order-independent-transparency-for-point-based-models.md)
This method renders transparent point-based models on GPUs in an order-independent manner by extending depth-peeling techniques to deferred-shaded multi-pass splatting. It solves visual popping artifacts caused by incorrect depth sorting in standard alpha blending by iteratively reconstructing transparent layers from closest to farthest. Unlike [Back-to-Front Splat Rendering](13646-back-to-front-splat-rendering.md), which requires explicit sorting, this approach performs the ordering internally through depth comparisons against previously reconstructed layers. It is computationally intensive and generally used when physical correctness is required over the speed of simpler, non-physical algorithms.

### [Detached Hybrid Transparency](10048-detached-hybrid-transparency.md)
Detached Hybrid Transparency (DHT) is a technique used during the training of 3D Gaussian Splatting to stabilize early ray termination (ERT). It solves the problem of gradient bias and training instability that occurs when high transmittance thresholds cause the renderer to skip distant Gaussians, leading to rapid, uncontrolled Gaussian expansion and convergence failure. Unlike standard ERT which simply discards skipped contributions, DHT approximates the "tail" contribution of skipped Gaussians using unordered alpha blending and detaches this approximation from the gradient computation via a stop-gradient operator. This allows the use of aggressive early termination thresholds during training without sacrificing quality, while maintaining correct rendering at inference.

### [Splat Overlap Detection and Removal](13379-splat-overlap-detection-and-removal.md)
Splat Overlap Detection and Removal is a post-processing optimization technique for textured splat-based point clouds that reduces primitive count by identifying and removing redundant overlapping splats. It addresses the performance bottleneck of rendering high-density splat clouds on mobile devices by minimizing visual holes while preserving sharp details. Unlike fusion methods that merge geometry into larger ellipses, this method focuses strictly on detecting geometric intersections and eliminating fully covered splats. Choose this when reducing memory footprint and draw calls for static or slowly changing point clouds.

### [Back-to-Front Splat Rendering](13646-back-to-front-splat-rendering.md)
Back-to-Front Splat Rendering is an object-order volume rendering technique that reconstructs the image by virtually projecting voxels or points onto the image plane, where each element leaves a footprint representing its contribution. It solves the problem of efficiently rendering volumetric data by traversing elements in depth order, assigning them color and opacity, and compositing them into screen buffers. Unlike ray casting, this method projects the volume into screen space, making it faster but less accurate. It is distinguished from its siblings by its strict adherence to a single global depth sort followed by immediate alpha blending, without intermediate buffering or sheet-based optimizations.

### [Sorting Algorithms](14243-sorting-algorithms.md)
Sort-first approaches place the sorting phase early in the graphics flow, before rasterizing and transforming primitives. Correct ordering ensures proper alpha blending [Parent](8126-splat-sorting-and-composition.md). Without correct ordering, visual popping artifacts occur when the camera orbits. This article covers computational methods for performing the sort efficiently, ranging from CPU-based background threads to GPU-native parallel sorts. Choose this when implementing the core sorting step for any splatting method.

### [Parallel Linear Assignment Sorting (PLAS)](16516-parallel-linear-assignment-sorting-plas.md)
Parallel Linear Assignment Sorting (PLAS) is a highly parallel 2D sorting algorithm designed to organize millions of high-dimensional Gaussian splat attributes into a 2D grid layout. It solves the problem of inefficient traditional grid-sorting algorithms (like SOM or LAS) when applied to large-scale 3D Gaussian Splatting (3DGS) data, enabling continuous sorting during training without inflating duration. PLAS increases spatial correlation within 2D attribute grids, which facilitates efficient compression, while maintaining the visual quality required for rendering. It sets itself apart from siblings like [Stop-the-pop](1472-stop-the-pop.md) by focusing on data structure optimization for compression rather than just rendering artifact reduction, and differs from [Back-to-Front Splat Rendering](13646-back-to-front-splat-rendering.md) by operating on the attribute storage layout rather than the per-pixel compositing order.

### Splat-Every-Sample Composition
A composition method where every sample is splatted, compared against slice-by-slice (sheet buffer) splatting [S2, unofficial]. Splat-every-sample produces darker images due to incorrect visibility determination [S2, unofficial]. It achieves better performance by avoiding per-slice additions [S2, unofficial].

### Order Independent EWA Volume Splatting
A novel order independent EWA volume splatting method that unifies the advantages of previous OI techniques and provides an efficient high-speed approximation by exploiting the analytical expression of elliptical Gaussian kernels used for the noise [S3, unofficial]. It computes a fast view-dependent approximation of accumulated densities along viewing directions using a per-pixel projective volume rendering approach, and projects the spatially bound kernel functions directly (splat them) thanks to their analytic representation [S3, unofficial]. Unlike ray marching which requires hundreds of evaluations per pixel and is computationally demanding for procedural noise, this method provides interactive visualization [S3, unofficial]. Unlike EWA volume splatting which requires time-consuming back-to-front ordering and introduces rasterization overhead due to overlapping ellipses, this OI method gets rid of ordering to trade realism for speed [S3, unofficial].

### Composability without Constraints
A method to compose multiple 3D objects/scenes by concatenating rank components along the rank dimension and summing ranks, supporting arbitrary affine transformations and occlusion handling [S4]. It concatenates rank components along the rank dimension for each object $n$, calculates total ranks $R = \sum_{n=1}^{N} R_n$, and records transformation matrix $T_n \in \mathbb{R}^{4 \times 4}$ for each object [S4]. The density and color are computed as $\sigma_{i,n}, c_{i,n} = f_\Theta(T_n x_i, R_n d)$ where $T_n$ includes translation $t_n$, rotation $R_n$, and scale $s_n$, and $x_i$ is homogeneous coordinate, $d$ is unit viewing direction [S4]. Opacity is $\alpha_i = 1 - \exp(-\delta_i \sum_{n=1}^{N} \sigma_{i,n})$ and Color is $c_i = \sum_{n=1}^{N} \phi_N(\sigma_{i,n}) c_{i,n}$ where $\phi_N$ is the softmax function applied to densities [S4]. Occlusion between different objects must be handled correctly by summing densities from all objects to calculate opacity and weighting color by density after softmax [S4].

## Background
Splatting was introduced as a method for volume rendering [G]. The specific formulation of sorting and alpha blending for Gaussian primitives has become standard in modern 3D Gaussian Splatting (3DGS) techniques [G]. The Khronos Group's `KHR_gaussian_splatting` extension formalized the sorting and composition rules for interoperability [S1]. Order-independent transparency techniques for splatting have been developed to address the limitations of depth sorting, such as the work on EWA volume splatting [S3, unofficial]. Composability methods based on tensor decomposition have also been applied to splat-like representations to allow multi-object composition [S4].

## Sources
[S1] https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md, fetched 2026-10-30
[S2] Hardwareaccelerated adaptive ewa volume splatting, https://core.ac.uk/works/16783031, fetched 2026-10-28 (unofficial)
[S3] Volumetric Spot Noise for Procedural 3D Shell Texture Synthesis, https://hal.science/hal-02413269v1, fetched 2026-10-26 (unofficial)
[S4] Compressible-Composable NeRF Via Rank-Residual Decomposition, https://doi.org/10.52202/068431-1076, fetched 2026-10-26
