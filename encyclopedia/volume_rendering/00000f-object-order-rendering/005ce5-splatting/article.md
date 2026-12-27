# Splatting


## Overview
Splatting is an object-order volume rendering technique that decomposes a volumetric scalar field into explicit geometric or parametric primitives (such as voxels, particles, or Gaussians) and projects them onto the 2D image plane as overlapping footprints [S3, S6, S8, unofficial]. It solves the problem of efficiently rendering large volumetric datasets by leveraging GPU rasterization hardware to accumulate contributions in screen space, offering a performance advantage over image-order ray casting for sparse data or when pre-computed footprints are used [S6, unofficial][S10]. It differs from its siblings, such as [Shear-warp](24-shear-warp.md) and [Texture slicing](25-texture-slicing.md), by treating the volume as a collection of discrete, independent primitives that are "thrown" onto the image plane, rather than warping continuous slices or sampling along rays [S3, S6, unofficial].

## Shared principles
Builds on the shared principles of [Object-order rendering](22-object-order-rendering.md).

## Subtopics

### [Motion-Blurred Splats](1343-motion-blurred-splats.md)
Approximates temporal integration by stretching splats along motion vectors to reduce flickering and scintillation artifacts during rapid movement.

### [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md)
Defines the structural organization of stages required to transform volumetric or point-based data into a final 2D image, managing visibility and attribute accumulation [G].

### [Slice-by-Slice (Sheet Buffer) Splatting](2110-slice-by-slice-sheet-buffer-splatting.md)
Organizes splats into cache-sheets aligned parallel to the volume face most closely parallel to the image plane, optimizing memory access and traversal.

### [3D Gaussian Splatting](2812-3d-gaussian-splatting.md)
Models scenes as anisotropic 3D Gaussian primitives parameterized by position, covariance, opacity, and view-dependent color, enabling real-time novel view synthesis.

### [Ultrafast Spatial Texture-Atlas Splatting](3245-ultrafast-spatial-texture-atlas-splatting.md)
Bakes view-independent high-frequency texture into a hardware-accelerated 2D texture atlas to eliminate runtime neural network inference.

### [Lighting and Material Interaction](3851-lighting-and-material-interaction.md)
Handles shading and material properties within the splatting framework [G].

### [Multi-View Splatting Pipeline with Fill-Rate Filtering](4689-multi-view-splatting-pipeline-with-fill-rate-filtering.md)
Filters multi-view outputs based on pixel coverage density to ensure structured quality and discard views with insufficient fill rate.

### [BCC Grid Rendering](4786-bcc-grid-rendering.md)
Maps volumetric data onto a Body-Centered Cartesian lattice instead of a standard Cubic Cartesian grid to reduce required sample points for spherically bandlimited signals.

### [Hierarchical and Multi-Resolution Splatting](5618-hierarchical-and-multi-resolution-splatting.md)
Optimizes rendering by organizing primitives into spatial hierarchies (octrees, pyramids) for adaptive Level of Detail selection [G].

### [Vertex-Based Leaf Node Derivation](7234-vertex-based-leaf-node-derivation.md)
Constructs leaf nodes in hierarchical trees by mapping mesh vertices directly to bounding spheres for vertex clouds lacking explicit topology.

### [Gsplat Transformation](7308-gsplat-transformation.md)
Applies affine and color modifications to individual 3D Gaussian splats efficiently within a rendering pipeline.

### [Optimization and Culling](8124-optimization-and-culling.md)
Reduces computational and memory overhead by eliminating redundant or negligible contributions before or during rasterization [G].

### [Hybrid and Parallel Rendering](8125-hybrid-and-parallel-rendering.md)
Combines object-order splatting with image-order ray casting geometric accuracy, or distributes workload across multiple processors for large datasets [G].

### [Splat Sorting and Composition](8126-splat-sorting-and-composition.md)
The fundamental object-order mechanism that transforms transformed primitives into a 2D image by ordering them by depth and accumulating via alpha blending.

### [AMR Splatting with FFT](8348-amr-splatting-with-fft.md)
Converts Adaptive Mesh Refinement cells into size-weighted points and convolves them with a Gaussian kernel using the Fast Fourier Transform for semi-interactive exploration.

### [Silhouette Splatting](8357-silhouette-splatting.md)
Projects irregular grid cells by triangulating their convex hulls and rendering them as geometric primitives, operating on cells between sample points rather than points themselves.

### [Splat Kernels and Footprints](8724-splat-kernels-and-footprints.md)
Defines the spatial shape, support, and weighting function used to project 3D volumetric primitives onto the 2D image plane.

### [Significant Voxel Extraction](9025-significant-voxel-extraction.md)
Accelerates rendering by extracting and storing only the most visually significant voxels during preprocessing.

### [Particle and Fluid Simulation](9118-particle-and-fluid-simulation.md)
Renders volumetric phenomena by decomposing the medium into discrete, time-evolving primitives (particles) projected and composited rather than sampling a continuous field [G].

### [gsplat](9438-gsplat.md)
A unified, high-performance API that continuously integrates low-level scheduling optimizations for constrained environments, focusing on rasterization and training backend improvements.

### [Fuse-and-Refine Integration into DepthSplat](9958-fuse-and-refine-integration-into-depthsplat.md)
Integrates a feature aggregation and refinement module into the DepthSplat implementation to improve 3D Gaussian Splatting reconstructions from sparse input views.

### [Data Structure and Storage](10326-data-structure-and-storage.md)
Defines memory layouts and storage mechanisms required to hold volumetric splat primitives for efficient GPU rasterization and CPU-side management [G].

### [Texture Stretch Weighting](11508-texture-stretch-weighting.md)
Compensates for artifacts introduced by weighted average pooling in point-based neural rendering by penalizing pixels at grazing angles.

### [AstroSplat Render Modes](12010-astrosplat-render-modes.md)
Provides Basic and Enhanced visualization strategies for rendering splat fields, with Enhanced mode featuring stronger perceptual rendering.

### [Two-Pass Surfel Rendering with Enlarged Splat](12325-two-pass-surfel-rendering-with-enlarged-splat.md)
Resolves sharp square-shaped boundary artifacts in standard alpha-blended surfel splatting by separating visibility determination from shading into two passes.

### [Stroke-based splatting](12479-stroke-based-splatting.md)
Applies stroke-based rendering concepts to surface-aligned splatting, shaping each splat as a brush stroke oriented by globally coherent tangent vectors for painterly depictions.

### [Splat Picking](13399-splat-picking.md)
Identifies specific splat primitives located under a user's cursor at sub-frame latency for interactive selection.

### [Vector Splatting](14545-vector-splatting.md)
Visualizes vector fields by embedding directional indicators into scalar reconstruction texture maps, allowing simultaneous rendering of scalar density and vector direction.

### [Anti-Aliasing Techniques](16275-anti-aliasing-techniques.md)
Addresses sampling artifacts in splat-based volume rendering by scaling footprints, attenuating energy, or using temporal denoising to prevent pre-aliasing and post-aliasing at edges [G].

### [Differentiable Rendering](16276-differentiable-rendering.md)
Formulates the rendering pipeline as a differentiable function of scene and camera parameters, enabling gradient-based optimization of primitive attributes.

### [Appearance Optimization Module](17884-appearance-optimization-module.md)
A learnable component that refines Gaussian splat colors using per-image embeddings and viewing directions, outputting a color offset added to base splat colors.

### [Web 3D Gaussian Splatting](18045-web-3d-gaussian-splatting.md)
Renders radiance-field captures on the web using Kotlin/JS and Filament.js with a WebGL2 backend, avoiding native plugins or CUDA requirements.

### [Rasterization-based Splatting Pipeline](18314-rasterization-based-splatting-pipeline.md)
The standard pipeline that renders volumetric data by decomposing it into geometric primitives, transforming them to screen space, and rasterizing them as 2D footprints accumulated via alpha blending.

### [Interval Set Splatting](18390-interval-set-splatting.md)
Enables interactive visualization of "thin" interval sets within volumetric data by maintaining a sorted list of data values and coordinates, using binary search to isolate relevant ranges.

### [Data Slicing / Interval Set Rendering](18391-data-slicing-interval-set-rendering.md)
Provides rapid selection and representation of scalar field data on regular grids, enabling fast interactive cycling through data space by selecting specific value intervals.

### [Splat Physics: Phantom Mesh Generation](18483-splat-physics-phantom-mesh-generation.md)
Augments a visual splat representation with an underlying surface mesh to enable standard graphics engine physics simulations like collision detection and shadow casting.

### [Encoder Architecture for Variational Gaussians](18744-encoder-architecture-for-variational-gaussians.md)
Encodes two reference views into a variational 3D Gaussian representation, predicting geometric parameters and distributions over spherical harmonic coefficients to model view-dependent appearance uncertainty.

### [Texture Splatting](19892-texture-splatting.md)
Represents volumetric data or point clouds as a set of texture-mapped primitives (typically quads or squares) rasterized onto the screen to efficiently render high-frequency detail [G].

#### Extinction-based splatting
A rendering solution that uses extinction (density) instead of learned opacity to analyze the difference between opacity-based and accurate volumetric rendering [S43]. For small numbers of primitives, extinction-based splatting performs better than opacity-based splatting; however, with more primitives, opacity splatting performs best [S43].

#### Coherent Projection (Scanline Algorithm)
A scanline algorithm that is much faster than splatting for parallel projection by scan converting depth information behind each projected polygon [S44, unofficial]. It integrates interpolated data and color samples at each scan converting step to account for raycasting-like accuracy [S44, unofficial].

#### Object-level rendering
A method to segment splats by object and prioritize them based on their summed contribution, allowing high-quality representation for important objects and low-quality for others [S45]. It segments splats belonging to specific objects, finds their contribution to determine importance, and prioritizes objects based on this contribution [S45].

#### REdiSplats
A method that ray traces flat 3D Gaussians aligned to mesh-based disks, allowing control of Gaussians by editing mesh vertices [S46].

#### 3D Splatting
A rendering technique used to generate volume-sampled tools on-the-fly for interactive sculpting operations (specifically 'sawing'), preventing object space aliasing while achieving interactive speed [S47, unofficial]. It generates the volume-sampled tool using a user interface and renders it using 3D splatting [S47, unofficial].

#### Probabilistic Depth Testing for Point-Based Rendering
A method to determine visibility in novel views by incorporating depth uncertainty from MVS reconstruction, replacing hard visibility tests with soft probabilistic weights to prevent discarding valuable information from noisy data [S48].

#### Hit Pixel Count Renderer
Projects Gaussians using `GSPlatRenderer.project` to get xys, depths, radii, conics, comp, num_tiles_hit, cov3d [S49, unofficial]. If anti-aliased, multiplies opacities by `comp[:, None]` [S49, unofficial]. Computes hit pixel count using `hit_pixel_count` with xys, depths, radii, conics, num_tiles_hit, opacities, img_height, img_width, block_width, returning count, opacity_score, alpha_score, visibility_score [S49, unofficial]. Parameters include `scaling_modifier` (float = 1.0), `anti_aliased` (bool = True), and `block_size` (int = 16) [S49, unofficial].

#### A-buffer Blending for Splatting
A blending technique using an A-buffer to remove high-frequency noise at patch boundaries and simulate a painterly effect while preserving individual splat curvature [S50]. For all pixels, if all fragments are sorted, retrieves the result from the A-buffer; if not, performs a step of bubble sort on the sorted fragments, performs an alpha blend step, updates the A-buffer, and sets the result [S50]. Two-pass weighted Gaussian blur is implemented as an alternative for moving objects or camera navigation, where A-buffering might be too expensive [S50].

#### Splat Stacking
Copying a nearest-neighbour splat cluster into an empty adjacent voxel cell to fill space [S51, unofficial]. Visual coherence issues arise: only 60% of source voxels find an empty adjacent cell on the butterfly scene; SH coefficients are not copied resulting in slightly flat shading; noticeable visual seam at source/target boundary [S51, unofficial]. Performance: p95 10.6 ms across 200-op session; 121/200 ops committed; 4,735 splats stacked; subjective coherence rated 3/5 [S51, unofficial].

#### Fast Differential Techniques
Techniques for object-order rendering that use fast differential methods to determine the screen-space projection of points and to rasterize their footprints [S52, book].

#### Object-Space Splatting on Multicomputers
Iterates over each tile, fetches all macros that project onto the current tile, iterates over each fetched macro in view order, and iterates over each voxel within the macro in view order [S53, unofficial].

#### Lightplane Splatter Normalization
A normalization process for hash representations (voxel grids or triplanes) used in the Splatter operator to ensure splatted feature magnitudes are comparable to input view features, beneficial for learning [S54]. Initializes hash $\theta$ to zero, splats features of the input image into $\theta$ by accumulating $v_{ij}$ to the hash cell containing $x_{ij}$, using the same trilinear/bilinear weights used in the Renderer operator to sample $\theta$ [S54]. Creates a second set of weight maps with spatial dimensions matching the input image features but with a feature dimension of 1, splats these weight maps into $\theta_{weight}$, deactivating MLPs and suspending sampling from prior hash representations to tally frequency and weights [S54]. Normalizes $\theta$ by dividing it by $\theta_{weight}$ ($\theta/\theta_{weight}$) [S54]. Manually caches $\theta_{weight}$ to normalize gradients during backpropagation, as $\theta$ is memory-intensive and caching it increases memory usage [S54]. Performing splatting twice adds time and memory overhead; $\theta$ is memory-intensive while $\theta_{weight}$ is lightweight (feature dimension 1); caching heavy $\theta$ in PyTorch during normalization increases memory usage [S54].

#### ReSTIR Path Tracing
An adaptation of GeoSplatting that incorporates path tracing for physically correct indirect lighting, replacing the one-bounce ray tracing with learnable SH coefficients for indirect terms [S55]. Follows NVDiffrecmc to use one-bounce ray tracing for the rendering equation in the standard pipeline (baseline context), incorporates ReSTIR to conduct efficient path tracing, following the approach in MIRRES [S55]. Training speed cost: 3x slower than the standard GeoSplatting pipeline [S55].

#### Splat Blending: 3D View-Dependent Portal
A technique to blend virtual splat scenes with physical scenes by rendering the virtual scene onto specific geometry (portals), making the splat invisible unless viewed through the portal [S56]. Developers drag the VirtualEyeMaterial onto any 'splat-revealing' mesh geometry and tag the splats to be masked accordingly [S56]. The VirtualEyeRenderer samples the stereoscopic render texture (provided by two eye-aligned cameras) in image space; developers customize rendering layers to ensure only desired virtual splat geometry is rendered [S56].

#### Max et al. Homogeneous Splatting
An algorithm for fast generation and display of smoke through a vector field, proving that rendering order is immaterial for homogeneous color density clouds [S57]. No back-to-front or front-to-back sorting is required for density clouds employing only a single color [S57].

#### Splat Transform Palette
Applies a transformation to a subset of splats by updating a transform palette and remapping instance indices, supporting undo via inverse palette mapping [S58, unofficial]. Iterates all instances; for each selected instance, updates its `transformIndex` using `paletteMap.get(instances.transformIndex(i))` [S58, unofficial]. Calls `splat.updatePositions()` to propagate changes [S58, unofficial]. Undo: creates `inverseMap`, restores original `transformIndex` for selected instances, frees palette entries, and calls `updatePositions()` [S58, unofficial]. Transform palette stores `Mat4` per index; instances reference palette via `instances.transformIndex(i)` [S58, unofficial].

#### Particle Hierarchy with Depth Impostors
Groups a collection of particles determined from a given direction together as a block, replaces the image of the particles with the block, generates a depth impostor for each block, renders the particle blocks one by one, storing separate volume–light interactions with the particles in textures, sorts the blocks for the viewing direction, and renders the blocks in back-to-front order in the rendering pass [S59].

#### Web-Based Splat Export
Conversion of any selected LOD into a packed .splat asset to separate the reconstruction backend from the viewer frontend [S60]. Each primitive is stored using a compact layout containing position, scale, RGBA color, and packed quaternion orientation [S60].

#### Neighbor Smoothing
A smoothing operation applied to splat positions every 100 steps to reduce noise [S61, unofficial]. Checks if `smooth_strength > 0`, `step > 0`, and `step % 100 == 0`, then calls `smooth_splat_field(splats, strength=smooth_strength)` [S61, unofficial]. `smooth_strength` is the strength of smoothing [S61, unofficial].

## Background
Splatting was introduced as a forward projection, object-order method for volume rendering [S3, unofficial]. Unlike ray casting, which shoots rays from the eye, splatting iterates through the volume and "throws" each voxel onto the image plane [S3, unofficial]. When a voxel hits the image plane, it leaves a 2D footprint known as a "splat" [S3, unofficial]. To avoid a blocky image, the discrete voxel data must be reconstructed into a continuous function using a spherically symmetric 3D filter kernel, such as a Gaussian kernel, which is integrated along one dimension to create a 2D filter footprint on the screen [S3, unofficial]. The footprints from all voxels are then composited together to form the final image [S3, unofficial].

The method is considered one of the four main paradigms of volume rendering [S23, unofficial]. It is particularly efficient for sparse data and can be implemented on most graphic cards requiring only two-dimensional texture support and basic blending [S10]. Splatting forces reconstruction and integration to be performed on a per-splat basis, which can cause incorrect results where splats overlap, particularly noticeable when traversal order changes during animation [S6, unofficial]. However, it offers an inherent speed advantage over ray casting because the convolution is precomputed, and every voxel is splatted exactly once [S6, unofficial].

Splatting is the preferred technique for generating X-ray projection images from volumes, as the summation of pre-integrated reconstruction kernels is both faster and more accurate than ray-casting approaches [S6, unofficial]. It has been applied to tomographic medical imaging devices such as CT and PET [S6, unofficial].

## Sources
[S1] PPT - Volume Rendering, Part 2 PowerPoint Presentation, free download - ID:2205448, https://slideserve.com/walter/volume-rendering-part-2-powerpoint-ppt-presentation, fetched 2026-10-24 (unofficial)
[S2] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S3] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S4] Accelerate Volume Splatting by Using Run Length Encoding, https://doi.org/10.1007/3-540-44860-8_94, fetched 2026-10-26
[S5] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S6] DTIC ADA363073: Perspective Splatting, https://archive.org/details/DTIC_ADA363073, fetched 2026-10-26 (unofficial)
[S7] Shear-warp factorization volume rendering visualization system, https://archive.org/details/0162018299360, fetched 2026-10-26 (unofficial)
[S8] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S9] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S10] Innovative Computing Systems in Volume Rendering for the Medical Images, https://doi.org/10.1145/3003733.3003752, fetched 2026-11-01
[S11] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S12] Multivariate volume rendering, https://www.osti.gov/biblio/495676, fetched 2026-10-26 (unofficial)
[S13] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S14] DTIC ADA296601: An Investigation of the Parallel Implementation of Two Volume Visualization Techniques on the nCUBE 2., https://archive.org/details/DTIC_ADA296601, fetched 2026-10-26 (unofficial)
[S15] Splatting Explained | The Idea Behind Gaussian Splatting, https://www.youtube.com/watch?v=MvGLpOjEZ8I, fetched 2026-10-27 (unofficial)
[S16] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S17] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S18] 14 Rendering Volume and Subsurface Scattering - Foundations of Visual ..., https://learnvisualcomputing.github.io/rendering-rte.html, fetched 2026-10-27
[S19] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S20] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S21] PDF Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S22] (PDF) EWA volume splatting - ResearchGate, https://www.researchgate.net/publication/48546966_EWA_volume_splatting, fetched 2026-10-28 (unofficial)
[S23] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S24] Visualization, https://www.cs.cmu.edu/~jkh/462_s07/24_visualization.pdf, fetched 2026-10-27 (unofficial)
[S25] Fast volume rendering using a shear-warp factorisation ... - ResearchGate, https://www.researchgate.net/publication/243763776_Fast_volume_rendering_using_a_shear-warp_factorisation_of_the_viewing_transform, fetched 2026-10-27 (abstract only, unofficial)
[S26] Volume Rendering, https://docslib.org/doc/4315965/volume-rendering, fetched 2026-10-28 (unofficial)
[S27] Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, https://github.com/Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, fetched 2026-10-28 (unofficial)
[S28] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
[S29] The Principles and Practice of Computed Tomography Volume Rendering, https://www.flyriver.com/g/ct-volume-rendering, fetched 2026-10-28 (unofficial)
[S30] New techniques in 3D scalar and vector field visualization, https://digital.library.unt.edu/ark:/67531/metadc1384657/?q=volume splatting, fetched 2026-10-28 (unofficial)
[S31] Splatting Without The Blur - Stony Brook University, https://www3.cs.stonybrook.edu/~mueller/research/blur/, fetched 2026-10-28 (abstract only, unofficial)
[S32] PDF Fundamental Idea of Splatting - Stony Brook University, https://www3.cs.stonybrook.edu/~qin/courses/visualization/visualization-splatting.pdf, fetched 2026-10-28 (unofficial)
[S33] Edge Preservation in Volume Rendering Using Splatting, https://web.eecs.utk.edu/~huangj/papers/edgesplat.pdf, fetched 2026-10-28
[S34] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
[S35] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S36] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S37] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S38] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S39] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S41] 3D Gaussian Splatting 入门原创, https://blog.csdn.net/qq_35831906/article/details/143322205, fetched 2026-10-30 (unofficial)
[S42] Volume visualization, https://dl.acm.org/doi/pdf/10.1145/234313.234383, fetched 2026-11-01
[S43] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S44] Indirect volume rendering, https://slidetodoc.com/direct-volume-rendering-what-is-volume-rendering-accumulate/, fetched 2026-10-29 (unofficial)
[S45] PRoGS: Progressive Rendering of Gaussian Splats, https://doi.org/10.1109/wacv61041.2025.00308, fetched 2026-10-26
[S46] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S47] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S48] Point-Based Neural Rendering with Per-View Optimization, https://www.youtube.com/watch?v=TupOewenSAk, fetched 2026-10-31
[S49] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S50] Stroke-based splatting: an efficient multi-resolution point cloud visualization technique, https://doi.org/10.1007/s00371-017-1420-7, fetched 2026-10-26
[S51] stevekwon211/splatcarve, https://github.com/stevekwon211/splatcarve, fetched 2026-10-27 (unofficial)
[S52] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S53] DTIC ADA236632: Taxonomy and Algorithms for Volume Rendering on Multicomputers, https://archive.org/details/DTIC_ADA236632, fetched 2026-10-26 (unofficial)
[S54] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
[S55] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30
[S56] SplatXR: A Toolkit for Multi-Layered Extended Reality via On-Headset 3D Gaussian Splatting, https://arxiv.org/abs/2610.26338, fetched 2026-10-26
[S57] Real-time slicing of data space, https://www.osti.gov/biblio/632502, fetched 2026-10-26
[S58] playcanvas/supersplat, https://github.com/playcanvas/supersplat, fetched 2026-10-27 (unofficial)
[S59] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S60] PanoGS: Foundation-Depth-Guided High-Resolution Gaussian Splatting from Sparse Panoramic Images for Interactive Web3D Explora..., https://albertojaspe.net/publications/2026-Web3D-PanoGS.pdf, fetched 2026-10-29
[S61] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
