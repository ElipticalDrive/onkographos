# Splatting
## Overview
Splatting is an object-order volume rendering technique that decomposes a volumetric scalar field into explicit geometric or parametric primitives (such as voxels, points, or Gaussians) and projects them onto the 2D image plane [S3, S5, S8, unofficial]. It solves the problem of efficiently rendering large volumetric datasets by distributing each primitive's contribution to a neighborhood of pixels via a reconstruction kernel, rather than sampling along rays from the eye [S3, S5, S6, unofficial]. Unlike ray-casting, which computes one pixel at a time, splatting computes the contribution of each voxel to all affected pixels simultaneously [S5, S6, unofficial]. It leverages GPU rasterization hardware for real-time performance, requiring only two-dimensional texture support and basic blending [S10]. It is distinguished from its siblings by its forward-projection nature, where each voxel is projected independently onto the image plane [S8, unofficial], and its reliance on compositing overlapping footprints, which requires correct depth ordering for transparency [S6, S8, unofficial].

## Shared principles
The splatting family shares the following mechanism, terms, and mathematical foundations:
1.  **Object-Order Projection:** Iterates through volume primitives and projects them onto the image plane, computing each voxel's contribution to all affected pixels simultaneously [S3, S5, S8, unofficial].
2.  **Primitive Decomposition:** Decomposes the scalar field into explicit geometric or parametric primitives (voxels, points, or Gaussians) [S1, S3, unofficial][S18].
3.  **Kernel-Based Footprint:** Distributes each primitive's contribution to a neighborhood of pixels using a reconstruction kernel (e.g., Gaussian or EWA), creating a 2D footprint on the screen [S3, S7, unofficial][S18].
4.  **Depth-Ordered Compositing:** Accumulates projected footprints onto the image plane using alpha blending or additive accumulation in strict front-to-back or back-to-front order to handle transparency correctly [S1, unofficial][S18][S21, book].
5.  **Hardware Acceleration:** Relies on GPU rasterization pipelines, typically utilizing two-dimensional texture support and basic blending for real-time performance [S10][S13, unofficial].

## Subtopics

### [Motion-Blurred Splats](1343-motion-blurred-splats.md)
Approximates temporal integration by stretching splat footprints along projected motion vectors to smooth flickering artifacts.

### [Rendering Pipelines and Passes](1411-rendering-pipelines-and-passes.md)
Defines the structural organization of stages for visibility, accumulation, and normalization in splatting.

### [Slice-by-Slice (Sheet Buffer) Splatting](2110-slice-by-slice-sheet-buffer-splatting.md)
Organizes splats into cache-sheets aligned parallel to the volume face most closely parallel to the image plane, trading "sparkling" for "popping" artifacts at 45° views.

### [3D Gaussian Splatting](2812-3d-gaussian-splatting.md)
Models scenes as learnable 3D Gaussian ellipsoids rendered via differentiable tile-based rasterization, solving the computational bottleneck of NeRFs.

### [Ultrafast Spatial Texture-Atlas Splatting](3245-ultrafast-spatial-texture-atlas-splatting.md)
Bakes high-frequency texture into a 2D atlas to eliminate runtime neural inference, achieving 7–9× faster rendering than 3DGS.

### [Lighting and Material Interaction](3851-lighting-and-material-interaction.md)

### [Multi-View Splatting Pipeline with Fill-Rate Filtering](4689-multi-view-splatting-pipeline-with-fill-rate-filtering.md)
Filters multi-view outputs based on pixel coverage density to ensure structured quality for dataset generation.

### [BCC Grid Rendering](4786-bcc-grid-rendering.md)
Maps volumetric data onto a Body-Centered Cartesian lattice to reduce sample points, assuming spherically bandlimited signals.

### [Hierarchical and Multi-Resolution Splatting](5618-hierarchical-and-multi-resolution-splatting.md)
Uses spatial hierarchies (octrees, pyramids) for adaptive Level of Detail (LOD) selection to reduce computational cost.

### [Vertex-Based Leaf Node Derivation](7234-vertex-based-leaf-node-derivation.md)
Constructs leaf nodes by mapping mesh vertices directly to bounding spheres, solving primitive generation for vertex clouds.

### [Gsplat Transformation](7308-gsplat-transformation.md)
Applies affine and color modifications to 3D Gaussian splats efficiently in memory.

### [Optimization and Culling](8124-optimization-and-culling.md)
Accelerates rendering via geometric filtering, opacity-based skipping, or temporal stabilization.

### [Hybrid and Parallel Rendering](8125-hybrid-and-parallel-rendering.md)
Combines splatting with ray casting for geometric accuracy or distributes workload across processors.

### [Splat Sorting and Composition](8126-splat-sorting-and-composition.md)
The fundamental mechanism of ordering primitives by depth and accumulating via alpha blending to resolve occlusion.

### [AMR Splatting with FFT](8348-amr-splatting-with-fft.md)
Converts AMR cells to points and convolves with a Gaussian kernel via FFT to produce MIP-like summation plots.

### [Silhouette Splatting](8357-silhouette-splatting.md)
Projects irregular grid cells by triangulating their convex hulls; abandoned due to artifacts.

### [Splat Kernels and Footprints](8724-splat-kernels-and-footprints.md)
Defines the spatial weighting function and geometric support for projecting primitives, managing aliasing and continuity.

### [Significant Voxel Extraction](9025-significant-voxel-extraction.md)
Preprocessing technique extracting only visually significant voxels to accelerate rendering.

### [Particle and Fluid Simulation](9118-particle-and-fluid-simulation.md)
Renders volumetric phenomena by decomposing the medium into discrete, time-evolving particles.

### [gsplat](9438-gsplat.md)
A unified, high-performance API for constrained environments, improving rasterization and training backends.

### [Fuse-and-Refine Integration into DepthSplat](9958-fuse-and-refine-integration-into-depthsplat.md)
Enhances feature aggregation for higher fidelity 3DGS from sparse views.

### [Data Structure and Storage](10326-data-structure-and-storage.md)
Defines memory layouts and storage mechanisms for efficient GPU rasterization and LOD streaming.

### [Texture Stretch Weighting](11508-texture-stretch-weighting.md)
A scalar weight $w_{TS} = \lambda_{\text{minor}} / \lambda_{\text{major}}$ penalizing grazing angles to compensate for weighted average pooling artifacts.

### [AstroSplat Render Modes](12010-astrosplat-render-modes.md)
Provides Basic (speed/clarity) and Enhanced (perceptual depth cues) visualization strategies.

### [Two-Pass Surfel Rendering with Enlarged Splat](12325-two-pass-surfel-rendering-with-enlarged-splat.md)
Resolves sharp boundary artifacts by separating visibility and shading into two passes.

### [Stroke-based splatting](12479-stroke-based-splatting.md)
Shapes splats as brush strokes oriented by tangent vectors for painterly point cloud visualization.

### [Splat Picking](13399-splat-picking.md)
Identifies splats under a cursor at sub-frame latency for interactive selection.

### [Vector Splatting](14545-vector-splatting.md)
Visualizes vector fields by embedding directional indicators into scalar reconstruction texture maps.

### [Anti-Aliasing Techniques](16275-anti-aliasing-techniques.md)
Addresses sampling artifacts by scaling footprints, attenuating energy, or using temporal denoising.

### [Differentiable Rendering](16276-differentiable-rendering.md)
Formulates rendering as a differentiable function for gradient-based optimization of scene parameters.

### [Appearance Optimization Module](17884-appearance-optimization-module.md)
Refines Gaussian colors using per-image embeddings and viewing directions.

### [Web 3D Gaussian Splatting](18045-web-3d-gaussian-splatting.md)
Renders 3DGS in browsers using WebGL2 and instanced quads without native plugins.

### [Rasterization-based Splatting Pipeline](18314-rasterization-based-splatting-pipeline.md)
Decomposes data into primitives, transforms them, and rasterizes as 2D footprints for real-time performance.

### [Interval Set Splatting](18390-interval-set-splatting.md)
Renders specific value ranges using binary search on sorted lists for rapid, selective visualization.

### [Data Slicing / Interval Set Rendering](18391-data-slicing-interval-set-rendering.md)
Rapidly selects and renders scalar field intervals using pre-sorted lists to avoid back-to-front sorting.

### [Splat Physics: Phantom Mesh Generation](18483-splat-physics-phantom-mesh-generation.md)
Augments splats with a phantom mesh for physics simulations like collision detection.

### [Encoder Architecture for Variational Gaussians](18744-encoder-architecture-for-variational-gaussians.md)
Encodes reference views into variational 3D Gaussians, modeling uncertainty in geometry and appearance.

### [Texture Splatting](19892-texture-splatting.md)
Uses texture-mapped primitives to decouple geometry from color storage, retrieving properties via texture lookups.

### Extinction-based splatting
A rendering solution that uses extinction (density) instead of learned opacity to analyze the difference between opacity-based and accurate volumetric rendering [S43]. For small numbers of primitives, extinction-based splatting performs better; with more primitives, opacity splatting performs best [S43].

### Coherent Projection (Scanline Algorithm)
A scanline algorithm much faster than splatting for parallel projection by scan converting depth information behind each projected polygon [S44, unofficial]. It integrates interpolated data and color samples at each scan converting step to account for raycasting-like accuracy [S44, unofficial].

### Object-level rendering
A method to segment splats by object and prioritize them based on summed contribution, allowing high-quality representation for important objects [S45]. It segments splats, finds their contribution, prioritizes objects, and sends higher-quality representations for important ones [S45].

### REdiSplats
A method that ray traces flat 3D Gaussians aligned to mesh-based disks, allowing control of Gaussians by editing mesh vertices [S46].

### 3D Splatting
A rendering technique used to generate volume-sampled tools on-the-fly for interactive sculpting operations (e.g., 'sawing'), preventing object space aliasing while achieving interactive speed [S47, unofficial]. It generates the tool using a UI and renders it using 3D splatting [S47, unofficial].

### Probabilistic Depth Testing for Point-Based Rendering
A method to determine visibility in novel views by incorporating depth uncertainty from MVS reconstruction, replacing hard visibility tests with soft probabilistic weights to prevent discarding valuable information from noisy data [S48].

### Hit Pixel Count Renderer
Projects Gaussians using `GSPlatRenderer.project` to get `xys`, `depths`, `radii`, `conics`, `comp`, `num_tiles_hit`, `cov3d` [S49, unofficial]. If `anti_aliased` is True, multiplies opacities by `comp[:, None]` [S49, unofficial]. Computes hit pixel count using `hit_pixel_count` with parameters `scaling_modifier` (default 1.0), `anti_aliased` (default True), and `block_size` (default 16) [S49, unofficial].

### A-buffer Blending for Splatting
A blending technique using an A-buffer to remove high-frequency noise at patch boundaries and simulate a painterly effect while preserving individual splat curvature [S50]. For all pixels, if fragments are sorted, retrieves the result; if not, performs a step of bubble sort, alpha blend, updates the A-buffer, and sets the result [S50]. Two-pass weighted Gaussian blur is an alternative for moving objects [S50].

### Splat Stacking
Copying a nearest-neighbour splat cluster into an empty adjacent voxel cell to fill space [S51, unofficial]. Visual coherence issues arise: only 60% of source voxels find an empty adjacent cell on the butterfly scene; SH coefficients are not copied, resulting in slightly flat shading and noticeable visual seams [S51, unofficial]. Performance: p95 10.6 ms across 200-op session; 121/200 ops committed; 4,735 splats stacked; subjective coherence rated 3/5 [S51, unofficial].

### Fast Differential Techniques
Techniques for object-order rendering that use fast differential methods to determine the screen-space projection of points and to rasterize their footprints [S52, book].

### Object-Space Splatting on Multicomputers
Iterates over each tile, fetches all macros projecting onto the current tile, iterates over each fetched macro in view order, and iterates over each voxel within the macro in view order [S53, unofficial].

### Lightplane Splatter Normalization
A normalization process for hash representations used in the Splatter operator to ensure splatted feature magnitudes are comparable to input view features [S54]. Initializes hash $\theta$ to zero, splats features into $\theta$, creates weight maps, splats them into $\theta_{weight}$, and normalizes $\theta$ by $\theta_{weight}$ [S54]. Manually caches $\theta_{weight}$ to normalize gradients, as caching $\theta$ increases memory usage [S54]. Performing splatting twice adds time and memory overhead [S54].

### ReSTIR Path Tracing
An adaptation of GeoSplatting that incorporates path tracing for physically correct indirect lighting, replacing the one-bounce ray tracing with learnable SH coefficients for indirect terms [S55]. Follows NVDiffrecmc for one-bounce ray tracing and incorporates ReSTIR for efficient path tracing [S55]. Training speed cost is 3x slower than standard GeoSplatting [S55].

### Splat Blending: 3D View-Dependent Portal
A technique to blend virtual splat scenes with physical scenes by rendering the virtual scene onto specific geometry (portals), making the splat invisible unless viewed through the portal [S56]. Developers drag the VirtualEyeMaterial onto 'splat-revealing' mesh geometry and tag splats to be masked [S56]. The VirtualEyeRenderer samples the stereoscopic render texture in image space [S56].

### Max et al. Homogeneous Splatting
An algorithm for fast generation and display of smoke through a vector field, proving that rendering order is immaterial for homogeneous color density clouds [S57]. No back-to-front or front-to-back sorting is required for density clouds employing only a single color [S57].

### Splat Transform Palette
Applies a transformation to a subset of splats by updating a transform palette and remapping instance indices, supporting undo via inverse palette mapping [S58, unofficial]. Iterates all instances, updates `transformIndex` via `paletteMap`, allocates new palette entries, updates palette by multiplying transforms, and calls `splat.updatePositions()` [S58, unofficial]. Undo creates `inverseMap`, restores `transformIndex`, frees palette entries, and calls `updatePositions()` [S58, unofficial]. The transform palette stores `Mat4` per index; instances reference palette via `instances.transformIndex(i)` [S58, unofficial].

### Particle Hierarchy with Depth Impostors
Groups particles determined from a given direction together as a block, replaces the image with the block, generates a depth impostor for each block, renders blocks one by one storing volume–light interactions in textures, sorts blocks for the viewing direction, and renders them in back-to-front order [S59].

### Web-Based Splat Export
Conversion of any selected LOD into a packed `.splat` asset to separate the reconstruction backend from the viewer frontend [S60]. Each primitive is stored using a compact layout containing position, scale, RGBA color, and packed quaternion orientation [S60].

### Neighbor Smoothing
A smoothing operation applied to splat positions every 100 steps to reduce noise [S61, unofficial]. Checks if `smooth_strength > 0`, `step > 0`, and `step % 100 == 0`, then calls `smooth_splat_field(splats, strength=smooth_strength)` [S61, unofficial].

## Background
Splatting was introduced as a forward-projection, object-order volume rendering technique [S3, S6, S8, unofficial]. It was developed to address the computational inefficiencies of ray-casting by precomputing reconstruction kernels and distributing voxel contributions to image pixels [S6, S7, unofficial]. The method gained prominence for its suitability for hardware acceleration, leveraging two-dimensional texture support and basic blending on commodity graphics cards [S10][S13, unofficial]. Early implementations used axis-aligned sheet buffers to manage sorting and compositing, though this approach introduced artifacts at 45-degree viewing angles [S4]. Subsequent developments included EWA splatting to handle perspective distortion [S27, unofficial], and more recently, 3D Gaussian Splatting, which replaced implicit neural radiance fields with explicit, differentiable Gaussian primitives for novel view synthesis [S1, S8, unofficial]. Splatting is widely used in medical imaging, scientific visualization, and increasingly in real-time graphics and neural rendering pipelines [S1, unofficial][S10][S13, S23, S41, unofficial].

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
[S19] Volume Rendering Mathematical models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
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
