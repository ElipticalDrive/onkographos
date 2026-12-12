# 3D Gaussian Splatting Implementation Details

Also called: 3DGS CUDA kernel implementation, GS Implementation Parameters, GSGEN Implementation Details, Gaussian Splatting Training Configuration, gsplat implementation details, half-precision rasterization implementation

## Overview
  It sets itself apart from general optimization descriptions by providing concrete hyperparameters (e.g., learning rates, opacity thresholds) and low-level implementation choices (e.g., half-precision rasterization, specific densification intervals) necessary for reproducibility [S1, S2, S3].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images with known camera poses (intrinsics $K$, extrinsics $R, t$) [S3].
*   An initial sparse point cloud (typically from Structure-from-Motion, SfM) [S14].
*   Training hyperparameters: learning rate, number of iterations, densification intervals, and thresholds [S1, S3].

**Outputs:**
*   A set of $M$ 3D Gaussian primitives $\{G_i\}_{i=1}^M$, where each primitive is defined by:
    *   Mean position $\mu_i \in \mathbb{R}^3$ [S11].
    *   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, parameterized by a rotation matrix $R_i \in SO(3)$ and a scaling vector $s_i \in \mathbb{R}^3$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$, where $S_i = \text{diag}(s_i)$ [S9].
    *   Opacity $\alpha_i \in [0, 1]$ [S9].
    *   Spherical Harmonic (SH) coefficients $c_{i,lm}$ for view-dependent color, where $l$ is the degree and $m$ is the order [S3].

### Data Structures
 
*   **Position:** 3 floats ($x, y, z$) [S11].
*   **Rotation:** 4 floats (quaternion $q_w, q_x, q_y, q_z$) or 9 floats (rotation matrix) [S9].
*   **Scale:** 3 floats ($s_x, s_y, s_z$) [S9].
*   **Opacity:** 1 float [S9].
 For $L=1$, there are $3 \times (L+1)^2 = 12$ coefficients per color channel (RGB), totaling 36 floats [S3]. For $L=0$, only 3 floats (DC color) are stored [S14].
*   **Optimizer States:** If using Adam, two additional arrays of the same size as the parameters are required for first and second moment estimates [S3].

### Numbered Steps

1.  **Initialization:**
    *   Initialize Gaussian positions $\mu_i$ from the SfM point cloud [S14].
    *   Initialize scales $s_i$ based on the distance to the $k$-nearest neighbors in the point cloud [S1].
    *   Initialize rotations $R_i$ to identity [S1].
    *   Initialize opacities $\alpha_i$ to a small constant (e.g., 0.1) [S1].
    

2.  **Forward Pass (Rasterization):**
    *   For each camera view:
         The 2D covariance $\Sigma'$ is computed as $\Sigma' = J W \Sigma W^T J^T$, where $W$ is the view transformation matrix and $J$ is the Jacobian of the affine approximation of the projection transformation [S1].
        *   Compute the 2D mean $\mu'$ and opacity $\alpha$ [S1].
        *   Sort Gaussians by depth for each tile (or globally) [S1].
        *   Rasterize: For each pixel, iterate through the sorted Gaussians. Compute the contribution $C_i = \alpha_i \prod_{j < i} (1 - \alpha_j) c_i$ and accumulate the color $C = \sum C_i$ and opacity $A = 1 - \prod (1 - \alpha_i)$ [S1].
        *   *Half-Precision Optimization:* Use half-precision (FP16) memory fetches for feature vectors during rasterization to reduce register pressure [S2]. Apply an automatic scaling factor to loss values to improve half-precision training stability [S2].

3.  **Loss Computation:**
     Common losses include L1 loss and D-SSIM [S3, S12].
    *   $\mathcal{L} = (1 - \lambda) \mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}}$, where $\lambda$ is a weight (e.g., 0.2) [S12].

4.  **Backward Pass (Gradient Computation):**
    *   Compute gradients of the loss with respect to all Gaussian parameters ($\mu, R, s, \alpha, c$) using automatic differentiation [S3].
     Direct FP16 computation can yield average absolute alpha errors of $6.75 \times 10^{-5}$ relative to FP32 for a 32x32 Gaussian [S17, unofficial].

5.  **Optimization Step:**
    *   Update parameters using the Adam optimizer with a learning rate of $1 \times 10^{-3}$ [S3].

6.  **Densification and Pruning (Every $K$ iterations):**
    *   **Splitting:** Split Gaussians with large view-space position gradients. Threshold $T_{pos} = 0.02$ [S1].
    *   **Cloning:** Clone Gaussians with small scales to increase density in under-represented areas [S1].
    *   **Pruning:** Remove Gaussians with opacity $\alpha < \alpha_{min} = 0.05$ and those with excessively large world-space or view-space radius [S1].
    *   **Compactness:** Perform compactness-based densification every 1000 iterations [S1].

### Formulas

**2D Covariance Projection:**
$$ \Sigma' = J W \Sigma W^T J^T $$
Where:

**Opacity Update:**
$$ \alpha_i^{new} = \text{sigmoid}(\alpha_i^{old} + \Delta \alpha_i) $$
Where $\Delta \alpha_i$ is the gradient update [S1].

**Multi-Scale Constraint (for large scenes):**
$$ \gamma(\mu) = \begin{cases} 1 & \text{if } \|\mu - c\|^2 < 2r \\ \|\mu - c\|^2 / r - 1 & \text{if } \|\mu - c\|^2 \ge 2r \end{cases} $$
Where:
*   $r$ is the scene radius.
*   $c$ is the center of cameras.

*   Elimination if $\max(s) > b \cdot \gamma(\mu)$ [S6].

### Parameters
*   **Learning Rate:** $1 \times 10^{-3}$ for Adam [S3].
*   **SH Degree:** 1 (default), 0 for lightweight initialization [S3, S14].
*   **Densification Interval:** Every 100 iterations for splitting/cloning, every 1000 for compactness [S1].
*   **Pruning Interval:** Every 200 iterations [S1].
*   **Opacity Threshold ($\alpha_{min}$):** 0.05 [S1].
*   **Gradient Threshold ($T_{pos}$):** 0.02 [S1].
*   **Scale Thresholds ($g, b$):** Not given in the sources [S6].
*   **Scene Radius ($r$):** Not given in the sources [S6].

### Edge Cases and Pitfalls
  Use mixed-precision or fixed-point representation for large-magnitude intermediate values [S17, unofficial].
 Use linear surrogates for these tails [S1].
*   **Uniform Blur:** If predicting per-Gaussian scale offsets for defocus blur, predicting a constant offset degrades to a uniform Gaussian blur, failing to model spatially varying blurriness [S4].
*   **Interpolation Errors:** In viewpoint transformation methods, rendering quality degrades as the number of consecutively transformed frames increases due to accumulated interpolation errors [S7].

### Pseudocode

The exact implementation of the training loop, rasterization, and densification steps is hardware-dependent and not fully specified in the sources.

## Subtopics

### [DeSplat](12925-desplat.md)
DeSplat is a method for distractor-free novel view synthesis that decomposes the 3D Gaussian Splatting (3DGS) scene representation into two distinct sets of Gaussian primitives: static scene Gaussians ($G_s$) and per-view distractor Gaussians ($G_d$). It solves the problem of transient occluders (e.g., pedestrians, vehicles) corrupting the static 3D reconstruction by separating them from the permanent scene geometry without relying on external semantic segmentation models or pre-trained neural networks. Unlike sibling methods that use foundation models for detection or complex neural appearance encoders for separation, DeSplat relies solely on volume rendering and photometric loss, allowing independent rendering of static elements and transient components while maintaining the speed of standard Gaussian splatting.

### [360 Gaussian Splatting](12929-360-gaussian-splatting.md)
360 Gaussian Splatting is a method for generating high-quality 3D spatial representations from 360-degree camera images by combining OpenSfM for sparse point cloud generation and Gaussian Splatting for dense Gaussian conversion. It solves the problem that standard Gaussian Splatting assumes perspective cameras and cannot directly process equirectangular images from 360-degree cameras, a limitation that previously forced users to crop or split images. It sets itself apart from standard implementations by modifying the differentiable rasterization module to support spherical rendering and using OpenSfM, which natively supports equirectangular inputs, unlike Colmap.

### [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md)
This family of methods extends standard 3D Gaussian Splatting (3DGS) by integrating explicit geometric priors, surface constraints, or physical models into the scene representation and optimization process [G]. While base 3DGS relies on volumetric alpha-blending of soft Gaussians, which can result in floating artifacts and ambiguous geometry, these methods enforce alignment with underlying structures such as meshes, CAD models, or Signed Distance Fields (SDFs) [G]. They differ from sibling methods like [Gaussian Representation and Truncation](12855-gaussian-representation-and-truncation.md) by focusing on spatial fidelity and structural regularization rather than density evaluation or color modulation, and from [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by integrating geometry directly into the differentiable training loop rather than post-processing [G].

### [Perceptual Wrapper](15438-perceptual-wrapper.md)
The Perceptual Wrapper (PW) is a plug-and-play 2D module that enhances the rendered outputs of existing 3D Gaussian Splatting (3DGS) representations by synthesizing high-frequency texture details in a content- and view-dependent manner. It addresses the limitation of standard 3DGS in rendering sharp textures, particularly under memory-constrained or rate-distortion-optimized (RDO) pipelines where blurriness is exacerbated. Unlike methods that modify the 3D primitive densification or loss functions directly (e.g., Perceptual-GS), PW operates as a post-processing synthesis network in the image domain, conditioned on pseudo-random Gaussian noise and Plücker embeddings, and is trained using Wasserstein Distortion (WD) loss.

### [Inverse and Internal Rendering](15764-inverse-and-internal-rendering.md)
Inverse and Internal Rendering extends 3D Gaussian Splatting (3DGS) to handle scenarios where standard surface-based supervision is insufficient or unavailable, specifically targeting internal volumetric structures, unknown lighting conditions, and global illumination effects. It solves the problem that conventional 3DGS optimizes only camera-visible surfaces, leaving occluded interiors empty, and relies on known camera poses and direct lighting [G]. This family sets itself apart from standard 3DGS by introducing plane-based cross-sectional supervision for internal reconstruction, pose-free conditional splatting for sliced data [15745-inner-3d-gaussian-splatting.md], and analytical gradient propagation through global illumination solvers for material and lighting optimization [23297-gradient-calculation-for-global-illumination.md].

### [Gaussian Frosting](15863-gaussian-frosting.md)
Gaussian Frosting is a mesh-based radiance field representation that augments a base triangle mesh with an adaptive layer of 3D Gaussians, termed the "Frosting," to capture fine volumetric details such as hair or grass while maintaining the editability of a surface mesh. It solves the inefficiency of unconstrained densification in fuzzy areas and the loss of volumetric quality in surface-only methods by allowing users to specify a fixed Gaussian budget ($N$) and adapting the layer thickness locally to material properties. Unlike SuGaR, which flattens Gaussians onto the mesh surface, Frosting preserves rendering quality for complex materials by maintaining a variable-thickness layer.

### [Semantic and Language Integration](15930-semantic-and-language-integration.md)
Semantic and Language Integration extends 3D Gaussian Splatting by associating high-dimensional semantic or language embeddings with Gaussian primitives, enabling open-vocabulary querying, zero-shot segmentation, and semantic-aware scene editing. It differs from standard 3DGS by optimizing a joint loss that includes a contrastive loss framework to align 2D semantic maps with 3D Gaussian primitives alongside photometric loss, and it differs from NeRF-based semantic methods by leveraging explicit point-based rasterization to achieve real-time rendering speeds (e.g., 115.0 fps) compared to the slow ray-marching of implicit fields.

### [3D Difference-of-Gaussians (3D-DoG)](16198-3d-difference-of-gaussians-3d-dog.md)
3D Difference-of-Gaussians (3D-DoG) is a volumetric primitive variant designed to enhance the representation of fine geometric details and edges in compact 3D Gaussian Splatting models. It solves the limitation of standard smooth Gaussian kernels, which struggle to capture high-frequency details when the number of primitives is aggressively reduced. Unlike standard 3D Gaussians that only contribute positive density, the 3D-DoG models both positive and negative spatial responses, allowing it to implement color subtraction in $\alpha$-blending to sharpen boundaries.

### [Pruning and Density Control](16215-pruning-and-density-control.md)
Pruning and Density Control manages the population of 3D Gaussian primitives during the optimization of 3D Gaussian Splatting (3DGS) to balance reconstruction fidelity with computational efficiency [G]. It solves the problem of static initialization by dynamically adding, splitting, cloning, and removing primitives based on error metrics, ensuring that high-frequency details are fitted only after low-frequency structures are established [G].

### QuantumGS
QuantumGS is a hybrid quantum-classical framework that integrates Variational Quantum Circuits (VQCs) into the 3D Gaussian Splatting pipeline to capture high-frequency view-dependent effects, such as sharp reflections and transparency, which classical Multi-Layer Perceptrons (MLPs) struggle to model efficiently in low-parameter regimes [S1]. It distinguishes itself from standard view-dependent splatting by mapping viewing directions directly onto the Bloch sphere, leveraging the natural geometry of qubits to represent 3D directional data and achieving higher expressivity through quantum entanglement [S1].

### [Dynamic and Spacetime Modeling](16342-dynamic-and-spacetime-modeling.md)
Dynamic and Spacetime Modeling extends static 3D Gaussian Splatting to handle temporal evolution, enabling the reconstruction and real-time rendering of dynamic scenes from multi-view video sequences. It solves the problem of modeling complex motion, emerging and vanishing content, and temporal consistency, which static representations cannot capture. The family parameterizes Gaussian attributes as functions of time to enable real-time novel view synthesis of dynamic scenes.

### [Closed-Form Triangle Splatting (CF-Splat)](16773-closed-form-triangle-splatting-cf-splat.md)
Closed-Form Triangle Splatting (CF-Splat) is a method for efficient scene appearance estimation over a known mesh geometry using calibrated camera views. It formulates rendered pixel colors as a linear function of per-vertex spherical harmonic (SH) coefficients, allowing the global appearance to be solved via a single linear least-squares (LLS) problem rather than iterative nonlinear optimization. Unlike [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md), which relies on gradient-based optimization of millions of coupled Gaussian parameters, CF-Splat eliminates iterative updates, thereby avoiding local minima, reducing computation time by 27.5×–378.0×, and lowering peak GPU memory usage.

### [Softmax-GS](16854-softmax-gs.md)
Softmax-GS is a unified rendering and optimization method for 3D Gaussian Splatting that resolves view-inconsistency (popping artifacts) and diffuse boundaries by enforcing a softmax-based competition among overlapping Gaussians. Unlike standard 3D Gaussian Splatting, which assumes non-overlapping primitives, Softmax-GS relaxes this assumption to allow a continuous spectrum of visual behaviors from smooth color blending to sharp, winner-take-all boundaries. It differs from [DeSplat](12925-desplat.md) and [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by directly modeling overlap via softmax weights rather than re-sorting or stochastic mixing, and from [EVER](12925-desplat.md) by maintaining near-real-time rendering speeds while providing controllable boundary sharpness.

### [Student’s t-Primitive Representation](17072-student-s-t-primitive-representation.md)
Student’s t-Primitive Representation replaces standard Gaussian kernels with heavy-tailed Student’s t-distribution primitives to improve robustness against outliers and sparse-view ambiguity in volumetric reconstruction. It differs from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly modeling tail heaviness via the degrees of freedom parameter $\nu_i$, allowing the representation to handle sparse-view artifacts and outlier contamination more effectively than fixed-variance Gaussian splats.

### [Hierarchical, Graph-Based, and Adaptive Structures](17106-hierarchical-graph-based-and-adaptive-structures.md)
This family of methods extends standard 3D Gaussian Splatting (3DGS) by organizing the flat set of Gaussian primitives into structured representations—such as graphs, trees, grids, or multi-level hierarchies—to solve problems of scalability, memory efficiency, aliasing, and geometric coherence [G]. While standard 3DGS treats Gaussians as an unstructured list, these methods introduce connectivity or hierarchy to enable features like large-scale scene partitioning [TraGraph-GS](14454-tragraph-gs.md), dynamic compression [FlexGS](16110-flexgs.md), planar abstraction [Gaussian Mixture Tree Construction](16717-gaussian-mixture-tree-construction.md), scale-adaptive rendering [Mipmap-GS](16893-mipmap-gs.md), cross-level feature coupling [Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md), compact storage [Self-Organizing Gaussian Grids](19022-self-organizing-gaussian-grids.md), frequency-separated training [Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md), surface-aware connectivity [Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md), and accelerated caching [Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md) [G].

### [Variable Basis Mapping (VBM)](17312-variable-basis-mapping-vbm.md)
Variable Basis Mapping (VBM) is a framework that transforms volumetric fields into 3D Gaussian Splatting (3DGS) representations through wavelet-domain analysis, enabling real-time volumetric visualization by avoiding the prohibitively high computational costs of direct volume rendering. Unlike iVR-GS, which uses randomly initialized Gaussians, or VEG, which uses heuristic density-based spheres, VBM establishes a direct, mathematical bridge using wavelet analysis to exploit structural and statistical information.

### [Human Gaussian Splatting](17349-human-gaussian-splatting.md)
Human Gaussian Splats (HUGS) is a neural rendering framework that represents an animatable human avatar and a static scene using 3D Gaussians, trained on 50–100 frames of monocular video to enable novel view and novel pose synthesis at 60 FPS. It sets itself apart from implicit neural field methods by allowing test-time rendering without evaluating triplane/MLPs for new poses, and from static 3DGS by disentangling the human and scene to allow human transfer to other scenes.

### [Uncertainty and Probabilistic Modeling](17380-uncertainty-and-probabilistic-modeling.md)
Uncertainty and Probabilistic Modeling in 3D Gaussian Splatting (3DGS) estimates the reliability of predicted colors, depths, and geometric parameters [G]. It differs from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly modeling parameter distributions or post-hoc error statistics rather than just refining geometry or appearance [G]. It enables active view selection, robust reconstruction under sparse or asynchronous data, and detection of out-of-distribution regions.

### SCION
SCION is a hierarchical compositional scene representation that replaces the millions of independent Gaussians used in standard 3D Gaussian Splatting (3DGS) with a compact vocabulary of reusable local primitives and lightweight world-space instances [S1]. It solves the redundancy and lack of structural manipulation handles in standard 3DGS by discovering and encoding repetitive structures end-to-end from multi-view captures [S1]. Unlike prior codebook methods that share parameters across distinct splats or require manual instance selection, SCION builds shared primitives and recovers structure automatically, enabling compact storage (e.g., 1.2 MB) and instance-level editing without retraining [S1].

### [On-the-Fly GS](17509-on-the-fly-gs.md)
On-the-Fly GS is a progressive framework for near real-time 3D Gaussian Splatting (3DGS) field optimization that enables robust online training during discrete image acquisition. It addresses the limitation of standard 3DGS, which requires offline training after full Structure-from-Motion (SfM) processing. Unlike SLAM-based methods such as GS-SLAM or RTG-SLAM that require spatial and temporal continuity and often depth priors, On-the-Fly GS handles discrete images captured in an arbitrary manner without spatiotemporal continuity, relying only on a certain degree of overlap with previously registered images.

### [View-Dependent and Appearance Modeling](17617-view-dependent-and-appearance-modeling.md)
View-Dependent and Appearance Modeling replaces the static or simple spherical harmonic (SH) color attributes of 3D Gaussian primitives with functions that predict color based on the viewing direction, surface geometry, and material properties [G]. This solves the problem of inaccurate rendering of specular highlights, anisotropic reflections, and complex lighting interactions that standard 3D Gaussian Splatting (3DGS) fails to capture due to its Lambertian or low-order SH approximations. It sets itself apart from standard 3DGS by explicitly modeling directional reflectance or using neural networks to predict view-dependent residuals.

### [Optimization and Training Loop](17791-optimization-and-training-loop.md)
The 3D Gaussian Splatting (3DGS) training loop is an iterative optimization process that minimizes the photometric difference between rendered images and ground-truth photographs by adjusting the parameters of a set of 3D Gaussians. It differs from non-differentiable methods by using gradient descent to simultaneously update millions of parameters based on the differentiable rasterizer's output, rather than relying on blind search or Monte Carlo sampling. The loop integrates density control (splitting and cloning), opacity management, and often progressive resolution scheduling to balance convergence speed with final reconstruction quality.

### [BAD-Gaussians](18036-bad-gaussians.md)
BAD-Gaussians recovers a sharp 3D scene representation by jointly learning camera motion trajectories and 3D Gaussian parameters from a sequence of motion-blurred images, inaccurate poses, and sparse point clouds. It solves the problem of reconstructing high-quality geometry and appearance from blurry inputs where standard 3D Gaussian Splatting fails due to unmodeled motion blur. It sets itself apart from sibling methods like [DeSplat](12925-desplat.md) and [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly modeling the physical motion blur formation process via virtual camera poses and optimizing the camera trajectory (start and end poses) alongside the Gaussians, rather than assuming static sharp inputs or using different blur kernels.

### [LiteTex-GS](18111-litetex-gs.md)
LiteTex-GS is a fast and lightweight texturing framework for 3D Gaussian Splatting that decouples geometry from appearance by assigning independent local RGB texture maps to each Gaussian primitive. It solves the computational overhead of high-resolution texturing by initializing compact low-resolution maps and progressively allocating higher resolution only to primitives with significant reconstruction errors, using a global-to-local capacity allocation strategy. Unlike prior methods that statically allocate texture resolution, LiteTex-GS uses a frequency-aware scheduler to coordinate image supervision, texture-cap release, and primitive densification, while employing a contribution- and area-aware pruning strategy to eliminate low-utility Gaussians.

### [Virtual Camera Optimization for Mirror Reflections](18121-virtual-camera-optimization-for-mirror-reflections.md)
Virtual Camera Optimization for Mirror Reflections (GSIM) is a method for rendering physically accurate mirror reflections in 3D Gaussian Splatting (3D-GS) by modeling reflections as images captured by virtual cameras positioned symmetrically to the real camera across the mirror plane. It solves the problem of multi-view inconsistencies and blurriness caused by 3D-GS misinterpreting reflections as virtual 3D space behind the mirror. Unlike NeRF-based methods that use ray tracing, this method maintains real-time rendering speeds by using standard rasterization from the virtual camera pose.

### TruncGradGS
TruncGradGS is a modification to the 3D Gaussian Splatting (3DGS) rasterization gradient computation that replaces near-zero Gaussian derivative tails with a linear surrogate to solve the vanishing gradient problem in dynamic scenes with large inter-frame displacements [S1]. It sets itself apart from standard 3DGS by ensuring that Gaussians discarded by the alpha-blending threshold still receive gradient updates, thereby maintaining gradient flow for primitives that are distant or rapidly moving [S1].

### EfficientGS
EfficientGS is an optimized adaptation of 3D Gaussian Splatting (3DGS) designed for efficient large-scale, high-resolution scene representation [S1]. Unlike vanilla 3DGS, which suffers from redundancy and low FPS/high storage in large-scale high-resolution scenes, EfficientGS allows for more efficient scene representation with fewer Gaussians [S1].

### [Variational 3D Gaussians](18706-variational-3d-gaussians.md)
Variational 3D Gaussians encode a scene as a set of $N$ semantic 3D Gaussians where uncertainty is modeled by storing parameters for a normal distribution of spherical harmonic coefficients rather than explicit feature vectors. This approach allows the representation of a distribution of possible 3D reconstructions conditioned on reference views, enabling consistent multi-view rendering of specific samples while providing plausible details in regions outside the reference view frustums. It differs from standard Gaussian Splatting by replacing deterministic feature vectors with probabilistic distributions over spherical harmonic coefficients, facilitating gradient backpropagation through sampling operations.

### [EnvMap-GS](18915-envmap-gs.md)
EnvMap-GS is a two-stage Gaussian Splatting framework designed to reconstruct outdoor "inside-out" captures where a camera moves within a restricted navigation area while looking outward at a distant environment. It explicitly separates foreground and background regions to eliminate "floaters" (large, erroneous Gaussians in the far field) caused by incorrect initialization and limited view ranges. Unlike standard 3D Gaussian Splatting, which struggles with far-field reconstruction, EnvMap-GS constrains background primitives to a spherical shell and allows the background to be baked into an environment map for faster rendering.

### [Thermal-Physics-Informed 3D Gaussian Splatting](18935-thermal-physics-informed-3d-gaussian-splatting.md)
Thermal-Physics-Informed 3D Gaussian Splatting (TPI-GS) is a framework that embeds infrared radiative transfer modeling into the 3D Gaussian Splatting (3DGS) representation, transforming Gaussian primitives into thermophysical radiative elements to enable physically interpretable infrared scene representation and novel view synthesis. Unlike standard 3DGS, which relies on view-dependent color blending via spherical harmonics to approximate photometric appearance, TPI-GS replaces this with physics-driven radiance integration based on Planck’s law, explicitly modeling atmospheric attenuation and sensor response. This approach bridges classical infrared simulation theory with neural point-based rendering, allowing for joint optimization of geometric structure and thermal radiation fields under multi-view supervision.

### [Environment Map Generation from Gaussian Background](18942-environment-map-generation-from-gaussian-background.md)
This method converts the distant background components of a 3D Gaussian Splatting scene into a static 2D equirectangular environment map, replacing explicit Gaussian primitives in those regions. It solves the rendering overhead and visual instability (floaters) associated with distant background Gaussians in interactive applications like VR. It is distinguished from sibling methods like [DeSplat](12925-desplat.md) or [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly decoupling the scene into a dynamic foreground (Gaussians) and a static background (EnvMap), trading motion parallax for performance and stability.

### [MAC-Splat](19210-mac-splat.md)
MAC-Splat is a training framework for sparse-view 3D Gaussian Splatting that resolves depth and correspondence ambiguities by enforcing direct 3D consistency supervision. Unlike methods relying on 2D photometric losses or proxy geometry, it uses semantically informed 2D correspondences to anchor and jointly regularize the position, shape, and appearance of matched Gaussians in a shared world coordinate frame.

### [Heat Kernel Textures (HKTex)](19427-heat-kernel-textures-hktex.md)
Heat Kernel Textures (HKTex) is an intrinsic, UV-free texture representation that uses anisotropic heat kernels as geodesic equivalents to Gaussians, defined directly on any manifold surface discretized as a triangular mesh. It solves the problems of UV mapping—such as seams, distortions, wasted memory, and vertex duplication—by operating natively on the manifold rather than in ambient Euclidean space. Unlike standard 3D Gaussian Splatting, which detaches from geometry, HKTex kernels bend to conform to the surface, and unlike UV mapping, it eliminates artifacts by construction.

### [EOGS (Earth-observation Gaussian Splatting)](19449-eogs-earth-observation-gaussian-splatting.md)
EOGS is a method for digital elevation modeling and appearance recovery from remote sensing images, adapting the standard 3DGS framework for satellite photogrammetry to achieve state-of-the-art performance with significantly faster training times (minutes vs. days). It models remote sensing requirements such as shadow modeling and camera-specific corrections to achieve comparable accuracy to EO-NeRF while being over 300 times faster. Unlike its siblings which often focus on general scenes or specific artifacts, EOGS is specialized for earth observation, replacing complex RPC pipelines with affine approximations and introducing regularizations for sparsity, consistency, and opaqueness to handle semi-transparent shadows and low-visibility regions.

### BoundedGS
BoundedGS is a memory-efficient training and rendering method for 3D Gaussian Splatting (3DGS) that bounds GPU memory usage during high-resolution training by separating rasterization and projection backward passes [S1]. It replaces full-frame projection with group-based candidate screening, leaf budget management, and compact gradient storage to limit the active working set [S1]. Unlike InfiniGS, which uses image blocks and asynchronous optimization, BoundedGS examines the lifetime of rasterization forward and backward caches within a complete view on one GPU [S1]. Unlike CLM, which reduces projection input via frustum candidates, BoundedGS combines view-level candidates with load-bounded local rasterization to control the simultaneous residency of Gaussian-tile intersections, pixels, projection state, and parameter gradients [S1].

### [Connectivity-based Visibility for 3D Gaussian Splatting](20071-connectivity-based-visibility-for-3d-gaussian-splatting.md)
This method replaces the standard depth-ordered blending of all overlapping points in 3D Gaussian Splatting (3DGS) with a visibility filtering step based on a connectivity relationship graph. By retrieving only visible points from the point cloud for blending, it reduces memory consumption and accelerates rendering, enabling the optimization of large-scale scenes (e.g., autonomous driving sequences with tens of millions of points) that would otherwise exceed GPU memory limits. It sets itself apart from standard 3DGS by explicitly discarding unseen points during the compositing phase, whereas standard 3DGS blends a set of depth-ordered points including many unseen ones.

### [Sketch and Patch](20108-sketch-and-patch.md)
Sketch and Patch is a hybrid 3D Gaussian representation method that categorizes Gaussians into two distinct roles: Sketch Gaussians, which define scene boundaries and high-frequency features, and Patch Gaussians, which cover smoother, broader regions. It solves the problem of storage inefficiency and redundancy in standard 3D Gaussian Splatting (3DGS), where adaptive density control overestimates densification needs in high-frequency areas, leading to redundant Gaussian clusters along edges. Unlike conventional 3D downsampling or tiling which degrade visual quality due to the tightly coupled, heterogeneous nature of 3DGS Gaussians, this method separates Gaussians by role to allow specialized encoding.

### [Scene Extent and Camera Initialization](20164-scene-extent-and-camera-initialization.md)

### [Gradient-Aware Super Sampling (GASS)](20492-gradient-aware-super-sampling-gass.md)
Gradient-Aware Super Sampling (GASS) is a post-rendering module that leverages the continuous differentiability of 3D Gaussian Splatting (3DGS) to extract image gradients, which guide a refinement network to enable high-fidelity super sampling from low-resolution inputs. It addresses aliasing artifacts and detail loss inherent in standard 3DGS rendering by combining low-resolution frame intensities with their spatial gradients and historical features. Unlike UpscaleGS, which uses image-space gradients to fit a bicubic spline function, GASS employs a network to leverage geometric and historical priors for more robust interpolation.

### [3D Gaussian Splatting for CT](20630-3d-gaussian-splatting-for-ct.md)
3D Gaussian Splatting for CT (3DGR-CT) is a sparse-view Computed Tomography (CT) reconstruction method that represents the volumetric density field as a set of learnable 3D Gaussians, optimized via a differentiable CT projector. It solves the artifacts and noise inherent in sparse-view acquisitions by replacing implicit neural representations (INRs) with an explicit Gaussian basis, enabling precise recovery of physical CT values required for clinical applications like dose calculation. Unlike standard 3D Gaussian Splatting which uses 2D splatting for novel view synthesis, this method employs NeRF-style volumetric rendering to align with X-ray physics, and unlike INRs, it avoids spectral bias to better reconstruct sharp boundaries.

### [AquaMass-GS](20667-aquamass-gs.md)
AquaMass-GS is a per-scene underwater rendering method that decouples object appearance from water transport by coupling a standard object-Gaussian scene model to a separate field of normalized free-space water Gaussians. It solves the entanglement of attenuation and backscatter with object appearance, and the inability to query water transport independently of object sampling, by using cell-volume weighting for optical mass semantics and analytic finite-path integration with coverage normalization. Unlike global or direction-conditioned predictors, it keeps water transport spatially queryable in free space, evaluating only the traversed finite segment from camera to visible surface.

### [GS-Scale Host Offloading](20685-gs-scale-host-offloading.md)
**GS-Scale** is a training framework for 3D Gaussian Splatting that reduces GPU memory usage by storing all Gaussian parameters and optimizer states in host (CPU) memory, transferring only a necessary subset to the GPU on demand for each forward and backward pass. It sets itself apart from GPU-Only training by preventing Out-of-Memory (OOM) errors on large scenes, and from naive host offloading by achieving significantly faster training speeds through system-level optimizations.

### [DeltaSplat](20851-deltasplat.md)
DeltaSplat is a feed-forward refinement module that applies $T$ forward-only update steps to an initial 3D Gaussian Splatting (3DGS) representation to reduce rendering-observation discrepancies without test-time gradient backpropagation. It addresses the quality gaps caused by single-pass prediction and camera estimation errors in pose-free feed-forward 3DGS by iteratively rendering current Gaussians at input context views and predicting per-Gaussian updates from rendering residuals, conditioned on Plücker rays and rendered depth. Unlike optimization-based methods that use long-time gradient descent or one-shot feed-forward models that lack evidence absorption, DeltaSplat combines feed-forward efficiency with scene-adaptive refinement.

### [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md)
Rendering Implementation and Acceleration encompasses the computational mechanisms required to project a set of $N$ 3D Gaussian primitives $\{G_i\}_{i=1}^N$ to 2D screen space and perform alpha blending efficiently [G]. It addresses the problem of high computational cost and memory exhaustion in large-scale scenes by aligning software strategies with hardware characteristics, utilizing techniques like tiling, sorting, culling, and memory hierarchy management. It sets itself apart from generic optimization by explicitly targeting specific hardware constraints (e.g., Tensor Cores, CPU-GPU bandwidth) through architectural changes like roofline-based optimization, comparison-free sorting, distributed sharding, and lazy memory management.

### [ClunoGS Unified Optimization](21178-clunogs-unified-optimization.md)
ClunoGS is a training optimization method for Language 3D Gaussian Splatting that jointly optimizes Gaussian parameters, sparsity, and vector quantization to reduce storage and computational cost while preserving semantic fidelity. It solves the problem of sequential compression (pruning followed by quantization) which degrades semantic boundaries and increases storage overhead by decoupling non-differentiable sparsity and quantization constraints using an augmented Lagrangian formulation with auxiliary variables. Unlike sequential baselines or methods with fixed codebooks, ClunoGS updates the codebook jointly with scene parameters, ensuring better semantic preservation (e.g., 58.3 mIoU vs 54.4 mIoU) and lower storage (59.35 MB) on LERF datasets.

### [Splat and Replace](21189-splat-and-replace.md)
Splat and Replace is a method that improves novel view synthesis in scenes containing repetitive elements by segmenting repeated instances in a 3D Gaussian Splatting (3DGS) reconstruction, registering them into a common coordinate frame, and fusing them into a shared template representation. It addresses the problem of poor geometry and appearance in low-coverage or occluded regions by allowing information to flow from well-captured instances to partially-occluded ones. Unlike standard 3DGS which treats instances independently, this method exploits structural repetition to enhance reconstruction quality, using a Spherical Harmonics (SH) offset representation for appearance variations rather than complex MLPs.

### [Shared Representation for Repetitive Elements](21241-shared-representation-for-repetitive-elements.md)
This method improves the 3D reconstruction of repetitive objects by creating a single shared Gaussian representation for all instances of the same object type. It allows information propagation, such as geometry completion and detail propagation, across instances while handling appearance differences via per-instance offsets. Unlike standard 3D Gaussian Splatting where each instance is independent, this method shares geometry parameters across instances, improving reconstruction quality for occluded or low-quality regions by leveraging multi-view information from all instances.

### [Parameter-level Geometry-Appearance Decoupling](21297-parameter-level-geometry-appearance-decoupling.md)
This method decouples the optimization of geometry and appearance in 3D Gaussian Splatting by restricting the parameter groups affected by specific loss terms, thereby preventing unreliable photometric residuals from contaminating geometric variables. Unlike vanilla 3DGS, which uses a single image-reconstruction objective to optimize geometry and appearance jointly, this approach isolates supervision attribution and update directions at the optimization level without altering the Gaussian representation or alpha-compositing equations.

### [Radiance Field-Informed Gaussian Splatting](21331-radiance-field-informed-gaussian-splatting.md)
Radiance Field-Informed Gaussian Splatting (RadSplat) is a training method that uses a trained neural radiance field (NeRF) to initialize and supervise a 3D Gaussian Splatting (3DGS) representation, improving robustness to lighting variations and geometry artifacts. Unlike standard 3DGS which assumes a pinhole camera model, this method leverages NeRF's flexible ray casting, allowing training from arbitrary camera lens types (e.g., fisheye) without modifying the 3DGS gradient formulation.

### [Hybrid Gaussian Splatting](21999-hybrid-gaussian-splatting.md)
HybridGS is a method for novel view synthesis in scenes containing transient objects by decoupling the scene representation into static and transient components. It models static scene elements using multi-view consistent 3D Gaussians and transient elements using single-view independent 2D Gaussians. This approach addresses the limitation of standard 3D Gaussian Splatting (3DGS), which tends to overfit transient objects into the 3D Gaussian kernels due to RGB loss constraints, causing artifacts in novel views. By separating these components, HybridGS improves the quality of static scene reconstruction and transient handling compared to vanilla 3DGS.

### [Laplacian-Based Deformation for Gaussian Splatting](22006-laplacian-based-deformation-for-gaussian-splatting.md)
SpLap is a proxy-free deformation framework for Gaussian Splatting that enables high-quality, large-scale geometric editing without relying on external meshes or cages. It constructs a surface-aware splat graph based on kernel intersections to estimate local geometry, allowing Laplacian-based deformation techniques to be applied directly to the Gaussian primitives. Unlike proxy-based methods such as Gaussian Frosting or SuGaR, which depend on explicit geometric templates, SpLap avoids proxy defects and mesh generation overhead. Unlike LBO-GS, which uses Mahalanobis distance and is sensitive to anisotropic primitives, SpLap uses intersection-based connectivity for robust surface estimation.

### [GS2Mesh](22457-gs2mesh.md)
GS2Mesh is a post-processing method that extracts a smooth, triangulated 3D mesh from a trained 3D Gaussian Splatting (3DGS) representation by leveraging a pre-trained stereo-matching model. Unlike methods that enforce geometric constraints during the Gaussian optimization phase (e.g., [SuGaR](12925-desplat.md), [2DGS](12929-360-gaussian-splatting.md), [GOF](15421-scene-representation-and-geometry-constraints.md)), which often yield noisy surfaces because Gaussian centers are optimized for photometric consistency rather than geometric accuracy, GS2Mesh bypasses the noisy Gaussian locations entirely. It generates artificial stereo-aligned image pairs from the 3DGS model, extracts depth via a shape-from-stereo algorithm, and fuses these depths into a mesh using a Truncated Signed Distance Function (TSDF).

### [Anchor-based and Coupled Primitives](22458-anchor-based-and-coupled-primitives.md)
This family replaces standard pixel-aligned or dense point-cloud initialization in 3D Gaussian Splatting with a compact set of anchors that predict or define final Gaussian primitives [Anchor3DGS](21327-anchor3dgs.md)[Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md). By decoupling the Gaussian count from input resolution and view count, these methods reduce memory footprint and enable feed-forward or sparse-view reconstruction [Anchor3DGS](21327-anchor3dgs.md)[Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md). They distinguish themselves from standard 3DGS by introducing hierarchical or statistical dependencies between a small anchor set and a larger primitive set, improving sparse-view generalization and reducing parameter counts [G].

### [Hybrid Radiance Fields (HyRF)](22697-hybrid-radiance-fields-hyrf.md)
Hybrid Radiance Fields (HyRF) is a scene representation method that decomposes a scene into a compact set of explicit 3D Gaussians storing critical high-frequency parameters and grid-based neural fields that predict the remaining properties. It addresses the memory overhead and limited representational capacity of standard 3D Gaussian Splatting by decoupling geometry and appearance into separate neural fields, enabling a 20× reduction in model size while maintaining real-time rendering speeds and state-of-the-art quality.

### [Distractor Removal and Robust Masking](23014-distractor-removal-and-robust-masking.md)
Distractor removal and robust masking addresses the failure of standard 3D Gaussian Splatting (3DGS) in casual captures where transient objects violate the static scene assumption. These methods enable high-quality novel view synthesis by identifying and ignoring outlier pixels during optimization, either through semantic feature analysis or gradient-based attribute suppression.

### [Stochastic Solid Gaussian Rendering](23238-stochastic-solid-gaussian-rendering.md)
Stochastic Solid Gaussian Rendering (SSGR) treats 3D Gaussian primitives as stochastic solids to derive a principled, continuous attenuation coefficient, enabling volume rendering that is mathematically equivalent to standard Gaussian Splatting rasterization. This equivalence allows for the definition of a geometric field (occupancy) and the extraction of multi-view-consistent depth maps via a smooth transmittance curve, overcoming the jagged, heuristic depth estimation of prior methods that rely on discrete step-wise transmittance changes.

### [UniqueSplat](23256-uniquesplat.md)
UniqueSplat is a feed-forward 3D Gaussian Splatting method that generates dynamic Gaussian parameters conditioned on the query view, addressing the limitation of prior feed-forward methods that produce fixed Gaussians across all views. It distinguishes itself by using a dual-branch hypernetwork to inject both view-agnostic scene knowledge and view-specific geometric priors into the primary network, enabling accurate reconstruction of scene structures and realistic novel view synthesis.

### [Camera and Projection Models](23322-camera-and-projection-models.md)
Camera and Projection Models define the geometric transformation from 3D scene coordinates to 2D image coordinates, serving as the foundation for differentiable rendering in Gaussian Splatting [G]. This family replaces or augments the standard perspective projection of 3D Gaussian Splatting to support specific optical characteristics, such as defocus blur or fisheye distortion, or to optimize computational efficiency for specific domains like satellite imagery [G]. It sets itself apart from standard 3DGS by modifying the projection function $\phi$ and its Jacobian, thereby altering how 2D covariances are derived and how depth-dependent effects (like Circle of Confusion) are modeled [G].

### [RaDe-GS Rasterized Depth and Normal Computation](23402-rade-gs-rasterized-depth-and-normal-computation.md)
RaDe-GS is a method for deriving rasterized depth and normal maps directly from 3D Gaussian splats by exploiting the planar property of intersection points in ray space, allowing direct integration into existing Gaussian Splatting pipelines. It differs from NeRF-based implicit methods that use Signed Distance Fields (SDF) to represent the scene and transform SDF to opacity for ray-tracing by utilizing explicit rasterized depth and normal maps from Gaussian splats.

### [Compression and Quantization](23646-compression-and-quantization.md)
Compression and Quantization methods reduce the memory footprint and transmission bitrate of 3D Gaussian Splatting (3DGS) models by exploiting redundancies in geometric and appearance attributes [G]. These methods solve the problem of excessive storage requirements caused by storing high-precision floating-point values for millions of primitives [G]. They set themselves apart from sibling methods like [DeSplat](12925-desplat.md) and [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by focusing on post-training or joint optimization data reduction techniques (quantization, transform coding, entropy coding) rather than architectural changes to the rendering pipeline or primitive definition [G].

### [PFGS (Point Cloud Rendering via Feature Splatting)](23998-pfgs-point-cloud-rendering-via-feature-splatting.md)
PFGS is a two-stage differentiable rendering method that synthesizes high-fidelity images from sparse or unstructured 3D point clouds by combining 3D Gaussian Splatting (3DGS) with a deep feature decoding network. Unlike standard 3DGS which optimizes Gaussian parameters directly for a specific scene, PFGS learns a generalizable mapping from point cloud geometry to Gaussian properties and features, enabling novel view synthesis on unseen scenes. It distinguishes itself by decoupling the geometric rasterization (Stage I) from the appearance refinement (Stage II), using a recurrent decoder to map a combined 12-dimensional feature map (3D RGB + 9D auxiliary features) to the final image.

### [Point Feature Gaussian Splatting (PFGS)](23999-point-feature-gaussian-splatting-pfgs.md)
PFGS is a framework for rendering high-fidelity images from sparse 3D point clouds by bridging 3D Gaussian Splatting (3DGS) and point cloud rendering. It differs from conventional 3DGS by not requiring multiview images or fine-tuning procedures, operating directly on point modality inputs. Unlike previous learning-based point renderers that rely on 2D image restoration and lack 3D consistency, PFGS yields higher-quality, 3D-consistent results by rasterizing neural feature descriptors and fusing them via a multiscale decoder.

### [Spectral-GS](24108-spectral-gs.md)
Spectral-GS is a modification to 3D Gaussian Splatting (3D-GS) that imposes shape constraints on 3D Gaussians using spectral analysis of the variance matrix to address needle-like artifacts and view inconsistency. It differs from standard 3D-GS and Mip-Splatting by introducing 3D scale-aware splitting and 2D view-consistent filtering strategies based on spectral entropy, achieving alias-free rendering at arbitrary close-up or zoomed-in views. Unlike methods using image super-resolution networks, Spectral-GS does not introduce additional priors, meaning the resolution of novel views depends on the input images.

### [RaySplat Gradient Computation](24192-raysplat-gradient-computation.md)
RaySplat Gradient Computation provides the differentiable backward pass for 3D Gaussian Splatting when rendered via ray tracing instead of rasterization. It computes the gradients of a composite loss function with respect to the trainable Gaussian parameters (color, opacity logits, and geometric parameters) by analytically deriving the derivatives of the ray-marching alpha-compositing equation. It is distinguished from standard rasterized 3D Gaussian Splatting by its handling of the sorted intersection order along a ray and the specific recursive formulation for opacity gradients, which avoids the $O(N^2)$ complexity of naive differentiation while maintaining linear complexity $O(N)$ per ray.

### [Iterative Error Quantification](24232-iterative-error-quantification.md)
Iterative Error Quantification is a post-training pruning strategy for 3D Gaussian Splatting that removes primitives based on a visual error metric ($\Delta SE_k$) by dividing an absolute error budget $B$ across $C$ iterative cycles. It sets itself apart from naive one-shot pruning by recalculating the error contribution of remaining Gaussians in each cycle, thereby accounting for the cascading changes in $\alpha$-blending transmittance caused by previous removals. This approach significantly reduces the actual PSNR error compared to single-pass methods, aligning the pruned scene's visual quality more closely with the intended error budget.

### [View-adaptive Group Initialization Strategy](24233-view-adaptive-group-initialization-strategy.md)
The View-adaptive Group Initialization Strategy constructs initial image pairs for dense-view scenes to estimate global camera poses and point clouds for 3D Gaussian Splatting. It avoids the memory overhead of complete-graph or Swin-based pairing methods by grouping images based on view similarity. It sets itself apart by computing a difference-rate array to detect similarity breaks, forming local groups where one reference view is paired with others, thereby reducing pairwise DUSt3R inferences.

### [Splaxel](24302-splaxel.md)
Splaxel is a distributed training framework for 3D Gaussian Splatting (3DGS) that replaces Gaussian-level communication with pixel-level communication to eliminate scalability bottlenecks in large-scale scene reconstruction. It sets itself apart from prior Gaussian-level approaches by ensuring that communication cost remains constant with respect to scene complexity and resolution, rather than growing with the number of Gaussians.

### [GIFSplat](24306-gifsplat.md)
GIFSplat is a purely feed-forward iterative refinement framework for reconstructing 3D Gaussian Splatting (3DGS) from sparse, unposed multi-view images. It addresses the limitations of one-shot feed-forward methods by using forward-only residual updates to progressively refine the scene using rendering evidence and distilled generative priors, avoiding test-time gradient backpropagation. Unlike concurrent methods like iLRM which expand parameter counts with depth, or ReSplat which requires known camera poses, GIFSplat uses a single weight-shared refinement module to maintain constant parameter count and operates in a pose-free manner.

### [Shared Feature Anchor (SFA)](24340-shared-feature-anchor-sfa.md)
Shared Feature Anchor (SFA) is a representation technique that reduces redundancy in 3D Gaussian Splatting by extracting global shared priors into a shared hash-grid representation, thereby lowering the dimensionality of the entropy-coded individual features while maintaining the total aggregated feature dimensionality. It differs from standard hash-grid context models (e.g., HAC) by injecting the shared feature directly into the anchor representation for Gaussian generation, rather than using it solely to predict entropy distribution parameters.

### DeMapGS
DeMapGS is a structured Gaussian Splatting framework that jointly optimizes a deformable template mesh and surface-attached 2D/3D Gaussian splats to reconstruct high-fidelity meshes with extractable surface attributes [S1]. It overcomes the topological inconsistencies of independent point-based splatting by anchoring primitives to a parametric surface, enabling robust editing and the extraction of diffuse, displacement, and normal maps [S1]. Unlike standard 3D Gaussian Splatting which treats points independently, DeMapGS enforces surface continuity through mesh topology while retaining the photorealistic rendering quality of Gaussian primitives [S1].

### Selective Defocus Blurring
Selective Defocus Blurring predicts a per-Gaussian scale offset $δs_j$ to selectively enlarge covariances, creating pixel-wise variable blur kernels that match spatially varying scene blurriness [S4]. It predicts $δs_j$ for each Gaussian $j$ using a compact MLP, adds the offset to the base scale to transform the covariance, projects the transformed covariance to 2D space, and uses it as a pixel-wise blur kernel during rasterization [S4]. If $δs_j$ is predicted as a constant for all Gaussians, it degrades to a uniform Gaussian blur over the entire image [S4]. A naive Gaussian blur applies a single kernel to the whole image, and a learnable Gaussian kernel optimizes a single mean/variance for average blurriness, whereas this method predicts per-Gaussian offsets, enabling spatially varying blur shapes and magnitudes [S4].

### Denoise-GS
Denoise-GS is a self-supervised denoising method for sparse-view 3D Gaussian Splatting that combines unsupervised image denoising with explicitly differentiable 3DGS to address suboptimal reconstruction performance in sparse view and noisy scenes [S5]. It uses Noise2Void (N2V) to train a UNet for denoising, processes the denoised images through InstantSplat to initialize and train 3DGS, groups and filters rendered results by viewpoint, and then fine-tunes the UNet using a composite loss balancing low-frequency consistency and perceptual detail consistency [S5]. Unlike supervised methods that rely on annotated datasets, Denoise-GS uses unsupervised N2V, which requires no paired clean data and is robust to uncertain noise patterns in sparse viewpoint scenarios [S5].

### Multi-Scale Constraint
Multi-Scale Constraint uses position-aware point adaptive control to apply different scales to Gaussians based on viewer distance, improving rendering of distant objects [S6]. It performs cloning if $\max(s) < g \cdot \gamma(\mu)$, splitting if $\max(s) \ge g \cdot \gamma(\mu)$, and elimination if $\max(s) > b \cdot \gamma(\mu)$, where $\gamma(\mu) = 1$ if $\|\mu - c\|^2 < 2r$ and $\gamma(\mu) = \|\mu - c\|^2 / r - 1$ if $\|\mu - c\|^2 \ge 2r$ [S6]. Parameters $r$ is the scene radius, $c$ is the center of cameras, $g$ is the scale threshold for cloning, and $b$ is the scale threshold for elimination [S6].

### LS-Gaussian Viewpoint Transformation
LS-Gaussian Viewpoint Transformation leverages inter-frame continuity for efficient sparse rendering by transforming the viewpoint between consecutive frames, rather than rendering each frame separately [S7]. Rendering quality degrades noticeably as the number of consecutively transformed frames increases due to the accumulation of interpolation errors [S7]. Unlike naive pixel warping which fails to reduce preprocessing and sorting costs because projected Gaussians are assigned to workloads at the tile level, this method operates at the tile/Gaussian level to enable sparse rendering [S7]. It is used in LS-Gaussian to enable sparse rendering where only one frame in every 6 frames is fully rendered, as demonstrated on Jetson AGX Orin [S7].

### Opacity Offset Table for DSA
Opacity Offset Table for DSA constructs an opacity offset table to model changes in digital subtraction angiography [S8].

### GAINS (Gaussian-based Inverse Rendering from Sparse multi-view captures)
GAINS is a two-stage inverse rendering framework that leverages foundation model priors to stabilize geometry and material estimation from sparse multi-view RGB captures [S9].  Stage II jointly optimizes material parameters and lighting using segmentation, intrinsic image decomposition (IID), and diffusion priors to minimize re-rendering loss [S9]. It uses 2DGS instead of 3DGS because 2DGS provides more accurate geometry reconstruction, which is essential for accurate material property estimation [S9]. The number of input views $N$ typically ranges from 4 to 32 [S9].

### SAGS (Adaptive Gaussian Splatting)
SAGS utilizes an adaptive 2D low-pass filter at inferencing time based on rendering resolution and camera distance to handle aliasing [S10, unofficial].

### GraphiGS
GraphiGS is a variant of the GraphiXS framework where the component distribution $\delta_\theta$ is modeled as a 3D Gaussian primitive, providing compact spatial support and exponential density decay [S11]. The distribution is defined as $\delta_{GS}(x; \mu, \Sigma) = \exp(-\frac{1}{2} (x - \mu)^T \Sigma^{-1} (x - \mu))$ [S11]. Parameters $\mu$ is the mean vector ($\mathbb{R}^3$) and $\Sigma$ is the covariance matrix ($\mathbb{R}^{3 \times 3}$) [S11]. GraphiGS uses Gaussian primitives which provide compact spatial support but may be limited in capturing broader uncertainty regions compared to heavy-tailed distributions [S11].

### Local 3DGS for Relative Pose Estimation
Local 3DGS for Relative Pose Estimation estimates the relative camera pose between two adjacent frames by optimizing a rigid SE-3 transformation applied to a pre-trained set of 3D Gaussians, rather than optimizing camera parameters directly [S12]. Given a pre-trained 3D Gaussian set $G_t^*$ and the next frame $I_{t+1}$, it optimizes the transformation $T_t$ to minimize the photometric loss between the rendered image of the transformed Gaussians and the next frame [S12]. During the optimization of $T_t$, all attributes (position, scale, rotation, opacity, SH coefficients) of the pre-trained 3D Gaussian $G_t^*$ are frozen to separate camera movement from Gaussian deformation/densification [S12]. The optimization objective is defined as: $T_t^* = \arg \min _{T_t} \mathcal {L}_{rgb}(\mathcal {R}(T_t \odot G_t), I_{t+1})$, where $T_t$ is the SE-3 transformation, $G_t$ is the pre-trained Gaussian set, $\mathcal{R}$ is the rendering process, and $I_{t+1}$ is the target frame [S12]. The transformation $T$ is represented by a quaternion rotation $q \in so(3)$ and a translation vector $t \in \mathbb{R}^3$ [S12]. The pose optimization step typically requires 5-10 seconds to complete [S12].

### AM-GS Implementation Configuration
AM-GS holds the inherited object Gaussians, optimizer, loss, and direction-conditioned asymptotic-color head fixed so that only the spatial water representation and query change [S13, unofficial]. All reported differences, intervals, and percentages are computed from archived full-precision per-view or per-field arrays; table cells are rounded only for display [S13, unofficial]. Parameters: $N = 8$ fixed lattice size, coverage normalization is applied, and geometric camera-ray distance is used for query [S13, unofficial]. Numbers: 2,048 water Gaussians are used, 12,288 RGB transport parameters are used, and eighteen analytic-renderer unit tests covering diagonal rays, finite segments, anisotropic bases, culling, and transformed cameras agree with independent float64 integration within $2.90 \times 10^{-6}$ [S13, unofficial].

### 3DGS Self-Initialization
3DGS Self-Initialization generates additional Gaussian centers by training a lightweight 3DGS model and reusing its primitive centers as a point cloud to compensate for regions with insufficient image features [S14]. It trains a lightweight first-pass 3DGS $G^{(0)}$ on downsampled images, seeded by the SfM points $P_0$, stopping when densification plateaus or a small step budget is reached [S14]. It forms a colored point set $P_1$ by taking the primitive center $X_n = \mu_n$ and DC color $C_n = c_n$ for each Gaussian primitive $g_n$ [S14]. SH degree 0 (DC color only) is used for the lightweight 3DGS to be economical [S14]. Input resolution is downsampled low-resolution inputs [S14].

### Mesh-adsorbed Gaussian Representation (MaGS)
Mesh-adsorbed Gaussian Representation (MaGS) is a hybrid 3D representation composed of a triangular mesh and 3D Gaussians, where Gaussians are constrained to roam near the mesh surface, combining rendering flexibility with structured mesh properties [S15, unofficial]. During reconstruction, it uses RGD-Net to model relative displacement between the mesh and Gaussians to enhance rendering fidelity under mesh constraints [S15, unofficial]. Unlike conventional anchored/fixed mesh-Gaussian methods that rigidly bind Gaussians to the mesh, MaGS allows relative displacement via RGD-Net, bypassing the trade-off between rendering accuracy and deformation rationality [S15, unofficial].

### Intersection Depth
Intersection Depth is the depth of the intersection between the Gaussian and the ray emitted from the camera center, calculated by flattening the Gaussian ellipsoid into a planar shape [S16]. It applies scale regularization loss $L_s$ to squeeze the 3D Gaussian ellipsoids into highly flat shapes by constraining the minimum component of the scaling factor $s$ towards zero [S16]. The depth is calculated as $d(n, p) = r_z \cdot (n \cdot p) / (n \cdot r)$, where $r_z$ is the z-value of the ray direction $r$, $n$ is the normal, and $p$ is the position [S16].

### Mesh Extraction from Dynamic 3D Gaussians
Mesh Extraction from Dynamic 3D Gaussians extracts temporally consistent coarse meshes from dynamic Gaussians by generating a base mesh at one time step and using a deformation network to adjust vertices over time, preserving facet-ID correspondence [S15, unofficial]. It generates a single coarse mesh using a Truncated Signed Distance Function (TSDF) integrated from RGB-D views at a given time $t$, and applies a deformation network to adjust the mesh vertices over time, producing a sequence of coarse meshes with consistent facet-ID correspondence across frames [S15, unofficial]. Standard TSDF integration combined with quadric decimation on multiple views produces meshes lacking temporal facet-ID correspondence, which breaks the ability to transfer learned deformation principles from rendering to simulation [S15, unofficial].

### Numerical Precision Strategy
Numerical Precision Strategy preserves mathematical semantics of standard 3DGS blending while handling numerical precision limits, using lightweight mixed-precision support on critical paths and fixed-point representation for large-magnitude intermediate values [S17, unofficial]. At high resolutions, the main numerical challenge comes from the enlarged dynamic range of screen-space coordinates and local increments in boundary-related computation [S17, unofficial].  DeGS Eq. 19 application yields an average absolute error of $2.72 \times 10^{-4}$ relative to direct FP16 [S17, unofficial]. End-to-end rendering quality gap compared to GPU reference (RTX 3090): Average absolute gap/worst-case degradation is 0.225 dB / 0.478 dB in PSNR, 0.00155 / 0.00381 in SSIM, and 0.00112 / 0.00273 in LPIPS across 720p to 8K [S17, unofficial]. DeGS preserves mathematical semantics, so deviations arise only from limited numerical precision and LUT implementation, unlike pruning/compression which change the rendered result [S17, unofficial].

### Unified Initialization Protocol
Unified Initialization Protocol trains for 15,000 iterations using the original 2DGS framework, fixes the Gaussian primitive count, expands the Gaussian kernel to the higher flexibility kernel (GH), and completes the remaining 15,000-step training [S18]. This protocol is applied to original 2DGS, 2DGES, and 2DGH for fair comparison [S18].

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** The forward pass is $O(N)$ per pixel, where $N$ is the number of Gaussians, due to sorting and alpha blending [S1]. The backward pass is also $O(N)$ [S1].
*   **Memory Complexity:** Not given in the sources.

### Measured Performance
*   **Hardware:** Tested on RTX 3090 [S17, unofficial].
*   **Resolution:** Tested from 720p to 8K [S17, unofficial].
*   **Scene:** Tested on various scenes including CityCrowd, Church, Barn, Museum, Family, Horse, Ballroom, Francis, Ignatius [S12].
*   **Scaling:** EfficientGS allows for more efficient scene representation with fewer Gaussians [S1]. LS-Gaussian achieves 5.41× speedup over the edge GPU baseline on average and up to 17.3× speedup with a customized accelerator on Jetson AGX Orin [S7].

### Strengths and Limitations
*   **Strengths:** High-quality novel view synthesis and efficient training [S1, S3].
*   **Limitations:** Struggles with transient objects [S1], sparse views [S5], and high-resolution training memory usage [S1].

### When to Use and When Not
*   **Use:** For real-time novel view synthesis, high-quality 3D reconstruction from multi-view images, and applications requiring fast rendering [S1, S3].
*   **Not Use:** For scenes with significant transient objects without using variants like DeSplat [S1], or for sparse-view scenarios without using variants like Denoise-GS [S5].

## Background

### Origin
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. It builds on the concept of Gaussian splatting for radiance fields [S1].

### History and Development
The method has been extended to handle various scenarios including dynamic scenes [S1, S2], inverse rendering [S9], semantic integration [S1], and compression [G].

### Where It Is Used
3D Gaussian Splatting is used in computer graphics, computer vision, and robotics for novel view synthesis, 3D reconstruction, and augmented reality [S1, S3].

## Sources

[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S2] Neural Harmonic Textures for High-Quality Primitive Based Neural Reconstruction, https://doi.org/10.1007/978-3-032-37032-7_18, fetched 2026-10-26
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S4] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S5] Denoise-GS: Self-Supervised Denoising for Sparse-View 3D Gaussian Splatting., https://doi.org/10.3390/s26020651, fetched 2026-10-26
[S6] TraGraph-GS: Trajectory Graph-based Gaussian Splatting for Arbitrary Large-Scale Scene Rendering., https://doi.org/10.1109/tpami.2026.3709368, fetched 2026-10-26
[S7] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
[S8] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S9] GAINS: Gaussian-Based Inverse Rendering from Sparse Multi-view Captures, https://doi.org/10.1007/978-3-032-37602-2_18, fetched 2026-10-29
[S10] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S11] Graphical X Splatting (GraphiXS): A Graphical Model for 4D Gaussian Splatting under Uncertainty, https://doi.org/10.1145/3799902.3811085, fetched 2026-11-05
[S12] COLMAP-Free 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.01965, fetched 2026-10-26
[S13] Optical-Mass Water Gaussians for Per-Scene Underwater Rendering, https://doi.org/10.21203/rs.3.rs-10938586/v1, fetched 2026-10-26 (unofficial)
[S14] Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS., https://doi.org/10.1109/tvcg.2026.3736471, fetched 2026-10-26
[S15] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S16] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29
[S17] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)
[S18] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27
