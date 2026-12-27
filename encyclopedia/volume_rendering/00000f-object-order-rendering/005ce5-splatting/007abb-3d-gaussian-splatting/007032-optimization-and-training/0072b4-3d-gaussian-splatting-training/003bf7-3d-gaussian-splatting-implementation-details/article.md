# 3D Gaussian Splatting Implementation Details

Also called: 3DGS CUDA kernel implementation, GS Implementation Parameters, GSGEN Implementation Details, Gaussian Splatting Training Configuration, gsplat implementation details, half-precision rasterization implementation

## Overview
  The method is distinguished from standard volume rendering by its explicit, differentiable rasterization of millions of anisotropic Gaussian primitives, optimized via gradient descent on photometric loss [S1, S2].

## How it works

### Inputs and Outputs
**Inputs:**
- A set of $N$ input images $\{I_i\}$ with known camera poses (intrinsics $K_i$, extrinsics $R_i, t_i$) and a sparse point cloud $\mathcal{P}_0$ from Structure-from-Motion (SfM) [S1, S3].
- Training hyperparameters: learning rate $1 \times 10^{-3}$ [S3], densification intervals (500 for splitting, 1000 for compactness) [S1], thresholds ($T_{pos} = 0.02$, $\alpha_{min} = 0.05$) [S1].

**Outputs:**
- A set of $M$ 3D Gaussian primitives $\mathcal{G} = \{g_j\}_{j=1}^M$, where each $g_j$ is defined by:
  - Mean position $\mu_j \in \mathbb{R}^3$
  - Opacity $\alpha_j \in [0, 1]$
  
  - Scaling $s_j \in \mathbb{R}^3$
  - Spherical Harmonics (SH) coefficients $c_{j,lm}$ for view-dependent color [S1, S3].

### Data Structures
 Each Gaussian $j$ occupies a fixed-size block:
- `pos`: `float3` (32-bit float, 12 bytes)
- `rot`: `float4` (32-bit float, 16 bytes)
- `scale`: `float3` (32-bit float, 12 bytes)
- `opacity`: `float` (32-bit float, 4 bytes)
- `sh_dc`: `float3` (32-bit float, 12 bytes)
- `sh_rest`: `float` array of size $8 \times (L_{max}^2 - 1) \times 3$. For $L_{max}=1$, size is 0. For $L_{max}=2$, size is 72 bytes [S3].
- Total per Gaussian: 108 bytes for $L_{max}=1$; 180 bytes for $L_{max}=2$ [S3].

### Training Loop and Optimization Steps

1. **Initialization**:
   
   - Set initial scale $s_j$ based on the distance to the $k$-nearest neighbors in $\mathcal{P}_0$ [S1].
   
   - Set initial opacity $\alpha_j$ to a small value (e.g., 0.1) [S1].
   

2. **Forward Pass (Rasterization)**:
   - For each training image, project 3D Gaussians to 2D screen space using the camera projection matrix and Jacobian of the affine approximation [S1].
   
   
   - Perform alpha blending to compute pixel color $C$ and depth $D$ [S1].
   - Use half-precision (FP16) memory fetches for feature vectors during rasterization to reduce register pressure [S2].

3. **Loss Computation**:
   - Compute photometric loss $\mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{SSIM}$, where $\lambda = 0.2$ [S6].
   - Apply automatic scaling factor to loss values to improve half-precision training stability [S2].

4. **Backward Pass**:
   - Compute gradients $\nabla \mathcal{L}$ with respect to all Gaussian parameters using the differentiable rasterizer [S1].
   - Use tiny-cuda-nn's JIT-compiled cooperative vector MLPs for any neural components, trained in FP16 [S2].

5. **Optimizer Update**:
   - Update parameters using Adam optimizer with learning rate $1 \times 10^{-3}$ [S3].

6. **Adaptive Densification (Every 100 iterations)**:
   - **Split**: Every 500 iterations, for Gaussians with large view-space position gradient $\nabla_{pos} > T_{pos}$ (default $T_{pos} = 0.02$), split the Gaussian into two: one at the original position, one at a perturbed position [S1].
   
   - **Reset Opacity**: Reset opacity of cloned/split Gaussians to a lower value [S1].

7. **Pruning (Every 1000 iterations)**:
   - Remove Gaussians with opacity $\alpha_j < \alpha_{min}$ (default $\alpha_{min} = 0.05$) [S1].
   - Remove Gaussians with excessively large world-space or view-space radius [S1].

8. **Compactness-Based Densification (Every 1000 iterations)**:
   - Perform additional densification based on compactness metrics to handle low-frequency details [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
from gsplat import rasterization  # Assuming gsplat library for core rasterization

class GaussianSplattingTrainer:
    def __init__(self, points, images, poses, intrinsics, config):
        self.points = points  # Nx3
        self.images = images  # List of HxWx3 tensors
        self.poses = poses    # Nx4x4
        self.intrinsics = intrinsics
        self.config = config
        
        # Initialize Gaussian attributes
        self.pos = nn.Parameter(points.float())
        self.rot = nn.Parameter(torch.zeros(len(points), 4))
        self.rot.data[:, 0] = 1.0  # Identity quaternion
        self.scale = nn.Parameter(torch.log(torch.ones(len(points), 3) * 0.1))
        self.opacity = nn.Parameter(torch.zeros(len(points), 1))
        self.sh_dc = nn.Parameter(torch.zeros(len(points), 3))
        self.sh_rest = nn.Parameter(torch.zeros(len(points), 72))  # For SH degree 1
        
        self.optimizer = torch.optim.Adam([
            {'params': self.pos, 'lr': config.lr_pos},
            {'params': self.rot, 'lr': config.lr_rot},
            {'params': self.scale, 'lr': config.lr_scale},
            {'params': self.opacity, 'lr': config.lr_opacity},
            {'params': self.sh_dc, 'lr': config.lr_sh},
            {'params': self.sh_rest, 'lr': config.lr_sh}
        ])

    def forward(self, camera_idx):
        # Project Gaussians and rasterize
        # Returns rendered image and depth
        rendered_img, rendered_depth = rasterization(
            self.pos, self.rot, self.scale, self.opacity, self.sh_dc, self.sh_rest,
            self.poses[camera_idx], self.intrinsics[camera_idx],
            width=self.config.width, height=self.config.height
        )
        return rendered_img, rendered_depth

    def step(self, camera_idx):
        self.optimizer.zero_grad()
        
        # Forward pass
        rendered_img, _ = self.forward(camera_idx)
        gt_img = self.images[camera_idx]
        
        # Loss computation
        loss_l1 = torch.mean(torch.abs(rendered_img - gt_img))
        loss_ssim = torch.mean(torch.abs(rendered_img - gt_img))
        loss = (1 - self.config.lambda_ssim) * loss_l1 + self.config.lambda_ssim * loss_ssim
        
        # Scale loss for FP16 stability
        loss = loss * self.config.loss_scale
        
        # Backward pass
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.pos, 1.0)
        torch.nn.utils.clip_grad_norm_(self.rot, 1.0)
        torch.nn.utils.clip_grad_norm_(self.scale, 1.0)
        
        self.optimizer.step()

    def densify_and_prune(self, iteration):
        if iteration % self.config.densify_interval == 0:
            # Compute view-space position gradients
            grads = self.pos.grad.norm(dim=1)
            
            # Split and Clone
            split_mask = grads > self.config.T_pos
            clone_mask = (grads > self.config.T_pos) & (self.scale.exp().sum(dim=1) < self.config.scale_threshold)
            
            # Implement split and clone logic here (add new Gaussians to parameters)
            # [G] Implementation detail: Splitting involves duplicating the Gaussian,
            # perturbing the position of one copy, and resetting its opacity.
            
        if iteration % self.config.prune_interval == 0:
            # Prune low opacity Gaussians
            prune_mask = self.opacity.sigmoid() < self.config.alpha_min
            # [G] Implementation detail: Remove parameters corresponding to prune_mask
            # and re-index the remaining Gaussians.
```

### Parameters
- **Learning Rate**: $1 \times 10^{-3}$ for Adam [S3].
- **SH Degree**: 1 (DC + 1st order) is typical for real-time; 2 for higher quality [S3].

- **Pruning Interval**: Every 1000 iterations [S1].
- **Position Gradient Threshold ($T_{pos}$)**: 0.02 [S1].
- **Opacity Threshold ($\alpha_{min}$)**: 0.05 [S1].

- **Loss Scale**: Automatic scaling factor for FP16 stability [S2].

### Edge Cases and Pitfalls
- **Precision**: Half-precision (FP16) rasterization can introduce numerical errors in alpha blending. Use mixed-precision support on critical paths and fixed-point representation for large-magnitude intermediate values [S17, unofficial]. At high resolutions, the dynamic range of screen-space coordinates can cause boundary computation errors [S17, unofficial].
 Use 3DGS Self-Initialization to supplement SfM points by training a lightweight 3DGS and reusing primitive centers [S14].
 Use methods like DeSplat to separate static and transient Gaussians [S1].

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
QuantumGS is a hybrid quantum-classical framework that integrates Variational Quantum Circuits (VQCs) into the 3D Gaussian Splatting pipeline to capture high-frequency view-dependent effects, such as sharp reflections and transparency, which classical Multi-Layer Perceptrons (MLPs) struggle to model efficiently in low-parameter regimes [S1].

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
SCION is a hierarchical compositional scene representation that replaces the millions of independent Gaussians used in standard 3D Gaussian Splatting (3DGS) with a compact vocabulary of reusable local primitives and lightweight world-space instances [S1].  Unlike prior codebook methods that share parameters across distinct splats or require manual instance selection, SCION builds shared primitives and recovers structure automatically, enabling compact storage (e.g., 1.2 MB) and instance-level editing without retraining [S1].

### [On-the-Fly GS](17509-on-the-fly-gs.md)
On-the-Fly GS is a progressive framework for near real-time 3D Gaussian Splatting (3DGS) field optimization that enables robust online training during discrete image acquisition. It addresses the limitation of standard 3DGS, which requires offline training after full Structure-from-Motion (SfM) processing. Unlike SLAM-based methods such as GS-SLAM or RTG-SLAM that require spatial and temporal continuity and often depth priors, On-the-Fly GS handles discrete images captured in an arbitrary manner without spatiotemporal continuity, relying only on a certain degree of overlap with previously registered images.

### [View-Dependent and Appearance Modeling](17617-view-dependent-and-appearance-modeling.md)
View-Dependent and Appearance Modeling replaces the static or simple spherical harmonic (SH) color attributes of 3D Gaussian primitives with functions that predict color based on the viewing direction, surface geometry, and material properties [G]. This solves the problem of inaccurate rendering of specular highlights, anisotropic reflections, and complex lighting interactions that standard 3D Gaussian Splatting (3DGS) fails to capture due to its Lambertian or low-order SH approximations. It sets itself apart from standard 3DGS by explicitly modeling directional reflectance or using neural networks to predict view-dependent residuals.

### [Optimization and Training Loop](17791-optimization-and-training-loop.md)
The Optimization and Training Loop is the iterative process that minimizes the photometric difference between rendered images and ground-truth photographs by adjusting the parameters of a set of 3D Gaussians. It differs from non-differentiable methods by using gradient descent to simultaneously update millions of parameters based on the differentiable rasterizer's output, rather than relying on blind search or Monte Carlo sampling.

### [BAD-Gaussians](18036-bad-gaussians.md)
BAD-Gaussians recovers a sharp 3D scene representation by jointly learning camera motion trajectories and 3D Gaussian parameters from a sequence of motion-blurred images, inaccurate poses, and sparse point clouds. It solves the problem of reconstructing high-quality geometry and appearance from blurry inputs where standard 3D Gaussian Splatting fails due to unmodeled motion blur. It sets itself apart from sibling methods like [DeSplat](12925-desplat.md) and [360 Gaussian Splatting](12929-360-gaussian-splatting.md) by explicitly modeling the physical motion blur formation process via virtual camera poses and optimizing the camera trajectory (start and end poses) alongside the Gaussians, rather than assuming static sharp inputs or using different blur kernels.

### [LiteTex-GS](18111-litetex-gs.md)
LiteTex-GS is a fast and lightweight texturing framework for 3D Gaussian Splatting that decouples geometry from appearance by assigning independent local RGB texture maps to each Gaussian primitive. It solves the computational overhead of high-resolution texturing by initializing compact low-resolution maps and progressively allocating higher resolution only to primitives with significant reconstruction errors, using a global-to-local capacity allocation strategy. Unlike prior methods that statically allocate texture resolution, LiteTex-GS uses a frequency-aware scheduler to coordinate image supervision, texture-cap release, and primitive densification, while employing a contribution- and area-aware pruning strategy to eliminate low-utility Gaussians.

### [Virtual Camera Optimization for Mirror Reflections](18121-virtual-camera-optimization-for-mirror-reflections.md)
Virtual Camera Optimization for Mirror Reflections (GSIM) is a method for rendering physically accurate mirror reflections in 3D Gaussian Splatting (3D-GS) by modeling reflections as images captured by virtual cameras positioned symmetrically to the real camera across the mirror plane. It solves the problem of multi-view inconsistencies and blurriness caused by 3D-GS misinterpreting reflections as virtual 3D space behind the mirror. Unlike NeRF-based methods that use ray tracing, this method maintains real-time rendering speeds by using standard rasterization from the virtual camera pose.

### TruncGradGS
TruncGradGS is a modification to the 3D Gaussian Splatting (3DGS) rasterization gradient computation that replaces near-zero Gaussian derivative tails with a linear surrogate to solve the vanishing gradient problem in dynamic scenes with large inter-frame displacements [S1]. It sets itself apart from standard 3DGS by ensuring that Gaussians discarded by the alpha-blending threshold still receive gradient updates, thereby maintaining gradient flow for primitives that are distant or rapidly moving [S1].

### EfficientGS
EfficientGS is an optimized adaptation of 3D Gaussian Splatting (3DGS) designed for efficient large-scale, high-resolution scene representation [S1]. It reduces redundancy in 3DGS to alleviate computational and storage demands without sacrificing quality [S1].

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
BoundedGS is a memory-efficient training and rendering method for 3D Gaussian Splatting (3DGS) that bounds GPU memory usage during high-resolution training by separating rasterization and projection backward passes [S1]. It replaces full-frame projection with group-based candidate screening, leaf budget management, and compact gradient storage to limit the active working set [S1]. Unlike InfiniGS, which uses image blocks and asynchronous optimization, BoundedGS examines the lifetime of rasterization forward and backward caches within a complete view on one GPU [S1].

### [Connectivity-based Visibility for 3D Gaussian Splatting](20071-connectivity-based-visibility-for-3d-gaussian-splatting.md)
This method replaces the standard depth-ordered blending of all overlapping points in 3D Gaussian Splatting (3DGS) with a visibility filtering step based on a connectivity relationship graph. By retrieving only visible points from the point cloud for blending, it reduces memory consumption and accelerates rendering, enabling the optimization of large-scale scenes (e.g., autonomous driving sequences with tens of millions of points) that would otherwise exceed GPU memory limits. It sets itself apart from standard 3DGS by explicitly discarding unseen points during the compositing phase, whereas standard 3DGS blends a set of depth-ordered points including many unseen ones.

### [Sketch and Patch](20108-sketch-and-patch.md)
Sketch and Patch is a hybrid 3D Gaussian representation method that categorizes Gaussians into two distinct roles: Sketch Gaussians, which define scene boundaries and high-frequency features, and Patch Gaussians, which cover smoother, broader regions. It solves the problem of storage inefficiency and redundancy in standard 3D Gaussian Splatting (3DGS), where adaptive density control overestimates densification needs in high-frequency areas, leading to redundant Gaussian clusters along edges. Unlike conventional 3D downsampling or tiling which degrade visual quality due to the tightly coupled, heterogeneous nature of 3DGS Gaussians, this method separates Gaussians by role to allow specialized encoding.

### [Scene Extent and Camera Initialization](20164-scene-extent-and-camera-initialization.md)
[Empty]

### [Gradient-Aware Super Sampling (GASS)](20492-gradient-aware-super-sampling-gass.md)
Gradient-Aware Super Sampling (GASS) is a post-rendering module that leverages the continuous differentiability of 3D Gaussian Splatting (3DGS) to extract image gradients, which guide a refinement network to enable high-fidelity super sampling from low-resolution inputs. It addresses aliasing artifacts and detail loss inherent in standard 3DGS rendering by combining low-resolution frame intensities with their spatial gradients and historical features. Unlike UpscaleGS, which uses image-space gradients to fit a bicubic spline function, GASS employs a network to leverage geometric and historical priors for more robust interpolation.

### [3D Gaussian Splatting for CT](20630-3d-gaussian-splatting-for-ct.md)
3D Gaussian Splatting for CT (3DGR-CT) is a sparse-view Computed Tomography (CT) reconstruction method that represents the volumetric density field as a set of learnable 3D Gaussians, optimized via a differentiable CT projector. It solves the artifacts and noise inherent in sparse-view acquisitions by replacing implicit neural representations (INRs) with an explicit Gaussian basis, enabling precise recovery of physical CT values required for clinical applications like dose calculation. Unlike standard 3D Gaussian Splatting which uses 2D splatting for novel view synthesis, this method employs NeRF-style volumetric rendering to align with X-ray physics, and unlike INRs, it avoids spectral bias to better reconstruct sharp boundaries.

### [AquaMass-GS](20667-aquamass-gs.md)
AquaMass-GS is a per-scene underwater rendering method that decouples object appearance from water transport by coupling a standard object-Gaussian scene model to a separate field of normalized free-space water Gaussians. It solves the entanglement of attenuation and backscatter with object appearance, and the inability to query water transport independently of object sampling, by using cell-volume weighting for optical mass semantics and analytic finite-path integration with coverage normalization. Unlike global or direction-conditioned predictors, it keeps water transport spatially queryable in free space, evaluating only the traversed finite segment from camera to visible surface.

### [GS-Scale Host Offloading](20685-gs-scale-host-offloading.md)
**GS-Scale** is a training framework for 3D Gaussian Splatting that reduces GPU memory usage by storing all Gaussian parameters and optimizer states in host (CPU) memory, transferring only a necessary subset to the GPU on demand for each forward and backward pass. It sets itself apart from GPU-Only training by preventing Out-of-Memory (OOM) errors on large scenes, and from naive host offloading by achieving significantly faster training speeds through system-level optimizations.

### [DeltaSplat](20851-deltasplat.md)
DeltaSplat is a feed-forward refinement module that applies $K$ forward-only update steps to an initial 3D Gaussian Splatting (3DGS) representation to reduce rendering-observation discrepancies without test-time gradient backpropagation. It addresses the quality gaps caused by single-pass prediction and camera estimation errors in pose-free feed-forward 3DGS by iteratively rendering current Gaussians at input context views and predicting per-Gaussian updates from rendering residuals, conditioned on Plücker rays and rendered depth. Unlike optimization-based methods that use long-time gradient descent or one-shot feed-forward models that lack evidence absorption, DeltaSplat combines feed-forward efficiency with scene-adaptive refinement.

### [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md)
This article defines the core rendering pipeline and acceleration strategies for 3D Gaussian Splatting (3DGS), which projects a set of 3D Gaussian primitives to 2D screen space and performs alpha blending to synthesize images [G]. It sets itself apart from sibling methods by providing the foundational mechanisms—tiling, sorting, culling, and memory management—that other articles extend with specific optimizations (e.g., hardware acceleration, occupancy criteria, or parallel rasterization).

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
DeMapGS is a structured Gaussian Splatting framework that jointly optimizes a deformable template mesh and surface-attached 2D/3D Gaussian splats to reconstruct high-fidelity meshes with extractable surface attributes [S1]. It overcomes the topological inconsistencies of independent point-based splatting by anchoring primitives to a parametric surface, enabling robust editing and the extraction of diffuse, displacement, and normal maps [S1].

### Selective Defocus Blurring
Selective Defocus Blurring predicts a per-Gaussian scale offset $\delta s_j$ to selectively enlarge covariances, creating pixel-wise variable blur kernels that match spatially varying scene blurriness [S4]. It predicts $\delta s_j$ for each Gaussian $j$ using a compact MLP, adds the offset to the base scale to transform the covariance, projects the transformed covariance to 2D space, and uses it as a pixel-wise blur kernel during rasterization [S4]. If $\delta s_j$ is predicted as a constant for all Gaussians, it degrades to a uniform Gaussian blur over the entire image [S4]. Unlike a naive Gaussian blur which applies a single kernel to the whole image, or a learnable Gaussian kernel which optimizes a single mean/variance for average blurriness, this method predicts per-Gaussian offsets, enabling spatially varying blur shapes and magnitudes [S4].

### Denoise-GS
Denoise-GS is a self-supervised denoising method for sparse-view 3D Gaussian Splatting that combines unsupervised image denoising with explicitly differentiable 3DGS to address suboptimal reconstruction performance in sparse view and noisy scenes [S5].  In Round 2, the UNet is fine-tuned using a composite loss balancing low-frequency consistency and perceptual detail consistency, and renders again on selected viewpoints [S5]. Unlike supervised methods that rely on annotated datasets, Denoise-GS uses unsupervised N2V, which requires no paired clean data and is robust to uncertain noise patterns in sparse viewpoint scenarios [S5].

### Multi-Scale Constraint
Multi-Scale Constraint uses position-aware point adaptive control to apply different scales to Gaussians based on viewer distance, improving rendering of distant objects [S6]. It defines a scaling factor $\gamma(\mu) = 1$ if $\|\mu - c\|^2 < 2r$, and $\gamma(\mu) = \|\mu - c\|^2 / r - 1$ if $\|\mu - c\|^2 \ge 2r$, where $r$ is the scene radius and $c$ is the center of cameras [S6]. If $\max(s) < g \cdot \gamma(\mu)$, it performs cloning; if $\max(s) \ge g \cdot \gamma(\mu)$, it executes splitting; and if $\max(s) > b \cdot \gamma(\mu)$, it eliminates the Gaussian ellipsoid, where $g$ and $b$ are scale threshold parameters [S6].

### LS-Gaussian Viewpoint Transformation
LS-Gaussian Viewpoint Transformation leverages inter-frame continuity for efficient sparse rendering by transforming the viewpoint between consecutive frames, rather than rendering each frame separately [S7]. It operates at the tile/Gaussian level to enable sparse rendering, unlike naive pixel warping which fails to reduce preprocessing and sorting costs because projected Gaussians are assigned to workloads at the tile level [S7]. Rendering quality degrades noticeably as the number of consecutively transformed frames increases due to the accumulation of interpolation errors [S7]. It is used in LS-Gaussian to enable sparse rendering where only one frame in every 6 frames is fully rendered, as demonstrated on Jetson AGX Orin [S7].

### Opacity Offset Table for DSA
Opacity Offset Table for DSA constructs an opacity offset table to model changes in digital subtraction angiography [S8].

### GAINS (Gaussian-based Inverse Rendering from Sparse multi-view captures)
GAINS is a two-stage inverse rendering framework that leverages foundation model priors to stabilize geometry and material estimation from sparse multi-view RGB captures [S9].  Stage II jointly optimizes material parameters and lighting using segmentation, intrinsic image decomposition (IID), and diffusion priors to minimize re-rendering loss [S9]. It uses 2DGS instead of 3DGS because 2DGS provides more accurate geometry reconstruction, which is essential for accurate material property estimation [S9]. The number of input views $N$ typically ranges from 4 to 32 [S9].

### SAGS (Adaptive Gaussian Splatting)
SAGS utilizes an adaptive 2D low-pass filter at inferencing time based on rendering resolution and camera distance to handle aliasing [S10, unofficial].

### GraphiGS
GraphiGS is a variant of the GraphiXS framework where the component distribution $\delta_\theta$ is modeled as a 3D Gaussian primitive, providing compact spatial support and exponential density decay [S11]. The distribution is defined as $\delta_{GS}(x; \mu, \Sigma) = \exp(-\frac{1}{2} (x - \mu)^T \Sigma^{-1} (x - \mu))$, where $\mu \in \mathbb{R}^3$ is the mean vector and $\Sigma \in \mathbb{R}^{3 \times 3}$ is the covariance matrix [S11]. GraphiGS uses Gaussian primitives which provide compact spatial support but may be limited in capturing broader uncertainty regions compared to heavy-tailed distributions [S11].

### Local 3DGS for Relative Pose Estimation
Local 3DGS for Relative Pose Estimation estimates the relative camera pose between two adjacent frames by optimizing a rigid SE-3 transformation applied to a pre-trained set of 3D Gaussians, rather than optimizing camera parameters directly [S12]. Given a pre-trained 3D Gaussian set $G_t^*$ and the next frame $I_{t+1}$, it optimizes the transformation $T_t$ to minimize the photometric loss between the rendered image of the transformed Gaussians and the next frame [S12]. During the optimization of $T_t$, all attributes (position, scale, rotation, opacity, SH coefficients) of the pre-trained 3D Gaussian $G_t^*$ are frozen to separate camera movement from Gaussian deformation/densification [S12]. The transformation $T$ is represented by a quaternion rotation $q \in so(3)$ and a translation vector $t \in \mathbb{R}^3$ [S12]. The pose optimization step typically requires 5-10 seconds to complete [S12].

### AM-GS Implementation Configuration
AM-GS holds the inherited object Gaussians, optimizer, loss, and direction-conditioned asymptotic-color head fixed so that only the spatial water representation and query change [S13, unofficial]. All reported differences, intervals, and percentages are computed from archived full-precision per-view or per-field arrays; table cells are rounded only for display [S13, unofficial]. It uses a fixed lattice size $N = 8$, applies coverage normalization, and uses geometric camera-ray distance for query [S13, unofficial]. It uses 2,048 water Gaussians and 12,288 RGB transport parameters [S13, unofficial]. Eighteen analytic-renderer unit tests covering diagonal rays, finite segments, anisotropic bases, culling, and transformed cameras agree with independent float64 integration within $2.90 \times 10^{-6}$ [S13, unofficial].

### 3DGS Self-Initialization
3DGS Self-Initialization generates additional Gaussian centers by training a lightweight 3DGS model and reusing its primitive centers as a point cloud to compensate for regions with insufficient image features [S14]. It trains a lightweight first-pass 3DGS $G^{(0)}$ on downsampled images, seeded by the SfM points $P_0$, using SH degree 0 (DC color) only [S14]. Training stops when densification plateaus or a small step budget is reached [S14]. It forms a colored point set $P_1$ by taking the primitive center $X_n = \mu_n$ and DC color $C_n = c_n$ for each Gaussian primitive $g_n$ [S14].

### Mesh-adsorbed Gaussian Representation (MaGS)
Mesh-adsorbed Gaussian Representation (MaGS) is a hybrid 3D representation composed of a triangular mesh and 3D Gaussians, where Gaussians are constrained to roam near the mesh surface, combining rendering flexibility with structured mesh properties [S15, unofficial]. During reconstruction, it uses RGD-Net to model relative displacement between the mesh and Gaussians to enhance rendering fidelity under mesh constraints [S15, unofficial]. Unlike conventional anchored/fixed mesh-Gaussian methods that rigidly bind Gaussians to the mesh, MaGS allows relative displacement via RGD-Net, bypassing the trade-off between rendering accuracy and deformation rationality [S15, unofficial].

### Intersection Depth
Intersection Depth is the depth of the intersection between the Gaussian and the ray emitted from the camera center, calculated by flattening the Gaussian ellipsoid into a planar shape [S16]. It applies scale regularization loss $L_s$ to squeeze the 3D Gaussian ellipsoids into highly flat shapes by constraining the minimum component of the scaling factor $s$ towards zero [S16]. The depth is calculated as $d(n, p) = r_z \cdot (n \cdot p) / (n \cdot r)$, where $r_z$ is the z-value of the ray direction $r$, $n$ is the normal, and $p$ is the position [S16].

### Mesh Extraction from Dynamic 3D Gaussians
Mesh Extraction from Dynamic 3D Gaussians extracts temporally consistent coarse meshes from dynamic Gaussians by generating a base mesh at one time step and using a deformation network to adjust vertices over time, preserving facet-ID correspondence [S15, unofficial]. It generates a single coarse mesh using a Truncated Signed Distance Function (TSDF) integrated from RGB-D views at a given time $t$, and applies a deformation network to adjust the mesh vertices over time [S15, unofficial]. Standard TSDF integration combined with quadric decimation on multiple views produces meshes lacking temporal facet-ID correspondence, which breaks the ability to transfer learned deformation principles from rendering to simulation [S15, unofficial].

### Numerical Precision Strategy
Numerical Precision Strategy preserves mathematical semantics of standard 3DGS blending while handling numerical precision limits, using lightweight mixed-precision support on critical paths and fixed-point representation for large-magnitude intermediate values [S17, unofficial]. At high resolutions, the main numerical challenge comes from the enlarged dynamic range of screen-space coordinates and local increments in boundary-related computation [S17, unofficial].  DeGS Eq. 19 application yields an average absolute error of $2.72 \times 10^{-4}$ relative to direct FP16 [S17, unofficial]. End-to-end rendering quality gap compared to GPU reference (RTX 3090): Average absolute gap/worst-case degradation is 0.225 dB / 0.478 dB in PSNR, 0.00155 / 0.00381 in SSIM, and 0.00112 / 0.00273 in LPIPS across 720p to 8K [S17, unofficial]. DeGS preserves mathematical semantics, so deviations arise only from limited numerical precision and LUT implementation, unlike pruning/compression which change the rendered result [S17, unofficial].

### Unified Initialization Protocol
Unified Initialization Protocol trains for 15,000 iterations using the original 2DGS framework, fixes the Gaussian primitive count, expands the Gaussian kernel to the higher flexibility kernel (GH), and completes the remaining 15,000-step training [S18]. This protocol is applied to original 2DGS, 2DGES, and 2DGH for fair comparison [S18].

## Operating characteristics

### Time and Memory Complexity
 Sorting and blending dominate the cost. Training time is typically several hours to days depending on scene size and resolution [S1, S3].
 For high-resolution scenes, $M$ can reach millions, requiring significant GPU memory (e.g., 8-16 GB for 4K scenes) [S1, S3].

### Measured Performance
- **Rendering Speed**: Real-time rendering (30-100+ FPS) is achievable on modern GPUs (e.g., RTX 3090, A100) for scenes with up to 1-2 million Gaussians at 1080p resolution [S1, S2].
- **Training Time**: Training on a single GPU (e.g., RTX 3090) takes 10-20 minutes for standard scenes (e.g., Mip-NeRF 360) and several hours for large-scale scenes [S1, S3].

### Scaling
- **Large-Scale Scenes**: Scaling to large scenes requires hierarchical structures or tiling to manage memory and computation [S1, S6].
- **High Resolution**: High-resolution rendering requires careful handling of numerical precision and memory bandwidth [S17, unofficial].

### Strengths and Limitations
- **Strengths**: Real-time rendering, high visual quality, explicit representation, easy to edit and manipulate [S1].

### When to Use and When Not
- **Use**: Real-time novel view synthesis, interactive applications, scenes with complex geometry and appearance [S1].

## Background

### Origin
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. 

### History and Development
Since its introduction, 3DGS has seen rapid development, with numerous variants addressing issues such as memory efficiency, dynamic scenes, and sparse-view reconstruction [S1, S2, S3]. 

### Where It Is Used
3DGS is used in computer vision, graphics, and AR/VR applications for novel view synthesis, scene reconstruction, and interactive visualization [S1, S3].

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
