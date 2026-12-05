# 3D Gaussian Splatting Implementation Details

Also called: 3DGS CUDA kernel implementation, GS Implementation Parameters, GSGEN Implementation Details, Gaussian Splatting Training Configuration, gsplat implementation details, half-precision rasterization implementation

## Overview
This article details the specific implementation parameters, optimization schedules, and kernel-level configurations required to train and render 3D Gaussian Splatting (3DGS) models efficiently. It addresses the problem of translating the theoretical differentiable rendering pipeline into a stable, high-performance GPU-accelerated training loop. It sets itself apart from general optimization strategies by focusing on the concrete hyperparameters (learning rates, thresholds, iteration intervals), data structures (covariance matrices, SH coefficients), and numerical precision choices (FP16 vs FP32) that determine convergence speed and visual fidelity.

## How it works
The implementation consists of a training loop managing Gaussian densification/pruning and a rasterization kernel handling forward/backward passes.

### Inputs and Outputs
- **Inputs**: Sparse or dense set of 2D images $\{I_k\}$, camera poses $\{C_k\}$ (extrinsics $R_k, t_k$ and intrinsics $K_k$), and an initial point cloud $\mathcal{P}_0$ from Structure-from-Motion (SfM).
- **Outputs**: A set of $N$ 3D Gaussian primitives $\mathcal{G} = \{G_i\}_{i=1}^N$, where each $G_i$ is defined by position $\mu_i$, covariance $\Sigma_i$ (or scale $s_i$ and rotation $q_i$), opacity $\alpha_i$, and spherical harmonic coefficients $c_{i,lm}$.

### Data Structures
1.  **Gaussian Primitive**:
    -   $\mu_i \in \mathbb{R}^3$: Center position.
    -   $s_i \in \mathbb{R}^3$: Scale vector (log-space stored for optimization).
    -   $q_i \in \mathbb{R}^4$: Rotation quaternion (normalized).
    -   $\alpha_i \in \mathbb{R}$: Opacity (sigmoid output).
    -   $c_{i,lm} \in \mathbb{R}^3$: SH coefficients for order $L$. Total $3(L+1)^2$ coefficients.
2.  **Covariance Matrix**:
    -   $\Sigma_i = R_i S_i S_i^T R_i^T$, where $S_i = \text{diag}(s_i)$ and $R_i$ is the rotation matrix from $q_i$.
    -   In the rasterizer, the 2D projected covariance $\Sigma'_i$ is computed via the Jacobian of the projection function.

### Training Loop Parameters
-   **Optimizer**: Adam [S3].
-   **Learning Rate**: $1 \times 10^{-3}$ for positions, scales, rotations, and opacities; $1.6 \times 10^{-3}$ for SH coefficients (order 0) [S3].
-   **Iterations**: Typically 30,000 for standard scenes [S3].
-   **Densification Interval**: Every 100 iterations [S3].
-   **Pruning Interval**: Every 200 iterations [S1].
-   **Compactness Densification**: Every 1000 iterations [S1].

### Densification and Pruning Steps
1.  **Gradient Tracking**: Store view-space position gradients $\nabla_{\mu} L$ for each Gaussian per iteration [S1].
2.  **Cloning**: If $\|\nabla_{\mu} L\| > T_{pos}$ (threshold $T_{pos} = 0.02$) [S1], clone the Gaussian. The clone is initialized with the parent's parameters but slightly perturbed position and zeroed SH coefficients (except DC) [S3].
3.  **Splitting**: If $\|\nabla_{\mu} L\| > T_{pos}$ and the Gaussian is small, split it into two. The new scales are scaled by a factor (e.g., 1.6) to maintain coverage [S3].
4.  **Pruning**: Remove Gaussians with opacity $\alpha_i < \alpha_{min}$ (typically 0.05) [S1]. Also remove Gaussians with excessively large world-space or view-space radii to prevent "floaters" [S1].
5.  **Compactness**: Periodically (every 1000 iters) merge or remove redundant Gaussians based on spatial proximity and opacity [S1].

### Rasterization Kernel (Forward Pass)
1.  **Projection**: For each Gaussian $i$, compute the 2D mean $\mu'_i$ and covariance $\Sigma'_i$ in screen space using the camera projection matrix $K$ and view matrix $V$.
    $$ \Sigma'_i = J W \Sigma_i W^T J^T $$
    where $W$ is the view transformation Jacobian and $J$ is the projection Jacobian [G].
2.  **Tile Assignment**: Assign Gaussians to image tiles (e.g., $16 \times 16$ pixels) based on their bounding box.
3.  **Sorting**: Sort Gaussians within each tile by depth (z-coordinate) to ensure correct alpha blending order [G].
4.  **Alpha Blending**: For each pixel, iterate through sorted Gaussians covering the pixel. Compute opacity contribution $\alpha_i$ and color $C_i$ (evaluated from SH coefficients at viewing direction). Composite:
    $$ C_{out} = \sum_{i \in \text{sorted}} C_i \alpha_i \prod_{j < i} (1 - \alpha_j) $$
    where $\alpha_i$ is the projected Gaussian's alpha at the pixel center.

### Backward Pass
-   Compute gradients $\frac{\partial L}{\partial \mu_i}, \frac{\partial L}{\partial s_i}, \frac{\partial L}{\partial q_i}, \frac{\partial L}{\partial \alpha_i}, \frac{\partial L}{\partial c_{i,lm}}$ using the chain rule through the alpha-compositing equation [G].
-   Update parameters using Adam optimizer.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(images, poses, initial_points, num_iterations=30000):
    # Initialize Gaussians from SfM points
    gaussians = [Gaussian(p, color=RGB_to_SH(p.color), opacity=0.1) for p in initial_points]
    optimizer = Adam(gaussians.parameters(), lr=1e-3)
    
    for iteration in range(1, num_iterations + 1):
        # 1. Sample a random image and pose
        idx = random_choice(len(images))
        image = images[idx]
        pose = poses[idx]
        
        # 2. Forward pass: Rasterize
        rendered_image = rasterize(gaussians, pose, image.shape)
        
        # 3. Compute Loss
        loss = compute_loss(rendered_image, image) # L1 + SSIM
        
        # 4. Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # 5. Update parameters
        optimizer.step()
        
        # 6. Densification (every 100 iters)
        if iteration % 100 == 0:
            gradients = get_view_space_gradients(gaussians)
            for g in gaussians:
                if gradients[g] > 0.02: # T_pos
                    if g.is_small():
                        split_gaussian(g)
                    else:
                        clone_gaussian(g)
        
        # 7. Pruning (every 200 iters)
        if iteration % 200 == 0:
            for g in gaussians:
                if g.opacity < 0.05: # alpha_min
                    remove_gaussian(g)
                elif g.radius > threshold:
                    remove_gaussian(g)
                    
        # 8. Compactness (every 1000 iters)
        if iteration % 1000 == 0:
            compactify(gaussians)
```

## Subtopics

### [DeSplat](12925-desplat.md)
Decomposes scene into static and transient Gaussians to remove distractors.

### [360 Gaussian Splatting](12929-360-gaussian-splatting.md)
Adapts rasterization for equirectangular images using OpenSfM.

### [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md)
Integrates mesh/SDF priors for structural fidelity.

### [Perceptual Wrapper](15438-perceptual-wrapper.md)
Post-processing network for high-frequency texture synthesis.

### [Inverse and Internal Rendering](15764-inverse-and-internal-rendering.md)
Handles internal volumes and global illumination.

### [Gaussian Frosting](15863-gaussian-frosting.md)
Adds adaptive Gaussian layer to mesh for fine details.

### [Semantic and Language Integration](15930-semantic-and-language-integration.md)
Associates semantic embeddings with Gaussians.

### [3D Difference-of-Gaussians (3D-DoG)](16198-3d-difference-of-gaussians-3d-dog.md)
Uses positive/negative Gaussians for sharp edges.

### [Pruning and Density Control](16215-pruning-and-density-control.md)
Dynamic management of Gaussian population.

### [QuantumGS](16253-quantumgs.md)
Uses Variational Quantum Circuits for view-dependent effects.

### [Dynamic and Spacetime Modeling](16342-dynamic-and-spacetime-modeling.md)
Parameterizes Gaussians as functions of time.

### [Closed-Form Triangle Splatting (CF-Splat)](16773-closed-form-triangle-splatting-cf-splat.md)
Linear least-squares solution for mesh-based appearance.

### [Softmax-GS](16854-softmax-gs.md)
Enforces softmax competition to reduce popping artifacts.

### [Student’s t-Primitive Representation](17072-student-s-t-primitive-representation.md)
Heavy-tailed primitives for robustness.

### [Hierarchical, Graph-Based, and Adaptive Structures](17106-hierarchical-graph-based-and-adaptive-structures.md)
Organizes Gaussians for scalability.

### [Variable Basis Mapping (VBM)](17312-variable-basis-mapping-vbm.md)
Wavelet-domain transformation to Gaussians.

### [Human Gaussian Splatting](17349-human-gaussian-splatting.md)
Animatable human avatars from monocular video.

### [Uncertainty and Probabilistic Modeling](17380-uncertainty-and-probabilistic-modeling.md)
Models parameter distributions.

### [SCION](17424-scion.md)
Hierarchical compositional representation with reusable primitives.

### [On-the-Fly GS](17509-on-the-fly-gs.md)
Progressive online training from discrete images.

### [View-Dependent and Appearance Modeling](17617-view-dependent-and-appearance-modeling.md)
Advanced reflectance models.

### [Optimization and Training Loop](17791-optimization-and-training-loop.md)
General iterative gradient-based procedure.

### [BAD-Gaussians](18036-bad-gaussians.md)
Jointly learns camera trajectories and Gaussians from blurry images.

### [LiteTex-GS](18111-litetex-gs.md)
Fast texturing with local RGB maps.

### [Virtual Camera Optimization for Mirror Reflections](18121-virtual-camera-optimization-for-mirror-reflections.md)
Models reflections via virtual cameras.

### [TruncGradGS](18675-truncgradgs.md)
Linear surrogate for vanishing gradients in dynamic scenes.

### [EfficientGS](18681-efficientgs.md)
Optimized for large-scale high-resolution scenes.

### [Variational 3D Gaussians](18706-variational-3d-gaussians.md)
Probabilistic SH coefficients.

### [EnvMap-GS](18915-envmap-gs.md)
Separates foreground/background for outdoor captures.

### [Thermal-Physics-Informed 3D Gaussian Splatting](18935-thermal-physics-informed-3d-gaussian-splatting.md)
Infrared radiative transfer modeling.

### [Environment Map Generation from Gaussian Background](18942-environment-map-generation-from-gaussian-background.md)
Converts background to equirectangular map.

### [MAC-Splat](19210-mac-splat.md)
Sparse-view training with 3D consistency supervision.

### [Heat Kernel Textures (HKTex)](19427-heat-kernel-textures-hktex.md)
UV-free textures on manifolds.

### [EOGS (Earth-observation Gaussian Splatting)](19449-eogs-earth-observation-gaussian-splatting.md)
Satellite photogrammetry adaptation.

### [BoundedGS](20068-boundedgs.md)
Memory-efficient training by bounding GPU usage.

### [Connectivity-based Visibility for 3D Gaussian Splatting](20071-connectivity-based-visibility-for-3d-gaussian-splatting.md)
Visibility filtering via graph.

### [Sketch and Patch](20108-sketch-and-patch.md)
Separates Gaussians into sketch and patch roles.

### [Scene Extent and Camera Initialization](20164-scene-extent-and-camera-initialization.md)

### [Gradient-Aware Super Sampling (GASS)](20492-gradient-aware-super-sampling-gass.md)
Post-rendering super-sampling.

### [3D Gaussian Splatting for CT](20630-3d-gaussian-splatting-for-ct.md)
Sparse-view CT reconstruction.

### [AquaMass-GS](20667-aquamass-gs.md)
Underwater rendering with water Gaussians.

### [GS-Scale Host Offloading](20685-gs-scale-host-offloading.md)
CPU-hosted training for large scenes.

### [DeltaSplat](20851-deltasplat.md)
Iterative refinement for pose-free feed-forward GS.

### [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md)
Computational mechanisms for rasterization.

### [ClunoGS Unified Optimization](21178-clunogs-unified-optimization.md)
Joint optimization for Language GS.

### [Splat and Replace](21189-splat-and-replace.md)
Fuses repetitive instances.

### [Shared Representation for Repetitive Elements](21241-shared-representation-for-repetitive-elements.md)
Shared geometry for repeated objects.

### [Parameter-level Geometry-Appearance Decoupling](21297-parameter-level-geometry-appearance-decoupling.md)
Isolates geometry and appearance updates.

### [Radiance Field-Informed Gaussian Splatting](21331-radiance-field-informed-gaussian-splatting.md)
NeRF-initialized GS.

### [Hybrid Gaussian Splatting](21999-hybrid-gaussian-splatting.md)
Static/transient decoupling.

### [Laplacian-Based Deformation for Gaussian Splatting](22006-laplacian-based-deformation-for-gaussian-splatting.md)
Proxy-free geometric editing.

### [GS2Mesh](22457-gs2mesh.md)
Mesh extraction via stereo-matching.

### [Anchor-based and Coupled Primitives](22458-anchor-based-and-coupled-primitives.md)
Compact anchor-based initialization.

### [Hybrid Radiance Fields (HyRF)](22697-hybrid-radiance-fields-hyrf.md)
Gaussians + neural grids.

### [Distractor Removal and Robust Masking](23014-distractor-removal-and-robust-masking.md)
Handles transient objects.

### [Stochastic Solid Gaussian Rendering](23238-stochastic-solid-gaussian-rendering.md)
Principled volume rendering.

### [UniqueSplat](23256-uniquesplat.md)
Feed-forward dynamic GS.

### [Camera and Projection Models](23322-camera-and-projection-models.md)
Projection geometry modifications.

### [RaDe-GS Rasterized Depth and Normal Computation](23402-rade-gs-rasterized-depth-and-normal-computation.md)
Direct depth/normal from splats.

### [Compression and Quantization](23646-compression-and-quantization.md)
Memory reduction techniques.

### [PFGS (Point Cloud Rendering via Feature Splatting)](23998-pfgs-point-cloud-rendering-via-feature-splatting.md)
Generalizable point cloud rendering.

### [Point Feature Gaussian Splatting (PFGS)](23999-point-feature-gaussian-splatting-pfgs.md)
Sparse point cloud rendering.

### [Spectral-GS](24108-spectral-gs.md)
Shape constraints via spectral analysis.

### [RaySplat Gradient Computation](24192-raysplat-gradient-computation.md)
Backward pass for ray-traced GS.

### [Iterative Error Quantification](24232-iterative-error-quantification.md)
Post-training pruning.

### [View-adaptive Group Initialization Strategy](24233-view-adaptive-group-initialization-strategy.md)
Efficient camera pairing.

### [Splaxel](24302-splaxel.md)
Distributed training with pixel-level communication.

### [GIFSplat](24306-gifsplat.md)
Feed-forward iterative refinement.

### [Shared Feature Anchor (SFA)](24340-shared-feature-anchor-sfa.md)
Reduces redundancy via shared hash-grid.

## Operating characteristics
-   **Time Complexity**: Training is $O(N \cdot I \cdot P)$ where $N$ is Gaussian count, $I$ is iterations, $P$ is pixels. Rasterization is $O(N \cdot T)$ where $T$ is tiles, but effectively linear with respect to visible Gaussians due to culling.
-   **Memory Complexity**: $O(N \cdot D)$ where $D$ is feature dimension (SH coefficients). High-resolution scenes can exceed GPU memory, requiring offloading [S17, unofficial] or tiling .
-   **Performance**: Real-time rendering (30-100+ FPS) on modern GPUs (RTX 3090/4090) for standard resolutions [S17, unofficial]. Training takes 10-30 minutes for typical scenes [S3].
-   **Strengths**: Fast training, real-time rendering, explicit representation.
-   **Limitations**: High memory usage for large scenes, artifacts in textureless regions, sensitivity to initialization [S14].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. It builds on the concept of splatting (rasterizing 3D primitives to 2D) and differentiable rendering. The method gained popularity for its ability to achieve photorealistic novel view synthesis at interactive frame rates, surpassing NeRFs in speed while maintaining comparable quality. It has since been extended to dynamic scenes, large-scale environments, and various specialized applications.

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
