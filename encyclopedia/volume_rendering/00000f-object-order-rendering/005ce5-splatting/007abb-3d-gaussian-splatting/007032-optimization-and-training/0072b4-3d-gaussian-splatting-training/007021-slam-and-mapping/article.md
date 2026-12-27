# SLAM and Mapping

## Overview
SLAM and Mapping in the context of 3D Gaussian Splatting (3DGS) refers to the simultaneous estimation of camera poses and the construction of a 3D scene representation using Gaussian primitives or hybrid neural fields [G]. It solves the problem of building a consistent, high-fidelity 3D model from a stream of uncalibrated or partially calibrated RGB-D or stereo images while tracking the camera trajectory in real-time [G]. Unlike offline reconstruction methods that assume known poses, this method jointly optimizes geometry, appearance, and pose, often addressing challenges like lighting changes, dynamic objects, and drift through specialized loss functions, densification strategies, and loop closure mechanisms [S5, S7][S10, unofficial]. It distinguishes itself from sibling methods like [Physical Parameter Optimization](4111-physical-parameter-optimization.md) by focusing on the spatiotemporal consistency of the map and pose, rather than just material properties, and from [Densification Strategy](6234-densification-strategy.md) by integrating densification into the SLAM loop for online expansion [G]. The method varies significantly depending on the underlying representation (explicit Gaussians vs. implicit fields) and the SLAM architecture (unified vs. hybrid) [G].

## How it works
**Inputs:** A sequence of RGB images $C_t$, depth maps $D_t$ (optional but common), and initial camera poses $T_0$ [G].
**Outputs:** A set of 3D Gaussians (means $\mu$, covariances $\Sigma$, opacities $\alpha$, spherical harmonics coefficients $c$) or a neural field representation, and a trajectory of camera poses $\{T_t\}$ [G].

**Data structures:** Gaussian primitives are stored as arrays of $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$, opacity $\alpha \in \mathbb{R}$, and SH coefficients $c \in \mathbb{R}^{3 \times (L+1)^2}$. Neural field representations use sparse voxel octrees or triplanes with associated MLP weights [S3, S7].

**Numbered steps:**
1. **Initialization:** Initialize the Gaussian model with points from Structure-from-Motion (SfM) or the first frame's depth. Set initial camera pose $T_0$ [S9, unofficial].
2. **Tracking (Pose Optimization):** For a new frame $t$, initialize pose $T_t$ using a constant velocity assumption or the previous pose. Render the current model from $T_t$ to get predicted color $\hat{C}_t$ and depth $\hat{D}_t$. Compute a tracking loss $L_{tracking}$ between input $(C_t, D_t)$ and rendered $(\hat{C}_t, \hat{D}_t)$. Optimize only the pose parameters $T_t$ (6 DoF) using gradient descent [S5].
3. **Mapping (Map Optimization):** Select a sliding window of $N_{kf}$ keyframes (including the current frame). For each frame in the window, randomly sample $N_m$ rays and transform them into the world coordinate system using estimated poses. Sample points within sparse voxels along these rays. Render pixels from the sample points. Compute a mapping loss $L_{mapping}$ (typically L1/SSIM for color, L1 for depth). Optimize Gaussian parameters (position, scale, rotation, opacity, SH) and potentially keyframe poses [S7].
4. **Densification and Pruning:** Add new Gaussians in regions with high reprojection error or low opacity. Prune Gaussians with opacity below a threshold (e.g., 0.005) [G].
5. **Loop Closure (Optional):** Detect loops using appearance or geometric features, and optimize a pose graph to correct drift [S10, unofficial].

**Formulas:**
Tracking loss decouples lightness to handle illumination changes:
$$ L_{tracking} = \lambda_{color} |\rho(\hat{C}) - \rho(C)| + \lambda_{depth} |\hat{D} - D| $$
where $\rho$ converts RGB to LAB space, $C$ is the input image, $\hat{C}$ is the rendered image, $D$ is the input depth, and $\hat{D}$ is the rendered depth [S5].

Active mapping selects informative views by maximizing Expected Information Gain (EIG):
$$ P_j^* = \arg \max_{P_j} \text{tr} \left( \sum_{x_{acq_i} \in P_j} H''[y_{i\_acq}|x_{acq_i}, w^*] \right) H''[w^*|D_{train}]^{-1} $$
where $P_j$ is a candidate path, $x_{acq_i}$ is a camera position on the path, $H''$ is the Hessian of the loss with respect to parameters, and $w^*$ are the current optimal parameters [S6].

Active exploration selects next-best views using density and information gain:
$$ s^*_g = \arg\min_{s_g \in S_g} (\lambda_{cp} l_{cp}(x_{s_g}) - \lambda_{ig} E_s(s_g)) $$
where $x_{s_g}$ is the 3D location of goal candidate $s_g$ [S4, unofficial].

**Parameters:** $\lambda_{color} = 0.5$ (weight for color term), $\lambda_{depth} = 1.0$ (weight for depth term) [S5]. $N_{kf}$: Number of keyframes randomly selected for the optimization window. $N_m$: Number of rays randomly sampled for each frame in the optimization window [S7].

**Edge cases and pitfalls:** Lighting changes can break photometric tracking; decoupling lightness via LAB space conversion mitigates this [S5]. Parallel tracking and mapping architectures suffer from shared resource access latency; lock-free structures are recommended but not always implemented [S7]. Pose drift accumulates without loop closure or global optimization [S10, unofficial]. Densification thresholds require tuning to avoid overfitting to noise or underfitting sparse regions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def slam_loop(frames, initial_poses):
    gaussians = initialize_gaussians(initial_poses[0].depth) # Initialize with SfM or depth points [S9, unofficial]
    poses = initial_poses
    keyframe_window = []
    
    for t in range(len(frames)):
        # Tracking
        pose_t = poses[t-1] # Initialize pose using constant velocity assumption [S5]
        rendered_color, rendered_depth = render_gaussians(gaussians, pose_t, frames[t].camera_intrinsics) # Render predicted color and depth [S5]
        tracking_loss = compute_tracking_loss(rendered_color, rendered_depth, frames[t].color, frames[t].depth) # L_tracking decoupling lightness [S5]
        pose_t = optimize_pose_gradient_descent(pose_t, tracking_loss) # Optimize 6 DoF pose [S5]
        poses.append(pose_t)
        
        # Mapping
        keyframe_window.append((frames[t], pose_t))
        if len(keyframe_window) > N_kf:
            keyframe_window.pop(0)
            
        for frame, pose in keyframe_window:
            rays = sample_rays(frame, pose, N_m) # Randomly sample N_m rays in world coordinates [S7]
            rendered_color, rendered_depth = render_gaussians(gaussians, pose, frame.camera_intrinsics)
            mapping_loss = compute_mapping_loss(rendered_color, rendered_depth, frame.color, frame.depth) # L1/SSIM color, L1 depth [S7]
            mapping_loss.backward()
            optimize_gaussians_and_poses() # Jointly optimize Gaussian parameters and keyframe poses [S7]
            
        # Densification & Pruning
        gaussians.densify(high_error_regions) # Add new Gaussians in high error/low opacity regions [G]
        gaussians.prune(opacity_threshold=0.005) # Prune Gaussians with opacity < 0.005 [G]
        
        # Loop Closure (Optional)
        if detect_loop(pose_t): # Detect loops using appearance/geometric features [S10, unofficial]
            optimize_pose_graph() # Optimize pose graph to correct drift [S10, unofficial]
```

## Subtopics

### [CG-SLAM](9196-cg-slam.md)
CG-SLAM is a SLAM and mapping method for 3D Gaussian Splatting that introduces an uncertainty map into the training process based on the rendered depth to improve reconstruction quality. It distinguishes itself by using depth uncertainty to guide densification and optimization, rather than relying solely on photometric error. It is chosen when depth sensor noise is significant and needs to be explicitly modeled. Link: [CG-SLAM](9196-cg-slam.md).

### [CP-SLAM](11948-cp-slam.md)
CP-SLAM is a neural point-based hybrid neural field SLAM system designed for multi-agent cooperative localization and mapping with loop closure. It distinguishes itself by introducing a keyframe-associated neural point representation inspired by PointNeRF, where each point maintains a learnable neural feature for scene encoding. This approach allows per-point features to be adjusted during pose graph optimization, integrating odometry, loop detection, sub-map fusion, and global refinement into a unified framework. Link: [CP-SLAM](11948-cp-slam.md).

### [iMAP](11979-imap.md)
iMAP is the first NeRF-based dense online Simultaneous Localization and Mapping (SLAM) model, jointly optimizing camera pose and an implicit scene representation in the form of a Neural Radiance Field (NeRF). It uses an iterative two-step approach: tracking (pose optimization with respect to NeRF) and mapping (bundle adjustment for joint optimization of pose and NeRF parameters). Unlike siblings using explicit structures or hybrid representations, iMAP relies on a single Multilayer Perceptron (MLP) for the entire map. The tracking step runs in parallel with the slower mapping step, allowing pose estimation to approach camera framerate. Link: [iMAP](11979-imap.md).

### [Semantic-aware mapping](12053-semantic-aware-mapping.md)
Semantic-aware mapping integrates 2D semantic information into the simultaneous localization and mapping (SLAM) process to guide the optimization of 3D scene representations, such as 3D Gaussians or Neural Radiance Fields (NeRFs). It addresses geometric ambiguity and dynamic object interference by distilling 2D semantic labels to constrain 3D structure, or by using semantic priors to distinguish dynamic from static elements. It distinguishes itself from sibling methods by explicitly leveraging semantic cues or class-wise decomposition to guide reconstruction, rather than relying solely on photometric or geometric constraints. Link: [Semantic-aware mapping](12053-semantic-aware-mapping.md).

### [RNR-Map Construction](16526-rnr-map-construction.md)
RNR-Map Construction embeds visual information from an RGB-D image into a 2D grid map (RNR-Map) using a pretrained encoder and inverse camera projection. It differs from sibling methods like [iMAP](11979-imap.md) by operating directly on latent codes to bypass the computationally expensive differentiable rendering step required for alignment, enabling high-frequency mapping. Link: [RNR-Map Construction](16526-rnr-map-construction.md).

### [Hierarchical Submap Alignment](21123-hierarchical-submap-alignment.md)
Hierarchical Submap Alignment (HIGS) is a global alignment and fusion method that eliminates estimation drift in locally optimized submaps to achieve globally consistent neural fields. It sets itself apart from sibling methods like iMAP and RNR-Map Construction by using a hierarchical feature grid to progressively align submaps from coarse to fine levels, making it robust to severe initial misalignments where SDF-only methods fail. Link: [Hierarchical Submap Alignment](21123-hierarchical-submap-alignment.md).

### [Neural Implicit Representation](22462-neural-implicit-representation.md)
Neural Implicit Representation constructs a continuous 3D scene model using a neural network that maps spatial coordinates (and optionally view directions) to scene properties such as color, density, or signed distance [G]. It solves the problem of representing complex geometry and appearance from sparse 2D observations by enabling differentiable rendering, which allows for high-quality novel view synthesis and simultaneous localization and mapping (SLAM) [G]. It differs from explicit voxel or mesh representations by providing a memory-efficient, resolution-independent continuous function, and from traditional ray-marching NeRFs by encompassing explicit variants like 3D Gaussian Splatting that replace neural inference with differentiable rasterization for real-time performance [12096-neural-radiance-field-nerf-representation.md]. Link: [Neural Implicit Representation](22462-neural-implicit-representation.md).

### Combined ORB-SLAM + 3DGS
Combines an existing frame-based tracking system (ORB-SLAM) with 3DGS mapping. ORB-SLAM recovers poses, and 3DGS is trained with poses and sensor depth of keyframes, equivalent to offline splatting [S2, unofficial]. On EuRoC Machine Hall (Stereo Depth), ATE RMSE (m): ORB-SLAM3 0.052, Ours 3.190. Point-SLAM fails on all sequences [S2, unofficial]. ORB-SLAM achieves best ATE, but combined approach shows no significant difference in rendering metrics compared to unified 3DGS SLAM. Unified approach is preferred for exploring 3DGS throughout the entire algorithm [S2, unofficial].

### MNE-SLAM
The first fully distributed multi-agent neural SLAM framework enabling accurate collaborative mapping and robust camera tracking without centralized training or raw data exchange [S3]. Uses a triplane+MLP hybrid neural field representation as a mapping module. Introduces an intra-to-inter loop closure strategy to reduce pose drift and align submaps across agents through peer-to-peer feature sharing and global consistency loss [S3].

### HERO-SLAM
A SLAM method employing a novel multiscale patch-based loss that aligns feature points, maps, and RGB-D pixels through warpings [S3]. Uses an INGP-like multiresolution hybrid feature grid+MLP representation for neural SDF learning [S3].

### Active 3D Reconstruction Algorithm
Initialization: Initialize 3D bounding box, uniformly sample goal-state candidates $S_g$ from view space, initialize DVGO coarse model $M(c)$ and agent state $s_0$, append initial image to database $\{I\}$. Global Policy: Select next-best-view $s^*_g$ from goal candidates $S_g$ using criterion: $s^*_g = \arg\min_{s_g \in S_g} (\lambda_{cp} l_{cp}(x_{s_g}) - \lambda_{ig} E_s(s_g))$, where $x_{s_g}$ is 3D location of $s_g$. Local Policy: Execute planning optimization to obtain optimized trajectory $S^*$ and local next-best view $s^*$. Action: Move agent to $s^*$. Observation: Obtain new image observation $I_t$. Update Database: Add new observation to database $\{I\}_{i=0}^{t+1}$. Mapping Optimization: Optimize DVGO model $M_t$ to $M_{t+1}$ by sampling pixels from database, including synchronizing entropy volume $V(E,c)$. Stop Check: Stop if (1) change in entropy volume is below threshold, or (2) maximum information gain of feasible goal candidates is below threshold. Fine Stage: After exploration, initialize DVGO fine model $M(f)$ with trained coarse model $M_T(c)$. Perform stochastic training by sampling pixels from database $\{I\}_{i=0}^T$ for $N$ iterations, optimizing every $m$ iterations [S4, unofficial].

### Lightness-Decoupled Camera Tracking
A camera tracking method that decouples lightness from the image to handle lighting changes, by converting images to LAB space and discarding the L (lightness) channel during comparison [S5]. 1. Parameterize camera pose as $T = (t, q)$ with 3D translation $t$ and rotation quaternion $q$. 2. Initialize camera pose assuming constant camera velocity. 3. Convert input image $C$ and rendered image $\hat{C}$ to LAB space using $\rho$. 4. Discard the L channel. 5. Minimize $L_{tracking}$ using color (A/B channels) and depth differences. Formula: $L_{tracking} = \lambda_{color} |\rho(\hat{C}) - \rho(C)| + \lambda_{depth} |\hat{D} - D|$, where $\rho$ is the operation of converting the image from RGB to LAB space, $C$ is the input image, $\hat{C}$ is the rendered image, $D$ is the input depth, and $\hat{D}$ is the rendered depth. Parameter: $\lambda_{color} = 0.5$, weight for the color term in the tracking loss. $\lambda_{depth} = 1.0$, weight for the depth term in the tracking loss [S5].

### Active Mapping with 3D Gaussian Splatting
Reconstruct environment using 3D Gaussians (e.g., via SplaTAM). Propose path candidates using frontier-based exploration. Sample cameras along the path concerning the mobility of the agent. Compute EIG for each path and choose the one with the highest EIG to continue exploration. Formula: $P_j = \arg \max_{P_j} \text{tr} ( \sum_{x_{acq_i} \in P_j} H''[y_{i\_acq}|x_{acq_i}, w^*] ) H''[w^*|D_{train}]^{-1}$ [S6].

### Joint Mapping and Pose Update
A mapping subroutine that fuses tracked RGB-D frames into the existing scene map by jointly optimizing scene geometry, camera poses, and feature embeddings using a sliding window of keyframes [S7]. Randomly select $N_{kf}$ keyframes for each frame to form an optimization window. For each frame in the optimization window, randomly sample $N_m$ rays and transform them into the world coordinate system with estimated frame poses. Sample points within sparse voxels, render pixels, and calculate loss functions using the method from Section 4.1. Parameter: $N_{kf}$: Number of keyframes randomly selected for the optimization window. $N_m$: Number of rays randomly sampled for each frame in the optimization window [S7].

### Salient 3D Landmark Selection
A greedy search algorithm to select N effective and non-redundant 3D landmarks from Gaussian primitives to maximize overall saliency score and ensure even scene coverage for visual localization [S8]. Initialize selected set S as empty. Select the primitive with the highest saliency score H(p) as the initial landmark and add to S. Search for the primitive with the highest saliency score that is located at a distance greater than the current search radius from any landmark already in S. If a suitable primitive is found, add it to S. If no suitable primitive is found, reduce the search radius and repeat the search. Continue the process until the size of the selected set S reaches the target number N, then stop. Parameter: N: The target number of selected 3D landmarks. tr: Distance error threshold parameter used in the Generalizability term calculation [S8].

### Multi-process Tracking and Mapping Architecture
A parallel execution model that separates camera pose tracking and map optimization into independent processes to minimize resource contention [S7]. Create a local copy of shared resources (voxels, features, implicit decoder) for the tracking process each time the map is updated. Execute tracking and mapping concurrently, relying on the local copies to avoid locks. Pitfall: Shared resource access latency can degrade performance; lock-free structures are recommended but not implemented in this work [S7].

### Gaussian SLAM Map Refinement
A refinement procedure for a global Gaussian Splatting map using a merged point cloud and training keyframes, optimizing color, depth, and scaling regularization losses [S9, unofficial]. Initialize GaussianModel with SH degree 3, add points from the merged point cloud, and setup optimization parameters. Iterate for max_iterations: retrieve next training frame, extract ground truth color/depth and render settings. Render the Gaussian model using the render settings to get rendered color and depth. Compute isotropic scaling regularization loss. Create a depth mask for valid pixels (depth > 0). Compute color loss as weighted sum of L1 loss on valid pixels and SSIM loss on all pixels. Compute depth loss as L1 loss between rendered and ground truth depth on valid pixels. Sum losses and perform backward pass. Every 500 iterations, prune points with opacity less than 0.005. Step the optimizer and zero gradients [S9, unofficial].

### Local Submap Pose Optimization
Use color ICP as initial odometry. Process a sliding window of 10 frames with a stride of 10. Disable pose regularization in (26). Introduce pose as an optimizable variable. Use cost functions for SDF and CLIP from Section 4.1. Optimize jointly with SDF-only or SDF+CLIP supervision. ScanNet scene 0000: Color ICP + Mapping Tran err = 40.86cm, Rot err = 10.17deg, C-l1 = 15.04cm. Color ICP + SLAM(SDF) Tran err = 17.33cm, Rot err = 4.16deg, C-l1 = 11.77cm. Color ICP + SLAM(SDF+CLIP) Tran err = 20.11cm, Rot err = 10.17deg, C-l1 = 11.72cm [S10, unofficial].

## Operating characteristics
Time and memory complexity depend heavily on the representation [G]. Explicit Gaussian SLAM methods (e.g., SplaTAM) offer real-time tracking and mapping on modern GPUs, with memory usage scaling linearly with the number of Gaussians [G]. Implicit methods (e.g., iMAP, Vox-Fusion) are generally slower due to the cost of neural network inference and volume rendering, but can be more memory-efficient for large scenes if sparse voxel structures are used [S7]. Unified approaches (tracking and mapping in one loop) are more robust to drift but computationally heavier than hybrid approaches (e.g., ORB-SLAM + 3DGS) [G]. Hybrid approaches achieve lower ATE (e.g., 0.052m vs 3.190m on EuRoC) but may sacrifice rendering quality or real-time capability [S2, unofficial]. Active mapping adds computational overhead for path planning and EIG computation but reduces the number of frames needed for high-quality reconstruction [S6].

## Background
SLAM with neural representations originated with NeRF-based methods like iMAP [S1][S2, unofficial], which jointly optimized poses and implicit fields. The advent of 3D Gaussian Splatting [12096-neural-radiance-field-nerf-representation.md] enabled real-time differentiable rendering, leading to Gaussian SLAM methods like SplaTAM and GS-SLAM. These methods leverage the efficiency of rasterization to achieve faster tracking and mapping compared to volume-rendering NeRFs [G]. Recent developments include hybrid representations (e.g., CP-SLAM, MNE-SLAM) that combine the benefits of explicit and implicit fields, and semantic-aware mapping to handle dynamic scenes [S3].

## Sources
[S1] Generalized TensoRF: Efficient Multi-Scene Radiance Fields and View-Consistent 3D Editing, https://doi.org/10.1145/3722564.3728385, fetched 2026-10-29
[S2] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
[S5] High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization, https://core.ac.uk/download/685139838.pdf, fetched 2026-10-31
[S6] FisherRF: Active View Selection and Mapping with Radiance Fields Using Fisher Information, https://doi.org/10.1007/978-3-031-72624-8_24, fetched 2026-10-31
[S7] Vox-Fusion: Dense Tracking and Mapping with Voxel-based Neural Implicit Representation, https://doi.org/10.1109/ismar55827.2022.00066, fetched 2026-10-26
[S8] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
[S9] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S10] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
