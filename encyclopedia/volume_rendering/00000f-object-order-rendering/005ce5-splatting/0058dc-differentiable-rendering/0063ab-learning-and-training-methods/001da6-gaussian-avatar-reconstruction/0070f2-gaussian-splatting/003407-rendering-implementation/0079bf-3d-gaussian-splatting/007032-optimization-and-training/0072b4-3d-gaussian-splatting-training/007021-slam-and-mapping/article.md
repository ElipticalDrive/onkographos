# SLAM and Mapping

Also called: Gaussian SLAM, Neural SLAM, Active Mapping with 3DGS

## Overview
SLAM and Mapping in the context of 3D Gaussian Splatting (3DGS) refers to the simultaneous estimation of camera poses and the construction of a 3D scene representation using Gaussian primitives or neural fields [G]. It solves the problem of building a consistent, high-fidelity map from a stream of uncalibrated or partially calibrated RGB-D or stereo images while tracking the camera trajectory in real-time or near-real-time [G]. Unlike offline reconstruction methods that assume known poses, SLAM methods jointly optimize camera poses and scene parameters (Gaussian attributes or neural field weights) to correct drift and fill in missing geometry [G]. It sets itself apart from standard [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by integrating pose estimation into the optimization loop, often using sliding windows or keyframe management to maintain consistency, and differs from [Neural Implicit Representation](22462-neural-implicit-representation.md) by leveraging explicit Gaussian primitives for faster rendering and densification, though some variants use hybrid neural fields [G].

## How it works
The core challenge is the coupling between pose uncertainty and map quality [G]. Standard 3DGS assumes fixed camera poses; SLAM methods must estimate poses $T = (t, q)$ (translation $t$ and rotation quaternion $q$) alongside Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients) [G].

### Inputs and Outputs
- **Inputs:** Sequence of RGB images $C_t$, depth maps $D_t$ (optional but common), and initial pose estimates (e.g., from IMU or feature-based odometry) [G].
- **Outputs:** Optimized camera trajectory $\{T_t\}$, 3D Gaussian map $\mathcal{G}$, and rendered novel views [G].

### Data Structures
1.  **Gaussian Model:** A list of $N$ Gaussians. Each Gaussian $i$ has: Position $\mu_i \in \mathbb{R}^3$, Rotation $R_i \in SO(3)$ (or quaternion $q_i \in \mathbb{R}^4$), Scale $s_i \in \mathbb{R}^3$, Opacity $\alpha_i \in [0, 1]$, and Spherical Harmonics coefficients $c_{i,lm}$ [G].
2.  **Pose Buffer:** A queue or list of recent camera poses $T_t$ [G].
3.  **Keyframe Management:** A subset of frames selected for optimization to reduce computational load [G].
4.  **Voxel/Octree Structure:** (Optional, e.g., in Vox-Fusion) Used for efficient ray-sampling and sparse voxel allocation [S7].

### Numbered Steps
1.  **Initialization:** Initialize the Gaussian model from a sparse point cloud (e.g., from Structure-from-Motion or sensor depth) [S9, unofficial]. Initialize camera poses $T_0$ (often identity or from odometry) [G].
2.  **Tracking (Pose Estimation):** For each new frame $t$, initialize the pose $T_t$ using constant velocity assumption or previous pose [S5]. Render the current frame using the current Gaussian model and estimated pose $T_t$ [G]. Compute a tracking loss $L_{tracking}$ between the rendered image $\hat{C}_t$ and ground truth $C_t$, and rendered depth $\hat{D}_t$ and ground truth $D_t$ [S5]. Optimize $T_t$ (and optionally local Gaussian parameters) to minimize $L_{tracking}$ [S5].
3.  **Mapping (Map Update):** Select a sliding window of keyframes $\{T_{kf}\}$ including the current frame [S7]. Randomly sample rays from these keyframes [S7]. Render the rays and compute the mapping loss $L_{mapping}$ (e.g., L1 color loss, SSIM, depth loss) [S9, unofficial]. Perform a backward pass to update Gaussian parameters and keyframe poses [S9, unofficial].
4.  **Densification/Refinement:** Apply densification strategies (splitting/cloning Gaussians) based on gradient magnitudes or depth uncertainty to improve resolution in under-reconstructed areas [S9, unofficial]. Prune Gaussians with low opacity [S9, unofficial].
5.  **Loop Closure/Global Optimization (Optional):** Detect loop closures using feature matching or semantic similarity [S3]. Optimize the global pose graph to correct drift [S3][S10, unofficial].

### Formulas
-   **Tracking Loss (Lightness-Decoupled):**
    $$ L_{tracking} = \lambda_{color} |\rho(\hat{C}) - \rho(C)| + \lambda_{depth} |\hat{D} - D| $$
    where $\rho$ converts RGB to LAB space, discarding the L (lightness) channel to handle lighting changes, $\lambda_{color} = 0.5$, $\lambda_{depth} = 1.0$ [S5].
-   **Active Mapping EIG Criterion:**
    $$ P_j^* = \arg \max_{P_j} \text{tr} \left( \sum_{x_{acq_i} \in P_j} H''[y_{i\_acq}|x_{acq_i}, w^*] H''[w^*|D_{train}]^{-1} \right) $$
    where $P_j$ is a path candidate, $H''$ is the Hessian of the loss, used to select the most informative next view [S6].
-   **Saliency Score for Landmark Selection:**
    $$ H(p) = \text{Sig}(p) \cdot \text{Gen}(p) \cdot \text{Geo}(p) $$
    where $\text{Sig}$ is visibility, $\text{Gen}$ is generalizability (based on distance error threshold $tr$), and $\text{Geo}$ is geometric consistency [S8].

### Parameters
-   $\lambda_{color}, \lambda_{depth}$: Weights for tracking loss [S5].
-   $N_{kf}$: Number of keyframes in the optimization window [S7].
-   $N_m$: Number of rays sampled per frame [S7].
-   $N$: Target number of 3D landmarks [S8].
-   Opacity threshold for pruning: 0.005 [S9, unofficial].

### Edge Cases and Pitfalls
-   **Lighting Changes:** Standard RGB losses fail under illumination changes. Decoupling lightness (LAB space) or using semantic features helps [S5].
-   **Drift:** Without loop closure or global optimization, pose errors accumulate. Hybrid methods use pose graphs [S3][S10, unofficial].
-   **Resource Contention:** Parallel tracking and mapping can cause lock contention. Using local copies of resources (voxels, features) reduces this but increases memory usage [S7].
-   **Degenerate Input:** Lack of texture or repetitive patterns causes tracking failure. Semantic correspondence or depth priors can mitigate this [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def slam_loop(frames, initial_point_cloud):
    # Initialize Gaussian Model from point cloud
    gaussians = [Gaussian(position=p.xyz, rotation=quat_identity(), scale=vec3(1.0), opacity=0.5, sh_coeffs=vec3(0)) for p in initial_point_cloud]
    poses = {0: SE3_translation_rotation(vec3(0), quat_identity())}
    
    for t in range(1, len(frames)):
        frame = frames[t]
        
        # 1. Tracking
        # Initialize pose with constant velocity assumption
        if t > 1:
            delta_T = poses[t-1] @ inv(poses[t-2])
            pose_t = poses[t-1] @ delta_T
        else:
            pose_t = poses[t-1]
        
        # Render current frame using 3DGS rasterization
        rendered_color, rendered_depth = render_3dgs(gaussians, pose_t, frame.camera_intrinsics)
        
        # Compute tracking loss (lightness-decoupled)
        color_term = 0.5 * l1_loss(rendered_color[:, 1:], frame.color[:, 1:]) # LAB A/B channels
        depth_term = 1.0 * l1_loss(rendered_depth, frame.depth)
        loss = color_term + depth_term
        
        # Optimize pose using gradient descent
        pose_t = pose_t - 0.01 * autograd(loss, pose_t)
        poses[t] = pose_t
        
        # 2. Mapping (Sliding Window)
        keyframes = list(poses.values())[-10:]
        
        for kf in keyframes:
            rays = [unproject_ray(kf.intrinsics, random_pixel()) for _ in range(1000)]
            rendered_kf = render_3dgs(gaussians, kf.pose, kf.intrinsics)
            loss_map = l1_loss(rendered_kf.color, kf.gt_color) + ssim_loss(rendered_kf.color, kf.gt_color) + l1_loss(rendered_kf.depth, kf.gt_depth)
            
            # Backward pass to update Gaussians and kf poses
            loss_map.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        # 3. Densification/Pruning
        gradients = autograd(loss_map, gaussians)
        densify_gaussians(gaussians, gradients)
        prune_gaussians(gaussians, opacity_threshold=0.005)
        
        # 4. Loop Closure (Optional)
        if t > 100 and distance(poses[0].translation, poses[t].translation) < threshold:
            optimize_pose_graph(poses)
```

## Subtopics

### [CG-SLAM](9196-cg-slam.md)
Integrates uncertainty maps from rendered depth to weight optimization, addressing reconstruction quality issues in standard 3DGS SLAM.

### [CP-SLAM](11948-cp-slam.md)
A neural point-based hybrid system for multi-agent cooperative SLAM with loop closure, using learnable neural features per point.

### [iMAP](11979-imap.md)
The first NeRF-based dense online SLAM, using an iterative two-step approach (fast tracking, slow mapping) with a single MLP for the map.

### [Semantic-aware mapping](12053-semantic-aware-mapping.md)
Uses 2D semantic labels to constrain 3D structure, distinguishing static/dynamic elements and guiding Gaussian splitting.

### [RNR-Map Construction](16526-rnr-map-construction.md)
Embeds RGB-D data into a 2D grid map using a pretrained encoder, bypassing differentiable rendering for high-frequency mapping.

### [Hierarchical Submap Alignment](21123-hierarchical-submap-alignment.md)
Aligns locally optimized submaps hierarchically to eliminate drift, robust to severe misalignments.

### [Neural Implicit Representation](22462-neural-implicit-representation.md)
Uses neural networks (MLPs) to map coordinates to scene properties, offering infinite resolution but higher computational cost than explicit Gaussians.

### Combined ORB-SLAM + 3DGS
Combines ORB-SLAM for pose recovery with 3DGS for mapping, treating it as offline splatting. While ORB-SLAM achieves better ATE (e.g., 0.052m vs 3.190m on EuRoC), rendering metrics are comparable. Preferred for exploring 3DGS throughout the algorithm [S2, unofficial].

### MNE-SLAM
A fully distributed multi-agent neural SLAM framework using a triplane+MLP hybrid neural field. It uses an intra-to-inter loop closure strategy for peer-to-peer feature sharing and global consistency loss [S3].

### HERO-SLAM
Employs a multiscale patch-based loss and an INGP-like multiresolution hybrid feature grid+MLP for neural SDF learning, aligning feature points and RGB-D pixels through warpings [S3].

### Active 3D Reconstruction Algorithm
Uses a global policy to select next-best-view based on density and information gain, and a local policy for trajectory planning. It optimizes a DVGO model and stops when entropy volume change or information gain falls below thresholds [S4, unofficial].

### Lightness-Decoupled Camera Tracking
Decouples lightness by converting images to LAB space and discarding the L channel during tracking loss computation, handling lighting changes effectively [S5].

### Active Mapping with 3D Gaussian Splatting
Extends passive mapping (e.g., SplaTAM) with frontier-based exploration and Expected Information Gain (EIG) to select the most informative path for exploration [S6].

### Joint Mapping and Pose Update
Fuses tracked RGB-D frames into the map using a sliding window of keyframes, jointly optimizing scene geometry and camera poses to prevent network forgetting [S7].

### Salient 3D Landmark Selection
A greedy search algorithm to select N non-redundant 3D landmarks from Gaussian primitives based on saliency scores (visibility, generalizability, geometric consistency) for visual localization [S8].

### Multi-process Tracking and Mapping Architecture
Separates tracking and mapping into independent processes with local copies of shared resources (voxels, features) to minimize contention, though lock-free structures are recommended [S7].

### Gaussian SLAM Map Refinement
Refines a global map using a merged point cloud and training keyframes, optimizing color, depth, and scaling regularization losses, with periodic pruning of low-opacity points [S9, unofficial].

### Local Submap Pose Optimization
Optimizes a sliding window of 10 frames with stride 10, disabling pose regularization and introducing pose as an optimizable variable, using SDF and CLIP features for supervision [S10, unofficial].

## Operating characteristics
-   **Time Complexity:** Depends on the number of Gaussians $N$ and keyframes $K$. Tracking is $O(N)$ per pixel, mapping is $O(K \cdot N)$ per iteration. Active mapping adds path planning complexity [G].
-   **Memory Complexity:** $O(N)$ for Gaussian storage. Hybrid methods (NeRF+GS) may require additional memory for neural field weights [G].
-   **Performance:** Real-time tracking is achievable with optimized kernels (e.g., Metal/CUDA). Mapping is slower, often requiring multiple iterations per frame [G].
-   **Strengths:** High-fidelity rendering, explicit geometry, real-time capability [G].
-   **Limitations:** Drift without loop closure, sensitivity to lighting, high memory usage for large scenes [G].
-   **When to Use:** Real-time AR/VR, robotics navigation, dynamic scene reconstruction [G].
-   **When Not to Use:** Offline high-precision mapping where drift is unacceptable without global optimization, or extremely large-scale outdoor scenes with limited compute [G].

## Background
SLAM with 3DGS emerged as a natural extension of the original 3DGS paper [S2, unofficial], which assumed known poses. Early works like SplaTAM [S2, unofficial] and GS-SLAM [S5] demonstrated that Gaussians could be optimized jointly with poses. Subsequent works introduced loop closure [S3], semantic correspondence [S1], and active mapping [S4, unofficial][S6] to address the limitations of passive SLAM. The field is rapidly evolving, with a trend towards hybrid representations (NeRF+GS) and distributed multi-agent systems [S3].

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
