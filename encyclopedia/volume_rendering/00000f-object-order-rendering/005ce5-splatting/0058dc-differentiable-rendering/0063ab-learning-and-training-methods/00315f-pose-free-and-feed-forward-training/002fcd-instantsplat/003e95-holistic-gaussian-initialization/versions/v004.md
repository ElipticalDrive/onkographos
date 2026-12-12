# Holistic Gaussian Initialization

Also called: HGI

## Overview
Holistic Gaussian Initialization (HGI) is a method that uses dense stereo or monocular depth priors to initialize both the 3D Gaussian geometry and camera poses, followed by Gaussian Bundle Adjustment to jointly optimize them [S1]. It replaces the time-consuming and sparse Structure-from-Motion (SfM) pipeline (e.g., COLMAP) used in standard 3DGS, generating dense and accurate initialized points within seconds [S2, unofficial]. This approach is particularly effective for endoscopic scenes and sparse-view inputs where traditional SfM fails due to limited viewpoints, sparse textures, and dynamic lighting [S2, unofficial][S4].

## How it works
**Inputs:**
- Input images: Binocular sequence $\{I^l_i, I^r_i\}_{i=1}^T$ or Monocular sequence $\{I_i\}_{i=1}^T$, where $T$ is the number of frames [S2, unofficial].
- Camera parameters: Known intrinsics $\mathbf{K}$ and extrinsics $\mathbf{T}_i$ (for binocular) or real poses (for monocular) [S2, unofficial][S4].
- Masks: Binary masks $\mathbf{M}_i$ to filter out occluding objects (e.g., surgical tools) [S2, unofficial][S4].
- Depth models: Pre-trained stereo depth estimator [S2, unofficial] or monocular depth estimator [S2, unofficial].

**Outputs:**
- A set of 3D Gaussians $G$ with positions, scales, rotations, opacities, and colors [S1, S4].
- Optimized camera poses $\{T_i\}$ (if performing joint optimization) [S1].

**Data Structures:**
- **Gaussian Set $G$**: Each Gaussian $j$ is defined by position $\mu_j$, scale $s_j$, rotation $q_j$ (quaternion), opacity $\alpha_j$, and color $c_j$ [S1, S4].
- **Point Cloud $P$**: A collection of 3D points derived from back-projected depth maps [S2, unofficial].

**Steps:**

1. **Depth Estimation:**
   - For **binocular input**: Use a stereo depth estimation model to predict metric depth maps $\{D_i\}_{i=1}^T$ for the left views [S2, unofficial].
   - For **monocular input**: Use a monocular depth estimation model to predict relative depth maps $\{D_i\}_{i=1}^T$ [S2, unofficial].

2. **Point Cloud Generation (Re-projection):**
   - Re-project pixels from the input images into world coordinates using the predicted depth maps and camera parameters [S2, unofficial].
   - For binocular input, the partial point cloud $P_i$ for frame $i$ is calculated as [S2, unofficial]:
     $$
     \mathbf{P}_i = \mathbf{K}^{-1}\mathbf{T}_i\mathbf{D}_i(\mathbf{I}_i \odot \mathbf{M}_i)
     $$
     where $\odot$ is element-wise product, $\mathbf{M}_i$ is the binary mask filtering out tools, $\mathbf{K}$ is the intrinsic matrix, and $\mathbf{T}_i$ is the extrinsic matrix [S2, unofficial].
   - For monocular input, the same re-projection formula is applied, but $\mathbf{D}_i$ contains relative depth [S2, unofficial].

3. **Point Cloud Combination (Holistic Aggregation):**
   - Combine partial point clouds from all frames into a holistic initialized point cloud [S2, unofficial].
   - For binocular input, combine $P_i$ across all $i$ [S2, unofficial].
   - For monocular input, similar combination is used [S2, unofficial].
   - *Refinement for Monocular/Endoscopic:* To address missing tissue due to occlusion, identify tissue pixels visible in frame $i+1$ but occluded in previous frames $i$ using masks [S4]. Add these collected pixels to the frame 0 data to obtain refined image $I^*$, depth $D^*$, and mask $M^*$ [S4]. The refined point cloud $P^*$ is obtained by projecting these refined inputs [S4]:
     $$
     P^* = \{ D^* \mathbf{K}_e^{-1} \mathbf{K}_i^{-1} (I^* \odot (1 - M^*)) \}, \quad M^* = \bigcup_{i=0}^{T} M_i
     $$
     where $\mathbf{K}_i$ and $\mathbf{K}_e$ are intrinsic and extrinsic matrices [S4].

4. **Gaussian Parameter Initialization:**
   - Initialize Gaussian positions $\mu_j$ from the points in $P$ or $P^*$ [S2, unofficial][S4].
   - Initialize colors $c_j$ from the corresponding image pixels [S4].
   - Initialize scales $s_j$, rotations $q_j$, and opacities $\alpha_j$ using standard 3DGS defaults [G].
   - *Optional Normal Alignment:* If sensor depth or normal priors are available, estimate normal directions from the initial point cloud using a normal estimation method [61] (e.g., Omnidata) [S3]. Align Gaussian orientations $q$ with these normals [S3]. Set one scaling axis smaller than the others to enforce disc-like surfels [S3].

5. **Joint Optimization (Gaussian Bundle Adjustment):**
   - Optimize the Gaussian parameters $G$ and camera poses $\{T_i\}$ jointly by minimizing the photometric loss:
     $$
     \min_{G, \{T_i\}} \sum_i L_{\text{photo}}(I_i, \hat{I}_i(G, T_i))
     $$
     where $\hat{I}_i$ is the rendered image [S1].
   - For monocular input, the scale ambiguity of relative depth is compensated by explicit geometric constraints from real poses and rendered images during this optimization [S2, unofficial].

**Parameters:**
- **Number of Initialization Points:** Typically 1M back-projected points from training dataset sensor depths [S3].
- **Regularization Weights:** If using normal/depth regularization, typical weights are $\lambda_d = 0.2, \lambda_n = 0.1, \lambda_s = 0.1$ [S3].

**Edge Cases and Pitfalls:**
- **Scale Ambiguity:** Monocular depth maps lose scale information [S2, unofficial]. This is handled during optimization by leveraging real poses and photometric constraints [S2, unofficial].
- **Occlusion:** Standard SfM fails in endoscopic videos due to limited viewpoints and dynamic lighting [S4]. HGI addresses this by aggregating pixels visible across frames but occluded in others [S4].
- **Tool Occlusion:** Masks must accurately filter out surgical tools to prevent erroneous point cloud generation [S2, unofficial].

## Subtopics

### Gaussian Initialization with Sensor Depth
A variant that initializes the Gaussian scene using back-projected sensor depth readings for dense initialization, rather than sparse SfM points [S3]. It estimates normal directions from the initial point cloud and aligns Gaussian orientations with these normals, setting one scaling axis smaller to enforce surfel-like shapes [S3]. It typically uses 1M back-projected points from training dataset sensor depths [S3].

### Gaussian Initialization using Depth and Mask
An initialization scheme (GIDM) using depth maps and tool masks to create a refined point cloud for 3D Gaussians, addressing the difficulty of obtaining accurate SfM point clouds in endoscopic videos [S4]. It projects tissue pixels from frame 0 into 3D space and adds pixels visible in later frames but occluded in earlier ones to refine the point cloud [S4]. This avoids the failure of standard SfM in endoscopic videos due to limited viewpoints, sparse textures, and dynamic lighting [S4].

## Operating characteristics
- **Time Complexity:** Initialization is significantly faster than SfM, taking seconds per scene compared to minutes [S2, unofficial].
- **Memory Complexity:** Generates dense point clouds, which may increase initial memory footprint compared to sparse SfM, but reduces the need for extensive subsequent optimization [S2, unofficial].
- **Performance:** On T&T Horse with 3 views, InstantSplat (using HGI) achieves PSNR 23.30, SSIM 0.823, LPIPS 0.125, with a runtime of 16.01 s for initialization and 35.02 s for optimization [S1].
- **Strengths:** Works for both binocular and monocular inputs; robust to sparse textures and dynamic lighting in endoscopic scenes; dense initialization improves reconstruction quality in occluded areas [S2, unofficial][S4].
- **Limitations:** Relies on the accuracy of depth estimation models; monocular input requires careful handling of scale ambiguity during optimization [S2, unofficial].

## Background
Holistic Gaussian Initialization was introduced as part of the InstantSplat framework [S1] and EndoGaussian [S2, unofficial] to address the limitations of traditional SfM-based initialization in 3D Gaussian Splatting. Standard SfM pipelines are time-consuming and produce sparse points, leading to longer optimization times and poor reconstruction in textureless or occluded regions [S2, unofficial]. HGI leverages dense depth priors from stereo or monocular depth estimation models to provide a dense and accurate initialization, enabling pose-free and feed-forward training [S1][S2, unofficial]. It is particularly relevant for medical imaging and endoscopic scene reconstruction where traditional multi-view matching is challenging [S2, unofficial][S4].

## Sources
[S1] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S2] EndoGaussian: Real-time Gaussian Splatting for Dynamic Endoscopic Scene Reconstruction, https://huggingface.co/papers/2401.12561, fetched 2026-10-30 (unofficial)
[S3] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S4] SurgicalGaussian: Deformable 3D Gaussians for High-Fidelity Surgical Scene Reconstruction, https://doi.org/10.1007/978-3-031-72089-5_58, fetched 2026-10-26
