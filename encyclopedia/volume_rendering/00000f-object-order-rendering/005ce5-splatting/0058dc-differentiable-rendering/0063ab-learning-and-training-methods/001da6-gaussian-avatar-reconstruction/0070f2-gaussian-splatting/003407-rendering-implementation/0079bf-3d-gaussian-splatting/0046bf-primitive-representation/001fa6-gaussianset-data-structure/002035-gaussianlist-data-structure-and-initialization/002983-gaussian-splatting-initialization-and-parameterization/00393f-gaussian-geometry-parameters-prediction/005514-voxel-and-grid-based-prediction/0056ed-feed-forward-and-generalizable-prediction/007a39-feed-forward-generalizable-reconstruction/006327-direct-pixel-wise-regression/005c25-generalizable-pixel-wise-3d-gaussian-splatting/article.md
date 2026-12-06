# Generalizable Pixel-Wise 3D Gaussian Splatting

Also called: G-3DG, Generalizable 3D Gaussian Splatting, Generalizable 3D-Gaussians

## Overview
Generalizable Pixel-Wise 3D Gaussian Splatting (GPS-Gaussian) is a feed-forward method for real-time novel view synthesis of humans from sparse camera views [S1]. It predicts pixel-wise Gaussian parameter maps (position, color, rotation, scaling, opacity) for selected source views, unprojects them to 3D, aggregates them, and renders the target view using differentiable Gaussian splatting [S1]. Unlike original 3D Gaussian Splatting which requires per-subject optimization, or implicit methods like ENeRF that recompute modules per target view, GPS-Gaussian eliminates fine-tuning by regressing parameters directly from source images [S1]. It differs from sibling methods [FineSplat](15257-finesplat.md) and [SparSplat](15813-sparsplat.md) by defining Gaussian parameters on 2D image planes of source views rather than unstructured point clouds or sparse grids, enabling efficient 2D convolution networks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ source RGB images $\{I_n\}_{n=1}^N$ with known camera poses $\{C_n\}_{n=1}^N$ and a target novel view camera pose $C_{tar}$ [S1].
*   **Output:** Rendered image $I_{tar}$ at the target viewpoint [S1].

**Data Structures:**
*   **Feature Maps:** $f^s \in \mathbb{R}^{H/2 \times W/2 \times D_s}$ for scale $s=1,2,3$ [S1].
*   **Correlation Volume:** $C \in \mathbb{R}^{H/2 \times W/2 \times W/2}$ [S1].
*   **Gaussian Parameter Maps:** Defined on the image plane for each foreground pixel $x$:
    *   Position Map $M_p(x)$
    *   Color Map $M_c(x)$
    *   Rotation Map $M_r(x)$
    *   Scaling Map $M_s(x)$
    *   Opacity Map $M_\alpha(x)$
*   **3D Gaussians:** Set $\mathbb{G} = \{g_k\}_k$ where $g_k = (\mu_k, \Sigma_k, \alpha_k, S_k)$ [S2].

**Parameters:**
*   $S=3$: Number of feature scales [S1].
*   $\beta=0.8$: Weight for L1 loss [S1].
*   $\gamma=0.2$: Weight for SSIM loss [S1].
*   $\mu=0.9$: Exponential decay weight for depth supervision [S1].
*   Initial Learning Rate: $2 \times 10^{-4}$ [S1].
*   Batch Size: 2 [S1].
*   Input Resolution: $1024 \times 1024$ [S1].

**Steps:**

1.  **View Selection:**
    Compute view vectors $V_n = C_n - O$ and $V_{tar} = C_{tar} - O$, where $O$ is the scene center [S1]. Calculate dot products between all $V_n$ and $V_{tar}$ [S1]. Select the two nearest views $I_l$ and $I_r$ as the working set [S1].

2.  **Feature Extraction:**
    Feed rectified source images $I_l, I_r$ into a shared image encoder $E_{img}$ [S1]. The encoder uses residual blocks and downsampling layers [S1]. The first convolution kernel is $5 \times 5$ (changed from $7 \times 7$ in RAFT-Stereo), and batch normalization is replaced with group normalization [S1]. Extract dense feature maps $f^s \in \mathbb{R}^{H/2 \times W/2 \times D_s}$ for $s=1, 2, 3$ at resolutions $1/2, 1/4, 1/8$ of input, with channels $32, 48, 96$ respectively [S1].
    $$ \langle \{f^s_l\}_{s=1}^S, \{f^s_r\}_{s=1}^S \rangle = E_{img}(I_l, I_r) \quad (5) $$

3.  **Cost Volume Construction:**
    Compute a 3D correlation volume $C$ from the finest feature maps $f^1_l, f^1_r$ using matrix multiplication [S1]:
    $$ C(f^1_l, f^1_r), \quad C_{ijk} = \sum_h (f^1_l)_{ijh} \cdot (f^1_r)_{ikh} \quad (6) $$

4.  **Iterative Depth Estimation:**
    Predict a sequence of depth estimations $\{d^t_l\}_{t=1}^T$ and $\{d^t_r\}_{t=1}^T$ by looking up in volume $C$ [S1]. The final outputs $(d^T_l, d^T_r)$ are upsampled to full image resolution via convex upsampling [S1].
    $$ \langle D_l, D_r \rangle = \Phi_{depth}(f^1_l, f^1_r, K_l, K_r) $$
    where $D_l, D_r$ are the final depth maps [S1].

5.  **Position Map Generation:**
    For each foreground pixel $x$, unproject from 2D to 3D using the predicted depth map $D(x)$ and projection matrix $P$ [S1]:
    $$ M_p(x) = \Pi^{-1}_P (x, D(x)) \quad (10) $$

6.  **Color Map Generation:**
    For diffuse human scenes, use the source RGB image directly as the color map [S1]:
    $$ M_c(x) = I(x) \quad (9) $$

7.  **Geometric Feature Fusion:**
    Construct an encoder $E_{depth}$ taking depth map $D$ as input to complement geometric awareness [S1]. Fuse image features from $E_{img}$ and spatial features from $E_{depth}$ using a U-Net like decoder $D_{parm}$ to regress Gaussian features $\Gamma \in \mathbb{R}^{H \times W \times D_G}$ [S1]:
    $$ \Gamma = D_{parm} (E_{img}(I) \oplus E_{depth}(D)) \quad (11) $$
    where $\oplus$ is concatenation at all feature levels [S1].

8.  **Scaling Map Generation:**
    Predict scaling $h_s(\Gamma(x))$ and apply Softplus activation [S1]:
    $$ M_s(x) = \text{Softplus}(h_s(\Gamma(x))) \quad (13) $$

9.  **Opacity Map Generation:**
    Predict opacity $h_\alpha(\Gamma(x))$ and apply Sigmoid activation [S1]:
    $$ M_\alpha(x) = \text{Sigmoid}(h_\alpha(\Gamma(x))) $$

10. **Rotation Map Generation:**
    Predict rotation $h_r(\Gamma(x))$ and apply normalization [S1]:
    $$ M_r(x) = \text{Norm}(h_r(\Gamma(x))) \quad (12) $$

11. **Aggregation and Rendering:**
    Unproject Gaussian parameter maps from both source views $I_l$ and $I_r$ to 3D space [S1]. Aggregate the Gaussians from both views [S1]. Render the target viewpoint using differentiable Gaussian splatting [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gps_gaussian(source_images, camera_poses, target_pose, intrinsics):
    """
    source_images: List of N RGB images [H, W, 3]
    camera_poses: List of N 4x4 camera pose matrices
    target_pose: 4x4 camera pose matrix for the target view
    intrinsics: 3x3 camera intrinsic matrix K
    """
    # 1. View Selection
    scene_center = np.mean(np.array([p[:3, 3] for p in camera_poses]), axis=0)
    view_vectors = [p[:3, 3] - scene_center for p in camera_poses]
    target_vector = target_pose[:3, 3] - scene_center
    
    similarities = [np.dot(v, target_vector) for v in view_vectors]
    idx_l, idx_r = np.argsort(similarities)[-2:]
    I_l, I_r = source_images[idx_l], source_images[idx_r]
    
    # 2. Feature Extraction
    f_l = E_img(I_l) # Returns list of 3 feature maps at scales 1/2, 1/4, 1/8
    f_r = E_img(I_r)
    f1_l, f1_r = f_l[0], f_r[0]
    
    # 3. Cost Volume Construction
    H_f, W_f, C_f = f1_l.shape
    C = np.zeros((H_f, W_f, W_f))
    for i in range(H_f):
        for j in range(W_f):
            for k in range(W_f):
                C[i, j, k] = np.sum(f1_l[i, j, :] * f1_r[i, k, :])
                
    # 4. Iterative Depth Estimation
    d_l = np.ones((H, W))
    d_r = np.ones((H, W))
    for t in range(T):
        # Iterative lookup in correlation volume C
        d_l, d_r = iterative_depth_update(C, d_l, d_r)
    D_l = convex_upsample(d_l)
    D_r = convex_upsample(d_r)
    
    # 5. Position Map Generation
    inv_K = np.linalg.inv(intrinsics)
    M_p_l = np.zeros((H, W, 3))
    M_p_r = np.zeros((H, W, 3))
    for y in range(H):
        for x in range(W):
            uv1 = np.array([x, y, 1.0])
            pos_3d_l = inv_K @ uv1 * D_l[y, x]
            pos_3d_r = inv_K @ uv1 * D_r[y, x]
            M_p_l[y, x] = pos_3d_l
            M_p_r[y, x] = pos_3d_r
            
    # 6. Color Map Generation
    M_c_l, M_c_r = I_l, I_r
    
    # 7. Geometric Feature Fusion
    Gamma_l = D_parm(np.concatenate([f_l[0], E_depth(D_l)], axis=-1))
    Gamma_r = D_parm(np.concatenate([f_r[0], E_depth(D_r)], axis=-1))
    
    # 8. Scaling Map Generation
    M_s_l = np.log1p(np.exp(head_s(Gamma_l)))
    M_s_r = np.log1p(np.exp(head_s(Gamma_r)))
    
    # 9. Opacity Map Generation
    M_alpha_l = 1.0 / (1.0 + np.exp(-head_alpha(Gamma_l)))
    M_alpha_r = 1.0 / (1.0 + np.exp(-head_alpha(Gamma_r)))
    
    # 10. Rotation Map Generation
    M_r_l = head_r(Gamma_l) / np.linalg.norm(head_r(Gamma_l), axis=-1, keepdims=True)
    M_r_r = head_r(Gamma_r) / np.linalg.norm(head_r(Gamma_r), axis=-1, keepdims=True)
    
    # 11. Aggregation and Rendering
    Gaussians_l = [(M_p_l[y,x], M_c_l[y,x], M_r_l[y,x], M_s_l[y,x], M_alpha_l[y,x]) for y in range(H) for x in range(W)]
    Gaussians_r = [(M_p_r[y,x], M_c_r[y,x], M_r_r[y,x], M_s_r[y,x], M_alpha_r[y,x]) for y in range(H) for x in range(W)]
    All_Gaussians = Gaussians_l + Gaussians_r
    
    I_tar = differentiable_splatting(All_Gaussians, target_pose, intrinsics)
    return I_tar
```

**Subtopics:**
*   [FineSplat](15257-finesplat.md): Uses a different approach to handle sparse views, focusing on splatting efficiency.
*   [SparSplat](15813-sparsplat.md): Focuses on sparse representation for generalizable reconstruction.

## Operating characteristics
*   **Time Complexity:** The source view computation (depth estimation and Gaussian parameter map regression) dominates the run-time [S1]. Novel view rendering is extremely fast [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On an RTX 3090 GPU with 10 concurrent novel views, GPS-Gaussian takes 35ms total [S1]. Rendering one novel view takes 0.8ms [S1]. Source view computation takes 14ms [S1].
*   **Scaling:** Allows concurrent rendering of multiple novel views because source view computation is independent of the target view [S1].
*   **Strengths:** Instant novel view synthesis without per-subject optimization [S1]. Real-time rendering (2K-resolution exceeding 25 FPS) [S1]. Robust to occlusion using learned human priors [S1].
*   **Limitations:** Performance depends on the quality of depth estimation; unstable depth estimation in early training impacts Gaussian regression [S1]. Requires large-scale training data (1700 Twindom + 526 THuman2.0 scans) [S1].
*   **When to use:** Real-time human novel view synthesis from sparse views [S1].
*   **When not to use:** Scenes with non-diffuse reflections (color map assumption) or when per-subject optimization is acceptable for higher quality [S1].

## Background
GPS-Gaussian was introduced in 2024 by Zheng et al. [S1]. It builds on [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) and [Feed-forward Generalizable Reconstruction](16746-feed-forward-generalizable-reconstruction.md) [G]. The method addresses the limitations of original 3D Gaussian Splatting (which requires minutes of optimization per subject) and implicit methods like ENeRF (which are slow and struggle with sparse views) [S1]. It leverages human priors learned from massive human images to handle occlusions and depth ambiguity [S1].

## Sources
[S1] GPS-Gaussian: Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01861, fetched 2026-10-26
[S2] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29
