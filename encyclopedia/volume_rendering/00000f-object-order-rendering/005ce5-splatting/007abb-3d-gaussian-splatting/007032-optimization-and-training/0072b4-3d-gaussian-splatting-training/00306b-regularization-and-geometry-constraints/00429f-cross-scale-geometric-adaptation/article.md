# Cross-scale geometric adaptation

Also called: Lgeo, Reprojection error supervision, Reprojection-based cross-scale geometric adaptation

## Overview
Cross-scale geometric adaptation is a self-adaptive geometric regularization technique that uses reprojection errors across multiple voxel scales to guide geometry learning without requiring explicit depth ground truth [S1]. It sets itself apart from sibling methods like [Hard and Soft Depth Regularization](9178-hard-and-soft-depth-regularization.md) by dynamically selecting pseudo-labels from the scale exhibiting the minimal reprojection error, thereby ensuring geometric integrity and reducing floaters more robustly than static depth priors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training frames $i$ and $j$ (where $j$ is a neighboring view), camera intrinsics $K_i, K_j$, camera poses $(R_i, t_i)$ and $(R_j, t_j)$, RGB maps $C_i, C_j$, and a multi-scale voxel representation where each scale $l \in \{0, \dots, L\}$ provides a rendered depth $D_{il}(p_i)$ for a pixel $p_i$ [S1].
*   **Outputs:** The geometric adaptation loss $L_{geo}$ and the pseudo-ground truth depth $D'(r_{train})$ for each training ray $r_{train}$ [S1].

**Data Structures:**
*   **Multi-scale Voxels:** A hierarchy of voxel grids at different resolutions (Low, Mid, High) that provide rendered depth maps $D_{il}(p_i)$ [S1].
*   **Pixel Coordinates:** $p_i$ is a 2D pixel coordinate in frame $i$, augmented to homogeneous coordinates $\tilde{p}_i = [x, y, 1]^T$ [S1].

**Steps:**
1.  **Reproject to 3D (Frame $i$):** For a pixel $p_i$ in frame $i$ and a specific voxel scale $l$, compute the 3D point in frame $i$'s camera coordinates $x_{li}$ using the rendered depth $D_{il}(p_i)$ and camera intrinsics $K_i$:
    $$ x_{li} = D_{il}(p_i) K_i^{-1} \tilde{p}_i $$
    [S1]
2.  **Transform to World Coordinates:** Transform $x_{li}$ to world coordinates $x_l$ using frame $i$'s rotation $R_i$ and translation $t_i$:
    $$ x_l = R_i x_{li} + t_i $$
    [S1]
3.  **Reproject to Frame $j$:** Transform the world coordinate point $x_l$ to frame $j$'s camera coordinates $x_{li \to j}$ using frame $j$'s inverse pose $(R_j^T, -R_j^T t_j)$:
    $$ x_{li \to j} = R_j^T (x_l - t_j) $$
    [S1]
4.  **Project to 2D (Frame $j$):** Project $x_{li \to j}$ back to the 2D pixel coordinate system of frame $j$ to obtain $p_{li \to j}$:
    $$ p_{li \to j} = \pi(K_j x_{li \to j}) $$
    where $\pi([x, y, z]^T) = [x/z, y/z]^T$ [S1].
5.  **Compute Reprojection Error:** Calculate the RGB difference between the original pixel in frame $i$ and the warped pixel in frame $j$:
    $$ e_l(p_i) = C_i(p_i) - C_j(p_{li \to j}) $$
    [S1]
6.  **Select Pseudo-Label:** Identify the scale $l^*$ that minimizes the reprojection error norm for the given ray $r_{train}$, and use its depth as the pseudo-ground truth:
    $$ l^* = \arg \min_l \|e_l(r_{train})\|_2, \quad D'(r_{train}) = D_{l^*}(r_{train}) $$
    [S1]
7.  **Compute Loss:** Calculate the Mean Squared Error (MSE) between the rendered depth at each scale and the selected pseudo-ground truth depth $D'$:
    $$ L_{geo}(r_{train}) = \sum_{l=0}^{L} \| \hat{D}_l(r_{train}) - D'(r_{train}) \|^2 $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_geo_loss(frames, intrinsics, poses, rgb_maps, voxel_depths):
    L_geo = 0.0
    for r_train in training_rays:
        p_i = r_train.pixel
        # Step 1: Reproject to 3D in frame i camera coords
        x_li = voxel_depths[r_train.scale] * np.linalg.inv(intrinsics[i]) @ homogeneous(p_i)
        # Step 2: Transform to world coords
        R_i, t_i = poses[i]
        x_l = R_i @ x_li + t_i
        # Step 3: Transform to frame j camera coords
        R_j, t_j = poses[j]
        x_li_j = R_j.T @ (x_l - t_j)
        # Step 4: Project to 2D in frame j
        p_li_j = project_2d(intrinsics[j], x_li_j)
        # Step 5: Compute reprojection error
        e_l = rgb_maps[i][p_i] - rgb_maps[j][p_li_j]
        # Step 6: Select pseudo-label (scale with min error)
        l_prime = argmin_over_scales(e_l)
        D_prime = voxel_depths[l_prime][r_train]
        # Step 7: Compute loss
        for l in all_scales:
            D_hat_l = voxel_depths[l][r_train]
            L_geo += norm(D_hat_l - D_prime)**2
    return L_geo
```

**Parameters:**
*   **Number of Scales ($L$):** Not given in the sources [S1].
*   **Scale Resolution:** The sources describe "Low," "Mid," and "High" resolutions but do not specify exact voxel dimensions or grid sizes [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Views:** In scenarios with significant viewpoint changes or sparse training views (e.g., 360° datasets), the method may face generalization challenges due to reliance on accurate camera poses [S1].
*   **Local Minima:** Omitting novel view rays during regularization risks converging to local minima, causing incorrect geometry [S1].
*   **Geometric Noise:** Unlike methods that directly optimize warped features (e.g., GeCoNeRF), this method is robust to geometric noise because low-resolution voxels represent coarse geometry less likely to produce floaters [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Significantly reduces floaters and improves convergence quality across scales compared to training without geometric adaptation [S1]. It achieves lower final depth error than the depth prior loss ($L_d$) alone, as $L_d$ suffers from scale mismatches later in training, whereas $L_{geo}$ refines depth progressively [S1].
*   **Strengths:** Self-adaptive; eliminates the need for complex scheduling or ground truth pose sampling; provides a stronger and more robust constraint than explicit depth priors [S1].
*   **Limitations:** Requires accurate camera poses; performance declines on all metrics if the geometric adaptation loss is omitted [S1].

## Background
Cross-scale geometric adaptation was proposed in the context of **FrugalNeRF**, a framework for synthesizing novel views from extremely few inputs [S1]. It was introduced to accelerate and regularize training by using weight-sharing voxels across scales to capture varying scene frequencies [S1]. The method addresses the limitations of existing few-shot NeRF approaches: unlike GeCoNeRF, which is sensitive to geometric noise and produces floaters, FrugalNeRF uses multi-scale voxels to suppress noise [S1]. Unlike FSGS, which relies on a sufficient initial set of Gaussians, this method works effectively even with sparse initial data by leveraging low-frequency components from low-resolution voxels to guide coarse geometry early in training, while mid- and high-resolution voxels refine details as training advances [S1].

## Sources
[S1] FrugalNeRF: Fast Convergence for Extreme Few-shot Novel View Synthesis without Learned Priors, https://doi.org/10.1109/cvpr52734.2025.01049, fetched 2026-10-29
