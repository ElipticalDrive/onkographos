# NeuMan

Also called: Neural Human Radiance Field from a Single Video

## Overview
NeuMan renders a human and a static scene with novel poses and views from a single video by jointly optimizing a scene NeRF and a pose-driven human NeRF [S1]. It differs from sibling methods by explicitly warping observation-space samples to a canonical Da-pose SMPL space using an error-correction network, rather than relying solely on per-frame latent codes or global time embeddings [S1].

## How it works
**Inputs:** A single video sequence of a human in a scene [S1].
**Outputs:** Novel view and novel pose renderings of the human integrated with the background scene [S1].

**Data Structures:**
1.  **Scene NeRF ($F_s$):** Standard MLP mapping encoded 3D position to density $\sigma_s$ and color $\mathbf{c}_s$ [S1].
2.  **Human NeRF ($F_\Phi$):** MLP mapping encoded canonical position $\tilde{\mathbf{x}}'$ and corrected viewing direction $\mathbf{d}'$ to density $\sigma_h$ and color $\mathbf{c}_h$ [S1].
3.  **Error-Correction Network ($E$):** MLP mapping observation position $\mathbf{x}_f$ and frame index $f$ to a 3D offset vector [S1].
4.  **SMPL Parameters ($\theta_f$):** Pose and shape parameters for frame $f$, optimized during training [S1].
5.  **Depth Maps:** Fused depth map $D_f^{use}$ combining MVS and monocular depth [S1].
6.  **Segmentation Masks:** Binary masks $Mask(\mathbf{r})$ for human presence [S1].

**Preprocessing:**
1.  Estimate camera poses, sparse scene model, and MVS depth maps $D_{mvs}$ using COLMAP [S1].
2.  Generate dense monocular depth maps $D_{mono}$ [S1].
3.  Fuse $D_{mvs}$ and $D_{mono}$ into $D_f^{use}$ by finding a linear mapping between pixels with both estimates to ensure consistent scale [S1].
4.  Retrieve human segmentation masks using Mask-RCNN and dilate them by 4% [S1].
5.  Estimate initial SMPL parameters $\theta_f$ using ROMP [S1].
6.  Refine $\theta_f$ by optimizing against silhouettes and 2D joints [S1].
7.  Align SMPL estimates to scene coordinates:
    *   Solve Perspective-n-Point (PnP) between estimated 3D joints and projected 2D joints using COLMAP intrinsics to solve alignment up to scale [S1].
    *   Determine scale by finding the factor that allows SMPL feet meshes to touch the ground plane (found via RANSAC), assuming the human stands on the ground in at least one frame [S1].
8.  Train Scene NeRF on background regions only, using $D_f^{use}$ for near/far plane estimation [S1].

**Rendering Steps:**
For a ray $\mathbf{r}$ in the observation space:
1.  **Ray Sampling:** Sample points $\mathbf{x}_f$ along $\mathbf{r}$ [S1]. Determine near/far planes using the scene point cloud (for scene NeRF) and SMPL mesh (for human NeRF) [S1].
2.  **Warping to Canonical Space:** For each sample $\mathbf{x}_f$ in frame $f$:
    *   Find the closest point on the SMPL mesh defined by $\theta_f$ [S1].
    *   Apply rigid transformation $T_{\theta_f}$ to get initial canonical position $\mathbf{x}'_f$ [S1].
    *   Compute error correction offset $E(\mathbf{x}_f, f)$ [S1].
    *   Calculate corrected canonical coordinate:
        $$ \tilde{\mathbf{x}}'_f = T_{\theta_f}(\mathbf{x}_f) + E(\mathbf{x}_f, f) $$
        [S1]
3.  **Viewing Direction Correction:** Because warping curves straight observation rays, recompute the viewing direction $\mathbf{d}'_f$ for sample $i$ using the vector between consecutive corrected canonical samples:
    $$ \mathbf{d}'_f(t_i) = \frac{\tilde{\mathbf{x}}'_f(t_i) - \tilde{\mathbf{x}}'_f(t_{i-1})}{\|\tilde{\mathbf{x}}'_f(t_i) - \tilde{\mathbf{x}}'_f(t_{i-1})\|} $$
    [S1]
4.  **Radiance Field Query:** Query the Human NeRF:
    $$ \mathbf{c}_h, \sigma_h = F_\Phi(\tilde{\mathbf{x}}'_f, \mathbf{d}'_f) $$
    [S1]
5.  **Composite Rendering:**
    *   Shoot two rays, one for the human NeRF and one for the scene NeRF [S1].
    *   Evaluate colors and densities for all samples [S1].
    *   Sort all samples in ascending order of depth [S1].
    *   Integrate using standard volumetric rendering equation (Eq. 2 in [S1]) to produce final pixel color [S1].
    *   *Note:* The error-correction network $E$ is discarded during inference/validation [S1].

**Training Losses:**
The method optimizes two separate loss functions: a scene loss $\mathcal{L}_s$ and a human loss $\mathcal{L}$ [S1].

1.  **Scene Loss:**
    *   RGB loss on background pixels.
    *   Empty space loss $\mathcal{L}_{s,empty}$ to enforce zero density between camera and scene:
        $$ \mathcal{L}_{s,empty}(\mathbf{r}) = \int_{t_n}^{\alpha \hat{z}_\mathbf{r}} \sigma_s(\mathbf{r}(t)) dt $$
        where $\alpha = 0.8$ is a slack margin and $\hat{z}_\mathbf{r} = D_f^{use}(\mathbf{r})$ is the terminating depth [S1].
    *   Total Scene Loss:
        $$ \mathcal{L}_s = \mathcal{L}_{s,rgb}(\mathbf{r}) + \lambda_{empty}\mathcal{L}_{s,empty}(\mathbf{r}) $$
        with $\lambda_{empty} = 0.1$ [S1].

2.  **Human Loss:**
    *   RGB loss on human mask:
        $$ \mathcal{L}_{h,rgb}(\mathbf{r}) = Mask(\mathbf{r}) \|\mathbf{C}_h(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r})\| $$
        [S1]
    *   LPIPS loss $\mathcal{L}_{lpips}$ on $32 \times 32$ patches [S1].
    *   Mask loss enforcing accumulated alpha $\alpha_h$ matches mask:
        $$ \mathcal{L}_{mask}(\mathbf{r}) = Mask(\mathbf{r}) \|1 - \alpha_h(\mathbf{r})\| $$
        [S1]
    *   SMPL volume loss enforcing solid density inside and empty outside the canonical SMPL mesh $\hat{\mathbf{x}}'_f$:
        $$ \mathcal{L}_{smpl}(\hat{\mathbf{x}}'_f, \sigma_h) = \begin{cases} \|1 - \sigma_h\|, & \text{if } \hat{\mathbf{x}}'_f \text{ inside SMPL mesh} \\ |\sigma_h|, & \text{otherwise} \end{cases} $$
        [S1]
    *   Hard surface loss encouraging binary transparency $w$ at ray termination:
        $$ \mathcal{L}_{hard} = -\log(e^{-|w|} + e^{-|1-w|}) $$
        [S1]
    *   Edge loss encouraging binary accumulated alpha $\alpha_c$ for random straight rays in canonical space:
        $$ \mathcal{L}_{edge} = -\log(e^{-|\alpha_c|} + e^{-|1-\alpha_c|}) $$
        [S1]
    *   Total Human Loss:
        $$ \mathcal{L} = \mathcal{L}_{h,rgb} + \lambda_{lpips}\mathcal{L}_{lpips} + \lambda_{mask}\mathcal{L}_{mask} + \lambda_{smpl}\mathcal{L}_{smpl} + \lambda_{hard}\mathcal{L}_{hard} + \lambda_{edge}\mathcal{L}_{edge} $$
        [S1]

**Parameters:**
*   $\lambda_{lpips} = 0.01$
*   $\lambda_{mask} = 0.01$ (linearly decays to 0 during training) [S1]
*   $\lambda_{smpl} = 1.0$
*   $\lambda_{hard} = 0.1$
*   $\lambda_{edge} = 0.1$
*   $\lambda_{empty} = 0.1$
*   Slack margin $\alpha = 0.8$
*   Mask dilation: 4%
*   LPIPS patch size: $32 \times 32$

**Edge Cases and Pitfalls:**
*   **SMPL Accuracy:** Initial SMPL estimates from ROMP are inaccurate; joint optimization with the NeRF is required to mitigate misalignment [S1].
*   **Scale Ambiguity:** SMPL estimators often lack metric scale [S1]. The method assumes the human stands on a ground plane in at least one frame to resolve scale via RANSAC [S1].
*   **Volume Collision:** The canonical space uses the Da-pose (A-pose) SMPL mesh instead of T-pose to avoid leg volume collision during warping [S1].
*   **Error Correction Overfitting:** The error-correction network $E$ overfits to individual frames during training but is discarded at inference, allowing the canonical volume to generalize [S1].

## Operating characteristics
*   **Complexity:** Training jointly optimizes SMPL parameters, the error-correction network, and the human NeRF [S1].
*   **Performance:**
    *   Seattle dataset: PSNR 24.71, SSIM 0.80, LPIPS 0.26 [S1].
    *   Citron dataset: PSNR 25.43, SSIM 0.79, LPIPS 0.31 [S1].
    *   Parking dataset: PSNR 23.98, SSIM 0.77, LPIPS 0.26 [S1].
*   **Strengths:** First method to render a human with a scene from a single video with novel poses and views [S1]. Handles complex human geometry via canonical space warping [S1].
*   **Limitations:** Performance depends on the accuracy of estimated human pose [S1]. Requires preprocessing steps (COLMAP, Mask-RCNN, ROMP) [S1].

## Background
NeuMan was introduced by W. Jiang et al. in 2022 [S1]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G]. It addresses the limitation of previous methods that could not compose a human with a scene or handle novel poses from a single monocular video [S1].

## Sources
[S1] NeuMan: Neural Human Radiance Field from a Single Video, https://doi.org/10.1007/978-3-031-19824-3_24, fetched 2026-10-29
