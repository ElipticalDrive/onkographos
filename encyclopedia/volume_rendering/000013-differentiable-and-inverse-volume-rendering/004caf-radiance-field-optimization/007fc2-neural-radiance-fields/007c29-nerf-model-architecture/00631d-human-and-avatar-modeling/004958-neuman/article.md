# NeuMan

Also called: Neural Human Radiance Field from a Single Video

## Overview
NeuMan renders a human avatar together with a static scene with novel human poses and novel views from a single video by jointly optimizing a scene NeRF and a pose-driven human NeRF [S1]. It distinguishes itself from sibling methods like [Neural Body](12176-neural-body.md) by using a Da-pose canonical space to avoid leg volume collision and an error-correction network to refine SMPL-based warping, while avoiding the per-frame latent codes of [NeRF with Per-Frame Latent Codes](12042-nerf-with-per-frame-latent-codes.md) by enforcing a shared canonical representation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A single video sequence of a human in a scene [S1].
*   **Output:** A scene NeRF $F_s$ and a human NeRF $F_h$ that can render novel views and novel poses [S1].

**Data Structures:**
*   **Scene NeRF ($F_s$):** Standard MLP mapping $(\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [S1].
*   **Human NeRF ($F_h$):** MLP mapping $(\tilde{\mathbf{x}}', \mathbf{d}') \to (\sigma_h, \mathbf{c}_h)$, where inputs are corrected canonical coordinates and viewing angles [S1].
*   **Error-Correction Network ($E$):** MLP mapping $(\mathbf{x}_f, f) \to \Delta \mathbf{x}$, used only during training [S1].
*   **SMPL Parameters ($\theta_f$):** Pose and shape parameters for frame $f$, jointly optimized [S1].
*   **Depth Maps:** Fused depth map $D_f^{use}$ combining MVS and monocular estimates [S1].
*   **Segmentation Masks:** Human masks $Mask(\mathbf{r})$ dilated by 4% [S1].

**Numbered Steps:**

1.  **Preprocessing:**
    1.  Use COLMAP to obtain camera poses, sparse scene model, and multi-view-stereo (MVS) depth maps $D_{mvs}$ [S1].
    2.  Fill holes in $D_{mvs}$ using dense monocular depth maps $D_{mono}$ [S1].
    3.  Fuse $D_{mvs}$ and $D_{mono}$ into $D_f^{use}$ with consistent scale by finding a linear mapping between the two using pixels with both estimates [S1].
    4.  Retrieve human segmentation maps using Mask-RCNN and dilate masks by 4% [S1].
    5.  Estimate initial SMPL parameters $\theta_f$ using ROMP [S1].
    6.  Refine $\theta_f$ by optimizing against silhouettes and 2D joints [S1].
    7.  Align SMPL estimates to scene coordinates:
        *   Solve Perspective-n-Point (PnP) between estimated 3D joints and projected 2D joints (using COLMAP intrinsics) to solve alignment up to arbitrary scale [S1].
        *   Solve scale ambiguity by finding the scale that allows SMPL feet meshes to touch the ground plane (obtained via RANSAC), assuming the human stands on the ground in at least one frame [S1].
    8.  Train the scene NeRF $F_s$ only over the background using estimated camera poses and background masks [S1].

2.  **Warping (Observation to Canonical Space):**
    1.  For a 3D point $\mathbf{x}_f$ in observation space and estimated SMPL mesh $\theta_f$, find the closest point on the mesh [S1].
    2.  Transform $\mathbf{x}_f$ to canonical space $\mathbf{x}'_f$ by following the rigid transformation of the closest mesh point: $\mathbf{x}'_f = T_{\theta_f}(\mathbf{x}_f)$ [S1].
    3.  Apply error-correction: $\tilde{\mathbf{x}}'_f = T_{\theta_f}(\mathbf{x}_f) + E(\mathbf{x}_f, f)$ [S1]. The network $E$ is discarded for rendering [S1].

3.  **Viewing Angle Correction:**
    1.  Because straight lines in observation space are curved in canonical space, recompute viewing angles for samples along the ray [S1]:
        $$
        \mathbf{d}(t_i)'_f = \frac{\tilde{\mathbf{x}}'_f(t_i) - \tilde{\mathbf{x}}'_f(t_{i-1})}{\|\tilde{\mathbf{x}}'_f(t_i) - \tilde{\mathbf{x}}'_f(t_{i-1})\|}
        $$
        where $\tilde{\mathbf{x}}'_f(t_i)$ is the corrected canonical coordinate of the $i$-th sample [S1].

4.  **Radiance Field Query:**
    1.  Query the human NeRF: $(\mathbf{c}_h, \sigma_h) = F_\Phi(\tilde{\mathbf{x}}'_f, \mathbf{d}'_f)$ [S1].

5.  **Rendering:**
    1.  Shoot two rays: one for the human NeRF, one for the scene NeRF [S1].
    2.  Determine near/far planes: use the estimated scene point cloud for the scene NeRF and the estimated SMPL mesh for the human NeRF [S1].
    3.  Evaluate colors and densities for both sets of samples [S1].
    4.  Sort samples in ascending order based on depth [S1].
    5.  Integrate using standard volume rendering equation [S1].

**Formulas:**

*   **Empty Space Loss (Scene):**
    $$
    \mathcal{L}_{s,empty}(\mathbf{r}) = \int_{t_n}^{\alpha \hat{z}_\mathbf{r}} \sigma_s(\mathbf{r}(t)) dt
    $$
    where $\alpha = 0.8$ is a slack margin, $\hat{z}_\mathbf{r} = D_f^{use}(\mathbf{r})$ is the terminating depth, and $t_n$ is the near plane [S1].

*   **Total Scene Loss:**
    $$
    \mathcal{L}_s = \mathcal{L}_{s,rgb}(\mathbf{r}) + \lambda_{empty}\mathcal{L}_{s,empty}(\mathbf{r})
    $$
    where $\lambda_{empty} = 0.1$ [S1].

*   **Human RGB Loss:**
    $$
    \mathcal{L}_{h,rgb}(\mathbf{r}) = Mask(\mathbf{r}) \|\mathbf{C}_h(\mathbf{r}) - \hat{\mathbf{C}}(\mathbf{r})\|
    $$
    where $\mathbf{C}_h$ is rendered color and $\hat{\mathbf{C}}$ is ground truth [S1].

*   **Mask Loss:**
    $$
    \mathcal{L}_{mask}(\mathbf{r}) = Mask(\mathbf{r}) \|1 - \alpha_h(\mathbf{r})\|
    $$
    where $\alpha_h$ is accumulated alpha from the human NeRF [S1].

*   **SMPL Loss:**
    $$
    \mathcal{L}_{smpl}(\hat{\mathbf{x}}'_f, \sigma_h) = \begin{cases} \|1 - \sigma_h\|, & \text{if } \hat{\mathbf{x}}'_f \text{ inside SMPL mesh} \\ |\sigma_h|, & \text{otherwise} \end{cases}
    $$
    enforcing solid volume inside and empty outside the canonical SMPL mesh [S1].

*   **Hard Surface Loss:**
    $$
    \mathcal{L}_{hard} = -\log(e^{-|w|} + e^{-|1-w|})
    $$
    where $w$ is the transparency where the ray terminates [S1].

*   **Edge Loss:**
    $$
    \mathcal{L}_{edge} = -\log(e^{-|\alpha_c|} + e^{-|1-\alpha_c|})
    $$
    where $\alpha_c$ is accumulated alpha from a random straight ray in canonical space [S1].

*   **Total Human Loss:**
    $$
    \mathcal{L} = \mathcal{L}_{h,rgb} + \lambda_{lpips}\mathcal{L}_{lpips} + \lambda_{mask}\mathcal{L}_{mask} + \lambda_{smpl}\mathcal{L}_{smpl} + \lambda_{hard}\mathcal{L}_{hard} + \lambda_{edge}\mathcal{L}_{edge}
    $$
    where $\mathcal{L}_{lpips}$ is LPIPS loss on a $32 \times 32$ patch [S1].

**Parameters:**
*   $\lambda_{lpips} = 0.01$ [S1]
*   $\lambda_{mask} = 0.01$ (linearly decays to 0 through training) [S1]
*   $\lambda_{smpl} = 1.0$ [S1]
*   $\lambda_{hard} = 0.1$ [S1]
*   $\lambda_{edge} = 0.1$ [S1]
*   $\alpha = 0.8$ (slack margin for empty space loss) [S1]
*   $\lambda_{empty} = 0.1$ [S1]

**Edge Cases and Pitfalls:**
*   **SMPL Accuracy:** Initial SMPL estimates from ROMP are inaccurate; joint optimization of $\theta_f$ is required to mitigate misalignment [S1].
*   **Scale Ambiguity:** PnP solves rotation/translation but not scale; the ground plane assumption is critical for scale recovery [S1].
*   **Volume Collision:** Using a Da-pose (A-pose) canonical space is necessary to avoid leg volume collision when warping from observation to canonical space, unlike T-pose [S1].
*   **Error-Correction Overfitting:** The error-correction network $E$ overfits to each frame during training but is discarded for rendering, allowing the canonical volume to generalize [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   Seattle dataset: PSNR 24.71, SSIM 0.80, LPIPS 0.26 [S1].
    *   Citron dataset: PSNR 25.43, SSIM 0.79, LPIPS 0.31 [S1].
    *   Parking dataset: PSNR 23.98, SSIM 0.77, LPIPS 0.26 [S1].
*   **Strengths:** First method to render a human together with a scene with novel human poses and novel views from a single video [S1]. Achieves best rendering quality across all scenes and metrics compared to NeRF-T and HyperNeRF [S1].
*   **Limitations:** Rendering quality depends on the estimated human pose [S1].
*   **When to use:** When novel view and novel pose synthesis is required from a single video of a human in a scene [S1].

## Background
NeuMan was introduced by W. Jiang et al. in the paper "NeuMan: Neural Human Radiance Field from a Single Video" [S1]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) by introducing a deformation mechanism driven by SMPL parameters and an error-correction network [S1].

## Sources
[S1] NeuMan: Neural Human Radiance Field from a Single Video, https://doi.org/10.1007/978-3-031-19824-3_24, fetched 2026-10-29
