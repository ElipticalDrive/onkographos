# GaussianDreamer

Also called: 3D Gaussian Splatting with Diffusion Prior Regularization, Pseudo-view Regularization

## Overview
GaussianDreamer is a training method for 3D Gaussian Splatting (3DGS) that combines 2D and 3D diffusion model priors to optimize Gaussian parameters from text or image prompts [S1, S3]. It solves the problem of generating high-fidelity 3D objects from single-view or text inputs by using a diffusion model to guide the optimization of positions, scales, colors, and opacities [S3]. Unlike standard 3DGS which requires multi-view images, GaussianDreamer bridges 2D and 3D diffusion models for rapid generation, setting itself apart by utilizing Shap-E for initialization and 2D Score Distillation Sampling (SDS) for optimization [S1, S2].

## How it works
**Inputs:** A text prompt or single reference image; a pre-trained 2D diffusion model; a 3D point cloud generation model (Shap-E); a differentiable 3D Gaussian Splatting renderer [G].

**Outputs:** A set of 3D Gaussians defined by mean position $\mu$, covariance matrix $\Sigma$ (or scale $s$ and rotation $r$), opacity $\alpha$, and spherical harmonic coefficients for color $c$ [G].

**Data Structures:**
*   **Gaussian Primitives:** Each Gaussian $i$ stores:
    *   $\mu_i \in \mathbb{R}^3$: Center position.
    *   $s_i \in \mathbb{R}^3$: Scale vector.
    *   $r_i \in \mathbb{R}^4$: Rotation quaternion.
    *   $\alpha_i \in [0, 1]$: Opacity.
    *   $c_i$: Color coefficients (SH).
*   **Diffusion Model:** A U-Net based text/image-to-image model $D_\theta$ [G].
*   **Point Cloud Generator:** Shap-E model $P_\phi$ for initial geometry [S1].

**Steps:**
1.  **Initialization:** Use Shap-E to generate an initial sparse point cloud from the input prompt [S1]. This point cloud serves as the initial geometry for the 3DGS optimization [S1].
2.  **Densification:** Since the Shap-E generated point cloud is sparse, apply noisy point growth and color perturbation to densify the initial set of Gaussians [S1].
3.  **Optimization Loop:** For each training step:
    a. Sample a random camera pose (view).
    b. Render the current 3DGS scene from this pose to obtain a 2D image $I_{render}$ [S3].
    c. Compute the 2D SDS loss. The SDS loss uses the diffusion model to estimate the gradient of the likelihood of the rendered image with respect to the input noise, guiding the appearance [S1, S3].
    d. Back-propagate the gradient through the differentiable renderer to update Gaussian parameters ($\mu, s, r, \alpha, c$) [S3].
    e. Optionally, incorporate RGB reconstruction loss if a reference image is provided [S3].
4.  **Iteration:** Repeat steps 3a-3d until convergence or a fixed number of iterations [G].

**Formulas:**
*   The exact mathematical formulation of the SDS gradient approximation and the total loss combination is not given in the sources [S3].

**Parameters:**
*   Learning rate for Gaussian parameters: Not given in the sources.
*   Number of optimization steps: Not given in the sources.
*   Diffusion model timestep sampling: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Sparsity:** The initial point cloud from Shap-E is relatively sparse, requiring densification techniques like noisy point growth [S1].
*   **Janus Problem:** Even with 3D SDS loss, the Janus problem (multiple faces) may persist because views are sampled one by one [S1].
*   **Texture Tearing:** The 2D-to-3D feature projection process can lead to tearing in view-dependent textures [S2].

## Subtopics

### [Diffusion Prior Guidance for Pseudo Views](15501-diffusion-prior-guidance-for-pseudo-views.md)
This method is a training procedure for 3D Gaussian Splatting (3DGS) that uses a fine-tuned Diffusion Model to generate guidance images from randomly sampled pseudo-views, regularizing the Gaussian model parameters to improve unseen view synthesis. It sets itself apart from standard 3DGS by introducing a diffusion-based prior loss computed on rendered views that do not correspond to ground-truth images, thereby preventing the model from getting stuck in local minima and enhancing the scene's comprehensive observation. Unlike methods relying on Structure from Motion (SfM) point clouds for initialization, this approach exclusively uses LiDAR data to avoid prior bias.

### Optimization-based Generation
A generation paradigm where a powerful 2D or multi-view diffusion model is queried from many camera poses, and its gradients are back-propagated through the differentiable GS renderer to update Gaussian parameters [S3]. Early pipelines such as DreamGaussian and GaussianDreamer treat each scene independently and directly optimize positions, scales, colors, and opacities to match diffusion-model guidance while respecting RGB reconstruction losses [S3].

## Operating characteristics
*   **Time Complexity:** Heavy computational cost, taking minutes to hours per prompt [S3].
*   **Memory Complexity:** Depends on the number of Gaussians, which grows during densification [G].
*   **Strengths:** Yields high-fidelity geometry and appearance for object- and scene-level content [S3]. Suitable for applications requiring rapid, high-quality output like visual effects production [S2].
*   **Limitations:** Prone to Janus ambiguity, over-smoothing, or texture oversaturation unless additional regularizers, multi-view diffusion priors, or geometry-aware constraints are used [S3]. The 2D-to-3D feature projection process can lead to tearing in view-dependent textures [S2].
*   **When to use:** When generating 3D objects from text or single images with high fidelity is required, and computational resources are available [G].
*   **When not to use:** When real-time performance is critical or when multi-view consistency is paramount without additional multi-view supervision [G].

## Background
GaussianDreamer was introduced as a method combining 2D and 3D diffusion model priors for 3DGS optimization [S1]. It builds on earlier work like DreamGaussian, treating each scene independently and optimizing Gaussian parameters directly [S3]. It is part of the broader family of optimization-based 3D generation methods that use score distillation [S3].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
[S3] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
