# Diffusion-Based Guidance for Radiance Field Optimization

Also called: 2D SDS Loss, Diffusion-guided NeRF, DreamFusion SDS, L2D, NeRF Optimization with SDS, Score Distillation Sampling

## Overview
Diffusion-Based Guidance for Radiance Field Optimization uses the score function of a pre-trained 2D diffusion model to provide gradient signals that guide the optimization of a differentiable radiance field parametrization $z = g(\theta)$ toward the mode of a conditional probability distribution $p(z_t | y)$ [S1]. It solves the problem of generating or refining 3D scenes from limited or noisy inputs by leveraging the rich semantic prior of 2D diffusion models without fine-tuning the diffusion model itself [S5, unofficial]. It sets itself apart from direct inverse rendering methods by relying on a frozen diffusion prior for regularization and from Diffusion Posterior Sampling (DPS) by not requiring a known, fixed forward measurement operator $M(\cdot)$, making it suitable for complex rendering operators where material properties are unknown [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A differentiable radiance field parametrization $g(\theta)$ (e.g., NeRF MLP weights or Gaussian Splatting parameters), a text prompt $y$ (or image condition), and a pre-trained 2D diffusion model $\phi$ (typically Stable Diffusion v1.5 or v2.1) [S1][S3][S6, unofficial].
*   **Output:** Optimized parameters $\theta$ that define a radiance field consistent with the prompt and input constraints [S1].

**Data Structures:**
*   **Radiance Field Parameters $\theta$:** For NeRF, $\theta$ includes MLP weights and biases [S1]. For 3D Gaussian Splatting, $\theta$ includes means, covariances, opacities, and spherical harmonic coefficients [S3].
*   **Diffusion Model State:** A frozen UNet $\epsilon_\phi$, a scheduler with alpha schedule $\bar{\alpha}_t$, and text encoder embeddings [S5, unofficial].
*   **Latent Space:** Images are encoded into latent space $z$ (e.g., shape $[B, 4, 64, 64]$ for SD v1.5) using a Variational Autoencoder (VAE) encoder [S4, unofficial][S5, unofficial].

**Numbered Steps:**

1.  **Initialization:** Initialize the radiance field parameters $\theta$ [S1]. Initialize the diffusion model $\phi$ and load text embeddings $e$ for the prompt $y$ [S5, unofficial]. If using classifier-free guidance (CFG), also compute unconditional embeddings $e_{uncond}$ [S4, unofficial].

2.  **Rendering:** Sample a camera pose $p$ randomly [S3]. Render an image $I$ from the current representation $g(\theta)$ at pose $p$ [S1][S3]. If the diffusion model expects a specific resolution (e.g., 512x512 for SD v1.5), interpolate $I$ to that size [S6, unofficial].

3.  **Encoding:** Encode the rendered image $I$ into the latent space to obtain $z_0$ using a VAE encoder [S4, unofficial]. If optimizing directly in latent space (e.g., DreamFusion), $z_0$ is the trainable parameter [S5, unofficial].

4.  **Noise Addition:** Sample a random timestep $t$ uniformly from a range $[t_{min}, t_{max}]$ (commonly $[0.02, 0.98]$ of total timesteps) [S4, unofficial][S5, unofficial]. Sample noise $\epsilon \sim \mathcal{N}(0, I)$ [S5, unofficial]. Compute the noisy latent $z_t$:
    $$ z_t = \sqrt{\bar{\alpha}_t} z_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon $$
    where $\bar{\alpha}_t$ is the cumulative product of the variance schedule [S1][S5, unofficial].

5.  **Noise Prediction:** Pass $z_t$, timestep $t$, and text embeddings $e$ into the frozen UNet to predict the noise $\hat{\epsilon}_\phi$:
    $$ \hat{\epsilon}_\phi = \epsilon_\phi(z_t, e, t) $$
    *   **Classifier-Free Guidance (CFG):** If enabled, duplicate inputs for conditional and unconditional branches [S4, unofficial]. Compute:
        $$ \hat{\epsilon}_\phi = \hat{\epsilon}_{uncond} + \omega (\hat{\epsilon}_{cond} - \hat{\epsilon}_{uncond}) $$
        where $\omega$ is the guidance scale (default 100) [S4, unofficial][S5, unofficial].

6.  **Gradient Computation (SDS Loss):** Compute the gradient of the radiance field parameters $\theta$ with respect to the SDS loss [S1]. The core gradient signal is derived from the difference between predicted noise and actual noise [S1]:
    $$ \nabla_\theta L_{SDS} = \mathbb{E}_{t, \epsilon} \left[ \gamma(t) (\hat{\epsilon}_\phi(z_t, y, t) - \epsilon) \frac{\partial z_0}{\partial \theta} \right] $$
    where $\gamma(t)$ is a weighting function, often $\gamma(t) = 1 - \bar{\alpha}_t$ or similar, and $\frac{\partial z_0}{\partial \theta}$ is the gradient of the rendered latent/image with respect to the radiance field parameters [S1][S5, unofficial].
    *   *Implementation Detail:* In practice, this is often computed as:
        $$ \text{grad} = w \cdot (\hat{\epsilon}_\phi - \epsilon) \cdot \frac{\partial z_0}{\partial \theta} $$
        where $w = 1 - \bar{\alpha}_t$ [S4, unofficial][S5, unofficial].
    *   *NaN Handling:* Clamp NaN values in the gradient to 0 to prevent numerical instability [S4, unofficial].

7.  **Optimization Step:** Update $\theta$ using an optimizer (e.g., AdamW) with the computed gradient [S5, unofficial]. If optimizing latent $z_0$ directly (DreamFusion style), update $z_0$ and clamp it to $[-1, 1]$ to avoid over-saturation [S5, unofficial]. If optimizing NeRF/Gaussian parameters, perform a standard gradient descent step [S1].

8.  **Iteration:** Repeat steps 2-7 for a total number of iterations (e.g., 2000) [S5, unofficial].

**Formulas:**
*   **SDS Objective:**
    $$ \nabla_\theta L_{SDS} = \mathbb{E}_{t, \epsilon} \left[ \gamma(t) (\hat{\epsilon}_\phi(z_t, y, t) - \epsilon) \frac{\partial z_0}{\partial \theta} \right] $$ [S1]
*   **Noise Prediction Relation:**
    $$ \hat{\epsilon}(z_t, y, t) = -\sigma_t \nabla_{z_t} \log p(z_t | y) $$ [S1]
*   **One-Step Denoising (Alternative Formulation):**
    $$ \hat{z}_0 = \frac{z_t - \sqrt{1 - \bar{\alpha}_t} \hat{\epsilon}_\phi}{\sqrt{\bar{\alpha}_t}} $$ [S1]
    $$ \nabla_\theta L_{SDS} = \mathbb{E}_{t, \epsilon} \left[ \gamma(t) \sqrt{\frac{\bar{\alpha}_t}{1 - \bar{\alpha}_t}} (z_0 - \hat{z}_0) \frac{\partial z_0}{\partial \theta} \right] $$ [S1]

**Parameters:**
*   **Guidance Scale ($\omega$):** Default 100 [S4, unofficial][S5, unofficial].
*   **Timestep Range ($t_{min}, t_{max}$):** Default $[0.02, 0.98]$ [S4, unofficial][S5, unofficial].
*   **Learning Rate:** $10^{-1}$ for latent optimization [S5, unofficial].
*   **SDS Loss Weight:** $5 \times 10^{-4}$ (used in 3DGS refinement) [S3].
*   **Total Iterations:** 2000 [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Over-saturation and Over-smoothing:** SDS is known to cause these artifacts [S1]. Clamping latents to $[-1, 1]$ helps [S5, unofficial].
*   **NaN Gradients:** Numerical instability can produce NaNs; use `torch.nan_to_num` [S4, unofficial].
*   **Viewpoint Sampling:** Random viewpoints are crucial for 3D consistency; sampling near the center of the scene helps [S3].
*   **DPS Limitation:** Unlike DPS, SDS does not require a known forward operator $M(\cdot)$, which is beneficial when material properties are unknown [S2].

## Subtopics

### [Iterative Optimization with Learnable Parameters for Diffusion-Guided Radiance Fields](8945-iterative-optimization-with-learnable-parameters-for-diffusi.md)
This method addresses quality impairments in 3D generation caused by discrepancies between the diffusion prior and the training process of the diffusion model. It sets itself apart from standard diffusion-guided approaches by iteratively optimizing both the 3D model and specific learnable parameters within the diffusion guidance mechanism, rather than treating the diffusion model as a static prior.

### [Scene Generation and Relighting](14392-scene-generation-and-relighting.md)

### [Diffusion Sampling and Denoising Mechanisms](14430-diffusion-sampling-and-denoising-mechanisms.md)
This family defines the algorithms and network architectures used to invert the forward diffusion process, recovering clean latent representations of radiance fields from noisy inputs. It solves the problem of generating or reconstructing 3D scenes by iteratively denoising a latent volume or code. It differs from direct optimization methods by leveraging the learned data prior of a diffusion model to guide the reconstruction, often using classifier-free guidance to steer the output toward conditional targets.

### [Diffusion-Based 3D Inpainting](14834-diffusion-based-3d-inpainting.md)
Diffusion-Based 3D Inpainting utilizes a self-trained 2D inpainting diffusion model to complete 3D scenes or radiance fields where specific regions are masked out. It solves the problem of generating geometrically and photometrically consistent content for missing areas by combining a reconstruction loss for observed regions with a Score Distillation Sampling (SDS) loss for masked regions. It differs from sibling methods like [Iterative Optimization with Learnable Parameters for Diffusion-Guided Radiance Fields](8945-iterative-optimization-with-learnable-parameters-for-diffusi.md) by explicitly separating the supervision signal into unmasked reconstruction and masked diffusion priors, rather than relying solely on general score distillation.

### [Diffusion Model Preprocessing & Training Setup](15506-diffusion-model-preprocessing-training-setup.md)
This method defines the data preprocessing pipeline and hyperparameter configuration required to fine-tune a 2D diffusion model (specifically Stable Diffusion 1.5) to serve as a semantic prior for radiance field optimization. It solves the problem of overfitting to specific camera viewpoints and occlusion artifacts by decoupling semantic identity learning from spatial pose control, ensuring the model generalizes to novel views. It sets itself apart from methods like ReconFusion by explicitly managing the perspective gap between reference and training images through distinct cropping strategies.

### [Two-Plane Diffusion Model (TPDM)](18131-two-plane-diffusion-model-tpdm.md)
Two-Plane Diffusion Model (TPDM) is a method for solving 3D inverse problems and generating 3D voxel volumes by training two separate 2D diffusion models on perpendicular planes and alternating their usage during the denoising process to maintain 3D consistency. It avoids the curse of dimensionality by assuming a 3D distribution is the product of 2D distributions, allowing it to handle 3D volumes without using a 3D diffusion model. Unlike [Diffusion-Based Guidance for Radiance Field Optimization](8117-diffusion-based-guidance-for-radiance-field-optimization.md) which guides optimization via gradients, TPDM performs conditional sampling directly on the volume using a primary model for measurement consistency and an auxiliary model for cross-plane consistency.

### [Score Distillation Loss Modifications](18224-score-distillation-loss-modifications.md)
Score Distillation Loss Modifications are optimization objectives that adapt the gradient signal from a frozen 2D diffusion model to refine a 3D radiance field or latent representation [G]. They address specific limitations of vanilla Score Distillation Sampling (SDS), such as oversaturation, poor composition, or lack of high-frequency detail, by altering how the diffusion model is conditioned, how noise is sampled, or how the loss is computed [G]. This family is distinguished from its siblings by focusing specifically on the mathematical formulation of the loss function and its conditioning inputs, rather than the broader training loop architecture or sampling mechanisms [G].

### [Regularization and Refinement Techniques](18361-regularization-and-refinement-techniques.md)

### [Pix2Pix Denoising Network for Point Clouds](18911-pix2pix-denoising-network-for-point-clouds.md)
A generative adversarial network (GAN) based method to denoise point cloud renderings by mapping noisy splat images to clean splat images, followed by a 3D update via Differentiable Surface Splatting (DSS) [DSS](52-differentiable-surface-splatting.md). It solves the ill-posed problem of point cloud denoising where handcrafted priors struggle to recover both smooth and sharp features simultaneously. Unlike optimization-based methods that rely on local geometric priors, this approach leverages a learned image-to-image translation network to hallucinate plausible high-frequency details, which are then transferred to 3D geometry through simultaneous multi-view optimization.

### [MaterialFusion](19399-materialfusion.md)
MaterialFusion is a 3D inverse rendering pipeline that reconstructs an object’s geometry, physically-based rendering (PBR) material properties, and environmental illumination from multi-view images under unknown lighting conditions. It addresses the intrinsic challenge of disentangling albedo and material properties from input images, which typically leads to poor relighting performance in novel conditions. Unlike standard inverse rendering methods that optimize geometry and materials solely based on photometric consistency, MaterialFusion incorporates a 2D diffusion prior (StableMaterial) to guide the optimization of albedo and material textures, ensuring physically plausible and disentangled results.

### [Style and Content Adaptation](19896-style-and-content-adaptation.md)
Style and Content Adaptation modifies a pre-trained radiance field to incorporate specific visual styles or object contents by leveraging external conditions, such as reference images or text prompts, during the optimization loop. It distinguishes itself from sibling methods like [SKED](12268-sked.md) and [Single-Image Textual Inversion](19221-single-image-textual-inversion.md) by explicitly using reference images as conditional priors to guide the diffusion model's denoising process, ensuring the generated content adheres to the visual characteristics of the reference rather than relying solely on textual descriptions or single-view embeddings.

### [Latent Space and Autoencoder Methods](21348-latent-space-and-autoencoder-methods.md)
This family of methods optimizes 3D radiance fields or learns latent representations by leveraging pre-trained 2D diffusion models and autoencoders. Unlike sibling methods that apply diffusion guidance directly to pixel space or use iterative denoising for sampling, these approaches operate in the compressed latent space of a Variational Autoencoder (VAE) to guide optimization or enforce geometric consistency [G]. The Rendering and Diffusion Prior Pipeline optimizes a neural radiance field from a single image by minimizing a reconstruction loss and a diffusion prior loss computed on VAE latents [19230-rendering-and-diffusion-prior-pipeline.md]. The 3D-aware Autoencoder jointly trains a VAE with a 3D scene representation to ensure that latent codes of geometrically consistent views remain consistent [21334-3d-aware-autoencoder.md].

## Operating characteristics
*   **Time Complexity:** Each iteration requires one forward pass through the radiance field (rendering) and one forward pass through the diffusion UNet [G]. The gradient computation is $O(1)$ with respect to the diffusion model (frozen) but depends on the radiance field size [G]. Total time is proportional to the number of iterations (typically 2000-3000) [S5, unofficial].
*   **Memory Complexity:** Requires memory for the radiance field parameters, the frozen diffusion model (UNet + VAE + Text Encoder, ~4-8 GB VRAM for SD v1.5), and intermediate latents [S5, unofficial].
*   **Measured Performance:** SDS consistently produces inferior results compared to Diffusion Posterior Sampling (DPS) for environment map generation, failing to generate realistic samples in some contexts [S2]. However, it is widely used for text-to-3D due to its simplicity and lack of need for a known forward operator [S1].
*   **Scaling:** Performance scales with the number of iterations and the quality of the text prompt. High guidance scales (up to 100) are effective due to bounded color outputs [S11, unofficial].
*   **Strengths:** No need to fine-tune the diffusion model; works with any pre-trained 2D diffusion model; handles complex rendering operators where material properties are unknown [S2].
*   **Limitations:** Prone to over-saturation and over-smoothing; requires careful tuning of timestep ranges and guidance scales; can be slow due to many iterations [S1][S5, unofficial].
*   **When to Use:** Text-to-3D generation, refining sparse views, or adding semantic consistency to existing radiance fields [S1][S3].
*   **When Not to Use:** When high-fidelity photometric accuracy is required without semantic priors, or when the forward operator is known and fixed (DPS may be better) [S2].

## Background
Score Distillation Sampling (SDS) was introduced by Poole et al. in "DreamFusion: Text-to-3D using 2D Diffusion" (2022) [S11, unofficial]. It leverages the score function of pre-trained diffusion models to guide the optimization of differentiable image parametrizations [S1]. The method has been widely adopted for text-to-3D generation and has inspired numerous variants and applications in radiance field optimization [S1].

## Sources
[S1] DiSR-NeRF: Diffusion-Guided View-Consistent Super-Resolution NeRF, https://doi.org/10.1109/cvpr52733.2024.01943, fetched 2026-10-26
[S2] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26
[S3] Sparsegs: Sparse View Synthesis Using 3D Gaussian Splatting, https://doi.org/10.1109/3dv66043.2025.00100, fetched 2026-10-26
[S4] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S5] ShashwatChawla/Diffusion-guided-3D-Representations, https://github.com/ShashwatChawla/Diffusion-guided-3D-Representations, fetched 2026-10-27 (unofficial)
[S6] Magic123: One Image to High-Quality 3D Object Generation Using Both 2D and 3D Diffusion Priors, https://doi.org/10.48550/arxiv.2306.17843, fetched 2026-10-30 (unofficial)
[S7] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S8] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S9] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S10] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
[S11] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S12] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
[S13] ZeroRF: Fast Sparse View 360° Reconstruction with Zero Pretraining, https://doi.org/10.1109/cvpr52733.2024.01995, fetched 2026-10-26
