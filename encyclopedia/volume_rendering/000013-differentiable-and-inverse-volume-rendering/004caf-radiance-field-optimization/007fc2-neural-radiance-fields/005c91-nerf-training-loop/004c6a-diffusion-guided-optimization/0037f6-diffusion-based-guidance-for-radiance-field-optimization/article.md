# Diffusion-Based Guidance for Radiance Field Optimization

Also called: 2D SDS Loss, Diffusion-guided NeRF, DreamFusion SDS, L2D, NeRF Optimization with SDS, Score Distillation Sampling

## Overview
Diffusion-Based Guidance for Radiance Field Optimization uses the score function of a pre-trained 2D diffusion model to provide gradient signals that guide the optimization of a differentiable 3D radiance field parametrization $z = g(\theta)$ toward the mode of a conditional probability distribution $p(z_t | y)$ [S1]. It solves the problem of generating or refining 3D scenes from limited or single-view inputs by leveraging the rich semantic prior of 2D diffusion models, removing non-photorealistic artifacts and enforcing geometric consistency without fine-tuning the diffusion model itself [S3][S5, unofficial]. It sets itself apart from direct inverse rendering methods by relying on a frozen external prior rather than photometric consistency alone, and from Diffusion Posterior Sampling (DPS) by optimizing the 3D parameters directly via score distillation rather than sampling the posterior distribution of the scene representation [S2][S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A differentiable radiance field parametrization $g(\theta)$ (e.g., NeRF MLP weights or Gaussian Splatting parameters), a text prompt embedding $e$, and optionally a negative prompt embedding $e_{uncond}$ [S5, unofficial].
*   **Output:** Optimized parameters $\theta$ that define a radiance field consistent with the text prompt [S1].

**Data Structures:**
*   **Latent Tensor ($z_0$):** In implementations using Stable Diffusion, the rendered image is encoded into a latent tensor of shape $[1, 4, 64, 64]$ [S5, unofficial]. For NeRFs, the rendered RGB image is interpolated to $512 \times 512$ before encoding [S6, unofficial].
*   **Text Embeddings:** Conditional embeddings of shape $[1, 77, 1024]$ for the positive prompt [S5, unofficial].
*   **Scheduler State:** Tracks the noise schedule $\alpha_t$ and cumulative variance $\bar{\alpha}_t$ [S1].

**Algorithm Steps:**

1.  **Initialization:** Initialize the radiance field parameters $\theta$ (or a latent tensor $z_0$ if optimizing in latent space) [S5, unofficial]. Initialize the diffusion model $\phi$ (e.g., Stable Diffusion v1.5 or v2.1) and freeze its weights [S3][S6, unofficial].
2.  **Rendering:** Render an image $I$ from the current radiance field $g(\theta)$ at a random viewpoint. If using latent diffusion, encode $I$ into latents $z_0$ using the VAE encoder [S3][S5, unofficial].
3.  **Noise Addition:** Sample a noise timestep $t$ uniformly from a range $[t_{min}, t_{max}]$ (e.g., $[0.02, 0.98]$ of total timesteps) [S5, unofficial]. Sample noise $\epsilon$ with the same shape as latents using `torch.randn_like` [S5, unofficial]. Compute the noisy latent $z_t$ using the forward diffusion process:
    $$ z_t = \sqrt{\bar{\alpha}_t} z_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon $$
    [S1][S5, unofficial].
4.  **Noise Prediction:** Pass $z_t$, timestep $t$, and text embeddings $e$ into the frozen UNet of the diffusion model as `encoder_hidden_states` to predict the noise component $\hat{\epsilon}_\phi(z_t, e, t)$ [S4, unofficial][S5, unofficial].
    *   **Classifier-Free Guidance (CFG):** If guidance is enabled, duplicate the noisy latents and timesteps. Compute noise predictions for both conditional ($e$) and unconditional ($e_{uncond}$) inputs: $\hat{\epsilon}_{cond}$ and $\hat{\epsilon}_{uncond}$ [S4, unofficial]. Combine them:
        $$ \hat{\epsilon} = \hat{\epsilon}_{uncond} + \omega (\hat{\epsilon}_{cond} - \hat{\epsilon}_{uncond}) $$
        where $\omega$ is the guidance scale (typically 100) [S4, unofficial][S5, unofficial].
5.  **Gradient Computation:** Compute the SDS gradient with respect to the radiance field parameters $\theta$. The core objective is to minimize the difference between the predicted noise and the actual noise, scaled by the gradient of the rendered image with respect to $\theta$ [S1].
    $$ \nabla_\theta L_{SDS} = \mathbb{E}_{t, \epsilon} \left[ \gamma(t) (\hat{\epsilon}_\phi(z_t, e, t) - \epsilon) \frac{\partial z_0}{\partial \theta} \right] $$
    [S1].
    *   In practice, $\frac{\partial z_0}{\partial \theta}$ is computed via backpropagation through the differentiable renderer $g(\cdot)$ and the VAE encoder (if in latent space) [S5, unofficial].
    *   The weighting function $\gamma(t)$ is often simplified to $w = 1 - \alpha_t$ or derived from the noise schedule [S5, unofficial].
    *   Numerical stability: Clamp NaN gradients to 0 using `torch.nan_to_num` [S4, unofficial].
6.  **Update:** Update $\theta$ using an optimizer (e.g., AdamW) with the computed gradient [S5, unofficial].
7.  **Clamping/Regularization:** If optimizing a latent tensor directly, clamp values to $[-1, 1]$ to prevent over-saturation [S5, unofficial]. For NeRFs, apply regularization losses (e.g., alpha entropy, orientation) if specified [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from typing import Optional

def diffusion_guided_optimization(
    radiance_field,
    text_encoder,
    unet,
    vae_encoder,
    scheduler,
    prompt: str,
    neg_prompt: str = "",
    guidance_scale: float = 100.0,
    t_min: float = 0.02,
    t_max: float = 0.98,
    optimizer: Optional[torch.optim.Optimizer] = None,
    num_iterations: int = 2000
):
    """
    Optimizes a radiance field using Score Distillation Sampling (SDS).
    """
    # 1. Prepare Text Embeddings
    text_embeddings = text_encoder(prompt)
    text_embeddings_uncond = text_encoder(neg_prompt) if neg_prompt else None
    
    # 2. Optimization Loop
    for i in range(num_iterations):
        optimizer.zero_grad()
        
        # 3. Render Image from Radiance Field
        # Assumes radiance_field.render() returns an RGB tensor of shape [H, W, 3]
        rendered_image = radiance_field.render()
        
        # 4. Encode to Latent Space (if using Stable Diffusion)
        # Interpolate to 512x512 if necessary
        rendered_image = F.interpolate(rendered_image.permute(2, 0, 1).unsqueeze(0), size=(512, 512), mode='bilinear').squeeze(0).permute(1, 2, 0)
        latents = vae_encoder(rendered_image) # Shape: [1, 4, 64, 64]
        
        # 5. Sample Noise Timestep
        t = torch.randint(
            int(t_min * scheduler.num_timesteps),
            int(t_max * scheduler.num_timesteps) + 1,
            (1,)
        ).long().item()
        
        # 6. Add Noise
        noise = torch.randn_like(latents)
        noisy_latents = scheduler.add_noise(latents, noise, t)
        
        # 7. Classifier-Free Guidance
        # Duplicate inputs for conditional and unconditional branches
        latent_model_input = torch.cat([noisy_latents, noisy_latents])
        t_input = torch.tensor([t, t], device=noisy_latents.device)
        
        # Prepare embeddings
        if text_embeddings_uncond is not None:
            embeddings = torch.cat([text_embeddings, text_embeddings_uncond])
        else:
            embeddings = torch.cat([text_embeddings, text_embeddings]) # Fallback if no neg prompt
        
        # Predict Noise
        noise_pred = unet(latent_model_input, t_input, encoder_hidden_states=embeddings).sample
        
        # Split predictions
        noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
        
        # Apply Guidance
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        
        # 8. Compute SDS Gradient
        # Weighting factor w = 1 - alpha_t
        w = 1 - scheduler.alphas[t]
        w = w.view(1, 1, 1, 1)
        
        # Gradient of the loss with respect to latents
        # L = 0.5 * MSE(latents, latents - w * (noise_pred - noise))
        # dL/d_latents = -w * (noise_pred - noise)
        grad_latents = w * (noise_pred - noise)
        
        # Handle NaNs
        grad_latents = torch.nan_to_num(grad_latents)
        
        # 9. Backpropagate through VAE Encoder and Radiance Field
        # We need gradients w.r.t radiance field parameters theta
        # grad_latents is dL/d_latents. We need dL/d_theta = dL/d_latents * d_latents/d_image * d_image/d_theta
        # VAE encoder is differentiable in this context for optimization
        target = (latents - grad_latents).detach()
        loss = 0.5 * F.mse_loss(latents, target, reduction='sum') / latents.shape[0]
        loss.backward()
        
        # 10. Update Parameters
        optimizer.step()
        
        # Optional: Clamp latents if optimizing directly in latent space
        # latents.data.clamp_(-1, 1)

    return radiance_field
```

**Parameters:**
*   `guidance_scale`: CFG multiplier. Default 100 [S4, unofficial][S5, unofficial].
*   `t_range`: Noise timestep range. Default $[0.02, 0.98]$ [S5, unofficial].
*   `SDS Loss Weight`: Scaling factor for the SDS loss relative to other losses. Typical value $5 \times 10^{-4}$ [S3].
*   `optimizer`: AdamW with learning rate $10^{-1}$ for latent optimization [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Over-saturation and Over-smoothing:** SDS is known to cause these artifacts [S1]. Mitigation includes clamping latent values, using regularization (e.g., alpha entropy), or limiting the guidance scale [S5, unofficial].
*   **NaN Gradients:** Numerical instability in the diffusion process or high guidance scales can produce NaN gradients. Use `torch.nan_to_num` to clamp NaNs to 0 [S4, unofficial].
*   **Viewpoint Bias:** Sampling viewpoints too close to training cameras can lead to overfitting. Sample random viewpoints around the scene center [S3].

## Subtopics

### [Iterative Optimization with Learnable Parameters for Diffusion-Guided Radiance Fields](8945-iterative-optimization-with-learnable-parameters-for-diffusi.md)
This method addresses quality impairments in 3D generation caused by discrepancies between the diffusion prior and the training process of the diffusion model. It sets itself apart from standard diffusion-guided approaches by iteratively optimizing both the 3D model and specific learnable parameters within the diffusion guidance mechanism, rather than treating the diffusion model as a static prior.

### [Scene Generation and Relighting](14392-scene-generation-and-relighting.md)
[No details provided in sources]

### [Diffusion Sampling and Denoising Mechanisms](14430-diffusion-sampling-and-denoising-mechanisms.md)
This family defines the algorithms and network architectures used to invert the forward diffusion process, recovering clean latent representations of radiance fields from noisy inputs. It solves the problem of generating or reconstructing 3D scenes by iteratively denoising a latent volume or code. It differs from direct optimization methods by leveraging the learned data prior of a diffusion model to guide the reconstruction, often using classifier-free guidance to steer the output toward conditional targets.

### [Diffusion-Based 3D Inpainting](14834-diffusion-based-3d-inpainting.md)
Diffusion-Based 3D Inpainting utilizes a self-trained 2D inpainting diffusion model to complete 3D scenes or radiance fields where specific regions are masked out. It solves the problem of generating geometrically and photometrically consistent content for missing areas by combining a reconstruction loss for observed regions with a Score Distillation Sampling (SDS) loss for masked regions. It differs from sibling methods like [Iterative Optimization with Learnable Parameters for Diffusion-Guided Radiance Fields](8945-iterative-optimization-with-learnable-parameters-for-diffusi.md) by explicitly separating the supervision signal into unmasked reconstruction and masked diffusion priors, rather than relying solely on general score distillation.

### [Diffusion Model Preprocessing & Training Setup](15506-diffusion-model-preprocessing-training-setup.md)
This method defines the data preprocessing pipeline and hyperparameter configuration required to fine-tune a 2D diffusion model (specifically Stable Diffusion 1.5) to serve as a semantic prior for radiance field optimization. It uses distinct cropping strategies and reference image selection to enhance model robustness and handle LiDAR height limitations. It sets itself apart from sibling methods by explicitly managing the perspective gap between reference and training images through random cropping during training and center cropping during inference.

### [Two-Plane Diffusion Model (TPDM)](18131-two-plane-diffusion-model-tpdm.md)
Two-Plane Diffusion Model (TPDM) is a method for solving 3D inverse problems and generating 3D voxel volumes by training two separate 2D diffusion models on perpendicular planes and alternating their usage during the denoising process to maintain 3D consistency. It avoids the curse of dimensionality by assuming a 3D distribution is the product of 2D distributions, allowing it to handle 3D volumes without using a 3D diffusion model. Unlike [Diffusion-Based Guidance for Radiance Field Optimization](8117-diffusion-based-guidance-for-radiance-field-optimization.md) which guides optimization via gradients, TPDM performs conditional sampling directly on the volume using a primary model for measurement consistency and an auxiliary model for cross-plane consistency.

### [Score Distillation Loss Modifications](18224-score-distillation-loss-modifications.md)
Score Distillation Loss Modifications are optimization objectives that adapt the gradient signal from a frozen 2D diffusion model to refine a 3D radiance field or latent representation [G]. They address specific limitations of vanilla Score Distillation Sampling (SDS), such as oversaturation, poor composition, or lack of high-frequency detail, by altering how the diffusion model is conditioned, how noise is sampled, or how the loss is computed [G]. This family is distinguished from its siblings by focusing specifically on the mathematical formulation of the loss function and its conditioning inputs, rather than the broader training loop architecture or sampling mechanisms [G].

### [Regularization and Refinement Techniques](18361-regularization-and-refinement-techniques.md)
[No details provided in sources]

### [Pix2Pix Denoising Network for Point Clouds](18911-pix2pix-denoising-network-for-point-clouds.md)
A generative adversarial network (GAN) based method to denoise point cloud renderings by mapping noisy splat images to clean splat images, followed by a 3D update via Differentiable Surface Splatting (DSS). It solves the ill-posed problem of point cloud denoising where handcrafted priors struggle to recover both smooth and sharp features simultaneously. Unlike optimization-based methods that rely on local geometric priors, this approach leverages a learned image-to-image translation network to hallucinate plausible high-frequency details, which are then transferred to 3D geometry through simultaneous multi-view optimization.

### [MaterialFusion](19399-materialfusion.md)
MaterialFusion is a 3D inverse rendering pipeline that reconstructs an object’s geometry, physically-based rendering (PBR) material properties, and environmental illumination from multi-view images under unknown lighting conditions. It addresses the intrinsic challenge of disentangling albedo and material properties from input images, which typically leads to poor relighting performance in novel conditions. Unlike standard inverse rendering methods that optimize geometry and materials solely based on photometric consistency, MaterialFusion incorporates a 2D diffusion prior (StableMaterial) to guide the optimization of albedo and material textures, ensuring physically plausible and disentangled results.

### [Diffusion Posterior Sampling (DPS)](19471-diffusion-posterior-sampling-dps.md)
Diffusion Posterior Sampling (DPS) is a technique to approximate the posterior distribution $p(x_0|y)$ of a data sample $x_0$ given an observation $y$, using an unconditional diffusion prior $p(x_0)$ and a forward model $y = \mathcal{A}(x_0) + \eta$. It solves general inverse problems by guiding the reverse diffusion process toward the posterior by adding a gradient term based on observation fidelity. Unlike unconditional denoising based solely on the diffusion model, DPS uses the current image-based loss from a differentiable renderer (or other forward model) to guide the sampling in the diffusion latent space.

### [Style and Content Adaptation](19896-style-and-content-adaptation.md)
Style and Content Adaptation modifies a radiance field by incorporating external visual conditions—such as reference images—alongside text prompts to guide the optimization process. It distinguishes itself from pure text-based guidance by leveraging visual style references to constrain edits, ensuring edited regions match specific aesthetic targets.

### [Latent Space and Autoencoder Methods](21348-latent-space-and-autoencoder-methods.md)
This family optimizes 3D radiance fields or learns latent representations by leveraging pre-trained 2D diffusion models and autoencoders. Unlike sibling methods that apply diffusion guidance directly to pixel space or use iterative denoising for sampling, these approaches operate in the compressed latent space of a Variational Autoencoder (VAE) to guide optimization or enforce geometric consistency [G]. The Rendering and Diffusion Prior Pipeline optimizes a neural radiance field from a single image by minimizing a reconstruction loss and a diffusion prior loss computed on VAE latents [19230-rendering-and-diffusion-prior-pipeline.md]. The 3D-aware Autoencoder jointly trains a VAE with a 3D scene representation to ensure that latent codes of geometrically consistent views remain consistent [21334-3d-aware-autoencoder.md].

## Operating characteristics
*   **Time Complexity:** Each iteration requires one forward pass through the radiance field, one encoding pass through the VAE, and one forward pass through the UNet. The gradient computation requires a backward pass through the UNet (frozen, so no weight updates) and the VAE/Radiance Field. This is computationally expensive, typically requiring thousands of iterations [S5, unofficial].
*   **Memory Complexity:** Requires storing the radiance field parameters, the frozen diffusion model weights (approx. 2-3 GB for SD 1.5), and intermediate activations for the UNet and VAE. Latent space optimization reduces memory compared to pixel-space optimization [S5, unofficial].
*   **Measured Performance:** SDS consistently produces inferior results compared to Diffusion Posterior Sampling (DPS) for environment map generation, failing to generate realistic samples [S2]. However, it is effective for text-to-3D generation when combined with regularization [S1].
*   **Strengths:** Zero-shot capability (no 3D data needed), leverages powerful 2D priors, allows for text-guided editing [S1][S5, unofficial].
*   **Limitations:** Prone to over-saturation and over-smoothing [S1], slow convergence, requires careful tuning of guidance scale and timestep range [S5, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Score Distillation Sampling (SDS) was introduced by Poole et al. in "DreamFusion: Text-to-3D using 2D Diffusion" (2022) [S11, unofficial]. It adapted the score function of pre-trained 2D diffusion models (like Stable Diffusion) to optimize 3D representations such as NeRFs [S1]. The method was developed to solve the lack of 3D data for training generative models by using 2D diffusion models as a prior [S1][S11, unofficial]. It has since been widely adopted in various 3D generation pipelines, including Gaussian Splatting optimization [S3] and diffusion-guided super-resolution [S1].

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
[S14] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
