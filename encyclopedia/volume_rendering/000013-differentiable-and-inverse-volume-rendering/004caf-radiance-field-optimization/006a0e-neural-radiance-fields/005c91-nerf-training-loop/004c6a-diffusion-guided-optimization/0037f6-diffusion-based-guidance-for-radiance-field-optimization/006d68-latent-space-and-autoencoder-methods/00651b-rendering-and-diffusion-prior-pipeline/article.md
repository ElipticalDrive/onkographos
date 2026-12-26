# Rendering and Diffusion Prior Pipeline

Also called: LSDS Pipeline, Latent Space Diffusion Sampling

## Overview
The Rendering and Diffusion Prior Pipeline (LSDS) enables high-quality 3D reconstruction from a single input image by simultaneously optimizing a neural radiance field against a reconstruction loss and a diffusion-based prior loss [S1]. Unlike methods requiring dozens of views, LSDS uses a frozen pre-trained diffusion model to generate plausible missing views, ensuring the radiance field represents a coherent 3D object rather than a 2D texture [S1]. It distinguishes itself from sibling methods by operating directly in the latent space of a Stable Diffusion VAE, using classifier-free guidance to enforce photorealism and geometric consistency without backpropagating through the diffusion UNet [S1]. It builds on [Latent Space and Autoencoder Methods](21348-latent-space-and-autoencoder-methods.md).

## How it works
**Inputs and Outputs:**
- Input: A single RGB image of an object [S1].
- Output: Trained neural radiance field (NeRF) parameters [S1].
- Auxiliary: A textual inversion embedding token $\langle e \rangle$ optimized from the input image [S1].

**Data Structures:**
- **NeRF Representation:** Feature grids with dimensionality 2 per grid, stacked and fed into a 3-layer MLP with 64 hidden units [S1].
- **Background Model:** A two-layer MLP taking viewing direction as input, purposefully weak to prevent trivial optimization [S1].
- **VAE Encoder ($E_\phi$):** Pre-trained Stable Diffusion VAE encoder mapping images to latent space [S1, 21334-3d-aware-autoencoder.md].
- **Diffusion Model:** Frozen Stable Diffusion UNet used for guidance [S1].

**Steps:**
1. **Textual Inversion:** Optimize a custom token embedding $\langle e \rangle$ to represent the input image [S1].
2. **Rendering:** Render the fixed input view and randomly sampled novel views from the current NeRF parameters at 96px resolution [S1].
3. **Upsampling:** Upsample the rendered images to 512px to match Stable Diffusion's expected input resolution [S1].
4. **Latent Encoding:** Pass the upsampled images through the VAE encoder $E_\phi$ to obtain latent representations $z$ [S1, 21334-3d-aware-autoencoder.md].
5. **Noise Addition:** Sample a noise level $t \sim U(0.02, 0.98)$ and add noise to the latents $z$ [S1].
6. **Diffusion Guidance:** Compute the diffusion prediction error using the frozen UNet, conditioned on the prompt with token $\langle e \rangle$ and classifier-free guidance with strength 100 [S1].
7. **Loss Computation:** Calculate the reconstruction loss $L_{rec}$ for the fixed input view and the diffusion prior loss $L_{diff}$ for the novel views [S1].
8. **Backpropagation:** Compute gradients through the VAE encoder $E_\phi$ and the NeRF renderer; do not backpropagate through the diffusion UNet [S1].
9. **Optimization:** Update NeRF parameters using the Adam optimizer (learning rate $10^{-3}$) to minimize the combined loss for 5000 iterations [S1].

**Formulas:**
The total loss $L$ is the sum of the reconstruction loss $L_{rec}$ and the diffusion prior loss $L_{diff}$:
$$ L = L_{rec} + L_{diff} $$
Where $L_{rec}$ measures the difference between the rendered input view and the input image, and $L_{diff}$ is derived from the noise prediction error of the diffusion model in latent space [S1].

**Parameters:**
- Render resolution: 96px [S1].
- Upsampled resolution: 512px [S1].
- Noise sampling range: $t \sim U(0.02, 0.98)$ [S1].
- Classifier-free guidance strength: 100 [S1].
- Optimizer: Adam, learning rate $10^{-3}$ [S1].
- Iterations: 5000 [S1].

**Edge Cases and Pitfalls:**
- **Guidance Strength Sensitivity:** Classifier-free guidance strength below 30 leads to geometric deformities; strengths above 30 produce good results [S1].
- **Backpropagation Path:** Backpropagating through the UNet is incorrect for LSDS; gradients must flow through the VAE encoder [S1].
- **Background Model:** Using a strong background model can lead to trivial optimization; a weak two-layer MLP is required [S1].

## Subtopics

### [Generative Prior Fusion](24313-generative-prior-fusion.md)
Generative Prior Fusion injects a frozen diffusion-based generative prior into 3D Gaussian Splatting by converting diffusion-enhanced renderings into Gaussian-level cues to guide residual updates. It addresses the limitation of observation-only cues in sparse-view scenarios by providing high-frequency appearance details without test-time optimization costs. Unlike methods that re-optimize the scene by extending the supervised image set, it distills enhancement into forward-only cues, preserving feed-forward efficiency. It builds on [Rendering and Diffusion Prior Pipeline](19230-rendering-and-diffusion-prior-pipeline.md).

### Diffusion Prior Objective
**Definition:** An objective that uses a large pre-trained diffusion model to ensure the radiance field looks like the given object from randomly sampled novel viewpoints [S1].
**Steps:** Render novel views from the radiance field [S1]. Pass the rendered novel views through the diffusion model to compute the prior objective [S1]. Optimize the radiance field to minimize both the reconstruction objective (for the input view) and the prior objective (for novel views) simultaneously [S1].

## Operating characteristics
- **Time Complexity:** The optimization process takes approximately 45 minutes on a single V100 GPU for 5000 iterations [S1].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Enables single-image reconstruction with high fidelity, overcoming the need for dense view inputs [S1].
- **Strengths:** Leverages powerful pre-trained diffusion priors for geometric and photorealistic consistency; efficient latent space operations [S1, 21334-3d-aware-autoencoder.md].
- **Limitations:** Relies on the quality of the pre-trained diffusion model; sensitive to classifier-free guidance strength [S1].

## Background
The method was introduced in "RealFusion 360° Reconstruction of Any Object from a Single Image" [S1]. It builds on the idea of using diffusion models to fill in missing views for single-image reconstruction, a problem where traditional NeRF methods fail due to insufficient input data [S1]. The approach adapts the Stable Diffusion architecture for 3D optimization by operating in the latent space and using classifier-free guidance [S1].

## Sources
[S1] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
