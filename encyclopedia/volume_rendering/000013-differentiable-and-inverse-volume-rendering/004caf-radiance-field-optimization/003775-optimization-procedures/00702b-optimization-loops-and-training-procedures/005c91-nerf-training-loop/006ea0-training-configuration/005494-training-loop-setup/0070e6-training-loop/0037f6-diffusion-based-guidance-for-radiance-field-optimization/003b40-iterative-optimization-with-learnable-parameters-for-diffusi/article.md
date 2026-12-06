# Iterative Optimization with Learnable Parameters for Diffusion-Guided Radiance Fields

Also called: Iterative Optimization with Learnable Parameters

## Overview
This method addresses quality impairments in 3D generation caused by discrepancies between the diffusion prior and the training process of the diffusion model [S1][S2, unofficial]. It sets itself apart from standard diffusion-guided approaches by iteratively optimizing both the 3D model and specific learnable parameters within the diffusion guidance mechanism, rather than treating the diffusion model as a static prior [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A frozen pre-trained diffusion model, a 3D radiance field representation (e.g., 3D Gaussian Splatting or NeRF), and a text prompt [S1][S2, unofficial].
- Output: An optimized 3D radiance field [S1][S2, unofficial].

**Data Structures:**
- **Learnable Unconditional Embedding ($e_{\text{uncond}}$):** A vector parameter introduced into the classifier-free guidance formula to replace the standard unconditional embedding [S1][S2, unofficial].
- **Network Parameters ($\theta_{\text{net}}$):** Additional parameters added to the diffusion network, such as Low-Rank Adaptation (LoRA) weights [S1][S2, unofficial].
- **3D Model Parameters ($\theta_{\text{3D}}$):** Parameters defining the radiance field representation [G].

**Numbered Steps:**
1. **Initialization:** Initialize the 3D model parameters $\theta_{\text{3D}}$, the learnable unconditional embedding $e_{\text{uncond}}$, and the additional network parameters $\theta_{\text{net}}$ [G].
2. **Iterative Optimization:** Perform iterative optimization of the 3D model and the diffusion prior [S1][S2, unofficial].
3. **Guidance Modification:** Introduce the two learnable parameters into the classifier-free guidance formula by substituting the unconditional embedding with $e_{\text{uncond}}$ and applying the updated network parameters $\theta_{\text{net}}$ [S1][S2, unofficial].
4. **Update:** Optimize the 3D model parameters, $e_{\text{uncond}}$, and $\theta_{\text{net}}$ jointly based on the diffusion guidance signal [S1][S2, unofficial].

**Formulas:**
The method modifies the standard classifier-free guidance formula to incorporate the learnable parameters [S1][S2, unofficial]. Let $\epsilon_\theta$ denote the noise prediction network parameterized by $\theta_{\text{net}}$. The guidance signal is computed as:
$$ \epsilon_{\text{pred}} = \epsilon_\theta(z_t, c, t) + w \cdot (\epsilon_\theta(z_t, c, t) - \epsilon_\theta(z_t, e_{\text{uncond}}, t)) $$
Where:
- $z_t$ is the noisy latent or image at timestep $t$ [G].
- $c$ is the conditional text embedding [G].
- $e_{\text{uncond}}$ replaces the standard unconditional embedding in the guidance term [S1][S2, unofficial].
- The network $\epsilon_\theta$ is updated with the additional parameters $\theta_{\text{net}}$ (e.g., LoRA) during optimization [S1][S2, unofficial].
- $w$ is the guidance scale [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialize parameters
theta_3D = torch.nn.Parameter(torch.randn(num_gaussians, feature_dim))  # [G] 3D model parameters
e_uncond = torch.nn.Parameter(torch.randn(embed_dim))                  # [G] Learnable unconditional embedding
theta_net = torch.nn.Parameter(torch.randn(net_weight_dim))             # [G] Additional network parameters (e.g., LoRA)

for iteration in range(max_iterations):  # [G] Iterate until convergence
    # 1. Render image from current 3D model at a random viewpoint
    image = render_radiance_field(theta_3D, random_viewpoint())  # [G] Differentiable volume rendering
    # 2. Encode image to latent space
    z_t = vae_encoder(image)  # [G] VAE forward pass
    # 3. Add noise for diffusion step
    noise = torch.randn_like(z_t)
    z_noisy = add_noise_to_latent(z_t, noise, timestep)  # [G] Forward diffusion process
    # 4. Predict noise using diffusion model with learnable parameters
    # Replace standard unconditional embedding with e_uncond
    # Apply updated network parameters theta_net
    epsilon_cond = diffusion_model.predict_noise(z_noisy, text_prompt, timestep, unconditional_embedding=e_uncond, network_params=theta_net)
    # 5. Compute Score Distillation Sampling (SDS) loss
    loss = compute_sds_loss(epsilon_cond, noise, timestep)  # [G] Standard SDS gradient computation
    # 6. Backpropagate and update all learnable parameters
    loss.backward()
    optimizer.step(theta_3D, e_uncond, theta_net)
    optimizer.zero_grad()
```

## Subtopics

### [Inpainting SDS Loss](11185-inpainting-sds-loss.md)
Uses SDS for inpainting tasks. Choose when generating content to fill masked regions.

### [SKED](12268-sked.md)
Uses kernelized expected distance for guidance. Choose when standard SDS causes over-saturation or blurry details.

### [Synthetic Training with EG3D Supervision](13312-synthetic-training-with-eg3d-supervision.md)
Uses EG3D synthetic data for supervision. Choose when real-world training data is unavailable or biased.

### [Mask+SDS with Background Prompt](14382-mask-sds-with-background-prompt.md)
Uses masks and background prompts for SDS. Choose when editing specific objects without altering the scene context.

### [Scene Generation and Relighting](14392-scene-generation-and-relighting.md)
Focuses on relighting capabilities. Choose when dynamic lighting control is required alongside generation.

### [Diffusion Sampling and Denoising Mechanisms](14430-diffusion-sampling-and-denoising-mechanisms.md)
Details on sampling algorithms. Choose when optimizing the trade-off between generation speed and sample quality.

### [Diffusion-Based 3D Inpainting](14834-diffusion-based-3d-inpainting.md)
3D inpainting using diffusion. Choose when modifying existing 3D scenes with text-driven edits.

### [Reference-guided Controllable Inpainting of Neural Radiance Fields](15289-reference-guided-controllable-inpainting-of-neural-radiance-field-.md)
Uses reference images for inpainting. Choose when visual fidelity to a specific reference style is critical.

### [Diffusion Model Preprocessing & Training Setup](15506-diffusion-model-preprocessing-training-setup.md)
Setup details for diffusion models. Choose when configuring the foundational pipeline before applying guidance.

### [Renoised Score Distillation (RSD)](16424-renoised-score-distillation-rsd.md)
Renoises the image at each step to reduce over-saturation. Choose when standard SDS produces overly saturated or noisy outputs.

## Operating characteristics
- **Strengths and Limitations:** Addresses quality impairment from diffusion prior mismatches [S1][S2, unofficial]. Not limited to 3DGS; can be applied to NeRF-based methods like VSD and CSD [S1][S2, unofficial].
- **When to Use:** When standard diffusion guidance leads to quality issues due to prior-training mismatches [S1][S2, unofficial].

## Background
The method was proposed by Yang et al. [S1][S2, unofficial]. It is part of the broader effort to improve 3D generation quality by aligning the diffusion prior with the 3D model training process [S1][S2, unofficial]. It is applicable to various 3D representations, including 3D Gaussian Splatting (3DGS) and NeRF-based methods [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
