# Diffusion Model Training for Triplane Features
Also called: DDPM Training for Triplane Features

## Overview
This method trains a Denoising Diffusion Probabilistic Model (DDPM) to generate 3D-aware triplane feature representations [S1]. It solves the problem of synthesizing coherent, high-quality 3D geometry and appearance by learning the distribution of triplane features extracted from 3D datasets [S1]. It differs from sibling methods by focusing specifically on the generative modeling of the triplane latent space itself, rather than operating in pixel space (like [Latent Diffusion Models for 3D](12787-latent-diffusion-models-ldm-for-3d.md)) or point cloud space (like [Point Upsampling Diffusion](20024-point-upsampling-diffusion.md)) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A dataset of 3D shapes, where each shape is represented by a triplane feature tensor [S1].
*   **Output:** A trained DDPM capable of sampling new triplane feature tensors from noise [S1].

**Data Structures:**
*   **Triplane Feature Tensor:** A 3D tensor representing the three orthogonal planes (typically $xy$, $xz$, $yz$ projections) [S1].
*   **Normalization State:** Statistics (mean and standard deviation) per feature channel, computed from the training set [S1].

**Preprocessing (Normalization):**
The raw triplane features are theoretically unbounded and may contain outliers that skew the distribution [S1]. To stabilize training, normalization is applied [S1]:
1.  Compute the mean $\mu_c$ and standard deviation $\sigma_c$ for each feature channel $c$ across the training dataset [S1].
2.  Normalize each channel: $x'_{c} = \frac{x_c - \mu_c}{\sigma_c}$ [S1].
3.  Clip the normalized values to the range $[-S, S]$, where $S = 16$ [S1].
4.  Scale the clipped values to the range $[-1, 1]$ [S1].

**Training Procedure:**
The model is trained using the standard DDPM objective, minimizing the prediction of noise added to the triplane features [S1].
1.  **Initialization:** Initialize the UNet-based diffusion model [S1].
2.  **Sampling:** For each training step:
    a. Sample a random batch of triplane feature tensors $X_0$ from the dataset [S1].
    b. Apply the normalization procedure described above to $X_0$ [S1].
    c. Sample a random timestep $t$ uniformly from $[1, T]$ [S1].
    d. Sample noise $\epsilon \sim \mathcal{N}(0, I)$ [S1].
    e. Compute the noisy triplane features $X_t$ using the forward diffusion process: $X_t = \sqrt{\bar{\alpha}_t} X_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$, where $\bar{\alpha}_t$ is the cumulative product of noise schedule coefficients [G].
    f. Pass $X_t$ and $t$ through the UNet to predict the noise $\epsilon_\theta$ [S1].
    g. Compute the loss: $L = \mathbb{E}_{t, X_0, \epsilon} [\| \epsilon - \epsilon_\theta(X_t, t) \|^2]$ [G].
    h. Update model parameters using gradient descent [S1].

**Parameters:**
*   **Batch Size:** 128 [S1].
*   **Hardware:** 8 NVIDIA A6000 GPUs [S1].
*   **Learning Rate:**
    *   Cars dataset: $1 \times 10^{-4}$ [S1].
    *   Chairs and Planes datasets: $3 \times 10^{-5}$ [S1].
*   **Training Steps:**
    *   Cars: 400,000 steps [S1].
    *   Chairs: 200,000 steps [S1].
    *   Planes: 200,000 steps [S1].
*   **Pretraining (Cars):** The cars model is pretrained on a subset of the cars data for 160,000 steps before training on the full dataset for the remaining 240,000 steps [S1].
*   **Hyperparameters:** DDPM hyperparameters (noise schedule, etc.) are identical to the class-specific LSUN model in [1] [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def train_diffusion_for_triplanes(model, train_loader, optimizer, num_steps, device):
    model.train()
    # Precomputed cumulative product of noise schedule coefficients (alpha_cumprod)
    # is assumed to be initialized in model.sqrt_alpha_cumprod and model.sqrt_one_minus_alpha_cumprod
    
    for step in range(num_steps):
        # 1. Load batch of normalized triplanes in [-1, 1]
        triplanes = next(iter(train_loader)).to(device)
        
        # 2. Sample timestep t uniformly from [1, T]
        t = torch.randint(1, model.num_timesteps, (triplanes.shape[0],), device=device)
        
        # 3. Sample noise
        noise = torch.randn_like(triplanes)
        
        # 4. Add noise using standard DDPM forward process
        sqrt_alpha_cumprod = model.sqrt_alpha_cumprod[t]
        sqrt_one_minus_alpha_cumprod = model.sqrt_one_minus_alpha_cumprod[t]
        noisy_triplanes = sqrt_alpha_cumprod[:, None, None, None] * triplanes + \
                          sqrt_one_minus_alpha_cumprod[:, None, None, None] * noise
                          
        # 5. Predict noise
        predicted_noise = model(noisy_triplanes, t)
        
        # 6. Compute loss
        loss = nn.functional.mse_loss(predicted_noise, noise)
        
        # 7. Backpropagate
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Edge Cases and Pitfalls:**
*   **Outliers:** Raw triplane features can have unbounded values. Failure to clip to $S=16$ standard deviations and scale to $[-1, 1]$ can skew the distribution and destabilize training [S1].
*   **Instability:** Using a high learning rate (e.g., $1 \times 10^{-4}$) on datasets like chairs or planes can cause training instability. A lower learning rate ($3 \times 10^{-5}$) is required for these classes [S1].
*   **Pretraining:** For the cars dataset, the model is pretrained on a subset of the data for 160,000 steps before training on the full dataset for the remaining 240,000 steps [S1].

## Subtopics

### [Triplane Feature Synthesis](18449-triplane-feature-synthesis.md)
Generates expressive 3D features using three orthogonal 2D planes with extra synthesis blocks for disentanglement. It builds on this method by using the generated triplane features as the initial 3D-aware representation.

### [Unbiased Score Distillation (USD) Rectification](21250-unbiased-score-distillation-usd-rectification.md)
Corrects unconditional noise bias in diffusion models for novel view synthesis. It addresses inconsistencies arising from fine-tuned models retaining base model noise prediction characteristics.

## Operating characteristics
*   **Time Complexity:** Training time scales with the number of steps and batch size. The cars model took approximately 6 days for 400,000 steps; chairs and planes took approximately 3 days each for 200,000 steps on 8 A6000 GPUs [S1].
*   **Memory Complexity:** Depends on the triplane resolution, channel depth, and UNet architecture. Batch size is 128 [S1].
*   **Strengths:** Produces high-quality, diverse 3D-aware feature representations. The normalization strategy ensures stable training despite unbounded feature spaces [S1].
*   **Limitations:** Requires significant computational resources (8 GPUs, multiple days). Performance is sensitive to learning rate choices, varying by dataset complexity [S1].
*   **When to use:** When the goal is to generate novel 3D shapes in the form of triplane features for downstream rendering or editing.
*   **When not to use:** When real-time inference is critical without pre-generation, or when computational resources are limited.

## Background
This method is based on the work presented in "3D Neural Field Generation Using Triplane Diffusion" [S1]. It adapts the successful DDPM framework, originally developed for image generation (e.g., LSUN models [1]), to the domain of 3D triplane features [S1]. The approach leverages the ability of diffusion models to model complex distributions, applying it to the latent space of 3D representations [S1].

## Sources
[S1] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
