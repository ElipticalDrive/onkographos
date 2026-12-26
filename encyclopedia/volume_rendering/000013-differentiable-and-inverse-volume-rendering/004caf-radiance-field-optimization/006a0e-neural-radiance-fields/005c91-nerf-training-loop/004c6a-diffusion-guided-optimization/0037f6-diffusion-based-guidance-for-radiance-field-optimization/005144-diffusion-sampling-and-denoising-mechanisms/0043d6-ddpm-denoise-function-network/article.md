# DDPM Denoise Function Network

Also called: 3D Convolutional Denoiser, DDPM Denoiser

## Overview
The DDPM Denoise Function Network is a neural network architecture that predicts the noise component for a 3D radiance field latent code at a given diffusion timestep, enabling diffusion-based generation and optimization of volumetric scenes [S1, unofficial][S2]. It differs from sibling methods like [DDIM Sampling with Classifier-Free Guidance](8118-ddim-sampling-with-classifier-free-guidance.md) by employing a symmetric 8-layer 3D convolutional encoder-decoder structure designed for voxel-grid latents, and supports rendering-guided steering where gradients from differentiable volumetric rendering are backpropagated to update the denoised field estimate during sampling [S2].

## How it works
**Inputs and Outputs:**
- Input: Noisy latent volume $x_t$ and timestep $t$ [G].
- Output: Predicted noise $\epsilon_\theta(x_t, t)$ [G].

**Data Structures:**
The network is an 8-layer 3D convolution network [S1, unofficial].
- Encoder (Layers 1-4): Strided 3D convolutions reduce spatial resolution from $32^3$ to $4^3$ [S1, unofficial].
- Decoder (Layers 5-8): Transposed 3D convolutions (stride 2) recover resolution from $4^3$ to $32^3$ [S1, unofficial].
- Layer Widths: $\{32, 64, 128, 256, 256, 128, 64, 32\}$ [S1, unofficial].

**Algorithm:**
1. **Noise Prediction:** Pass $x_t$ and $t$ through the 8-layer 3D convolution network to output $\epsilon_\theta(x_t, t)$ [S1, unofficial].
2. **Denoised Estimate:** The parent sampling framework recovers $\hat{x}_0$ using the standard DDPM inversion formula [G].
3. **Rendering-Guided Update (Optional):** For image-to-volume synthesis, compute the rendered image $\tilde{I}_t$ from $\hat{x}_0$ using differentiable volumetric rendering [S2]. Calculate photometric error against target image $I$ [S2]. Compute gradient $\nabla_{\tilde{f}_t} (\tilde{I}_t, I)$ on the current denoising estimate by volumetric rendering [S2]. Update the field:
   $$ \tilde{f}_0^t \leftarrow \tilde{f}_0^t - \lambda \nabla_{\tilde{f}_t} (\tilde{I}_t, I) $$
   where $\lambda$ is a small guidance weight [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conv3d(x, out_channels, stride=1, padding=1):
    # Standard 3D convolution operation
    ...

def conv_transpose3d(x, out_channels, stride=1, padding=1, output_padding=1):
    # Standard 3D convolution transpose operation
    ...

def relu(x):
    # Standard ReLU activation
    ...

def forward_3d_denoiser(x_t):
    h = x_t
    # Encoder: 4 strided convolutions, resolution 32 -> 4
    for out_ch in [32, 64, 128, 256]:
        h = relu(conv3d(h, out_ch, stride=2, padding=1))
    # Decoder: 4 transposed convolutions, resolution 4 -> 32
    for out_ch in [256, 128, 64, 32]:
        h = relu(conv_transpose3d(h, out_ch, stride=2, padding=1, output_padding=1))
    return h

def update_field_with_rendering_gradient(field_estimate, target_image, rendered_image, guidance_weight):
    # Compute photometric error and gradient via volumetric rendering [S2]
    error = (rendered_image - target_image) ** 2
    grad = compute_gradient(error.sum(), field_estimate)
    updated_field = field_estimate - guidance_weight * grad
    return updated_field
```

**Parameters:**
- Guidance weight $\lambda$: Small value [S2].
- Learning rate for latent code update: $10^{-2}$ with L2 regularization weight $5 \times 10^{-2}$ [S2].

**Edge Cases:**
- Precision: Volumetric rendering gradients can be noisy; a small guidance weight $\lambda$ is critical to avoid instability [S2].
- Boundaries: Voxel resolution is fixed at $32^3$ by the network architecture [S1, unofficial].

## Subtopics

### Classifier Guidance for Image-to-Volume Synthesis
A variant where the diffusion sampling process is steered by gradients computed from a rendering pipeline rather than a classifier [S2]. It conditions the model on a posed and segmented image by updating the denoised field $\tilde{f}_0^t$ at each step $t$ using $\tilde{f}_0^t \leftarrow \tilde{f}_0^t - \lambda \nabla_{\tilde{f}_t} (\tilde{I}_t, I)$ [S2]. Choose this when synthesizing 3D volumes from single 2D images with known pose [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Dominated by the 3D voxel grid storage ($32^3$) and intermediate features in the 8-layer network [S1, unofficial].
- **Strengths:** Enables high-fidelity 3D generation conditioned on 2D images via rendering feedback [S2].
- **Limitations:** Sensitive to guidance weight $\lambda$ [S2].
- **When to use:** Image-to-Volume synthesis tasks [S2].
- **When not to use:** Not given in the sources.

## Background
Described in "DiffRF: Rendering-Guided 3D Radiance Field Diffusion" [S2] and "Neural Volumetric Mesh Generator" [S1, unofficial]. The 3D convolutional denoiser architecture was proposed to handle voxel-based latent representations for 3D generation [S1, unofficial]. It extends standard DDPM by integrating volumetric rendering gradients for conditional generation [S2].

## Sources
[S1] Neural Volumetric Mesh Generator, https://arxiv.org/abs/2210.03158v1, fetched 2026-10-27 (unofficial)
[S2] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
