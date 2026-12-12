# Diffusion Models (DDPMs)
Also called: Denoising Diffusion Probabilistic Models

## Overview
Diffusion Models (DDPMs) are generative models that transform a sample from a noise distribution towards a data distribution using a fixed forward process and a learned reverse process [S1, S4]. In volume rendering, they are applied to volume generation, transfer function (TF) design, and visualization synthesis [S3, unofficial]. They set themselves apart from GAN-based siblings (e.g., [Opacity GAN](7664-opacity-gan.md)) by modeling the data distribution through iterative denoising, which naturally handles the multimodal distributions common in scientific data [S3, unofficial]. Unlike [Latent Diffusion Models (LDM) for 3D](12787-latent-diffusion-models-ldm-for-3d.md), standard DDPMs operate directly in the data space (e.g., pixel or voxel space) rather than a compressed latent space [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A clean data sample $x_0$ from the data distribution $q(x_0)$, or pure Gaussian noise $z_T \sim \mathcal{N}(0, I)$ for sampling [S1, S2]. Optional conditioning signal $y$ (e.g., text prompt, low-resolution image, or sparse point cloud) [S1][S5, unofficial].
*   **Output:** A generated sample $x_0$ matching the target data distribution [S1].

**Data Structures:**
*   **Variance Schedule:** A fixed sequence of noise variances $\beta_t$ for $t \in [1, T]$, where $0 < \beta_1 < \beta_2 < \dots < \beta_T = 1$ [S2].
*   **Noising Coefficients:** Derived coefficients $\alpha_t = 1 - \beta_t$ and cumulative products $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ [S2].
*   **Denoising Network:** A neural network $\epsilon_\theta$ parameterized by $\theta$ that predicts the noise component $\epsilon$ given a noised sample $x_t$, conditioning signal $y$, and timestep $t$ [S1, S2].

**Training Phase:**
1.  Sample a clean data point $x_0 \sim q(x_0)$ and a random timestep $t \sim U(0, T)$ [S2].
2.  Sample Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$ [S1].
3.  Compute the noised sample $x_t$ using the closed-form forward process:
    $$ x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon $$
    [S2]
4.  Compute the training loss (Evidence Lower Bound objective):
    $$ L = \mathbb{E}_{t \sim U(0,T), \epsilon \sim \mathcal{N}(0,I)} \left[ \gamma(t) \| \epsilon_\theta(x_t, y, t) - \epsilon \|_2^2 \right] $$
    where $\gamma(t)$ is a weighting function [S1].
5.  Update network parameters $\theta$ to minimize $L$ [S1].

**Sampling Phase (Reverse Process):**
1.  Initialize $z_T$ as random normal noise with shape matching the data [S5, unofficial].
2.  Iterate $t$ from $T$ down to $1$ [S2].
3.  Evaluate the denoising network to predict the noise component:
    $$ \epsilon_\theta = \epsilon_\theta(z_t, y, t) $$
    [S1]
4.  Compute the reverse step update for $z_{t-1}$:
    $$ z_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( z_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta \right) + \sigma_t z $$
    where $z \sim \mathcal{N}(0, I)$ and $\sigma_t^2 = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t} \beta_t$ [S1, S2].
5.  Return $z_0$ as the generated sample [S1].

**Parameters:**
*   **Timesteps ($T$):** The total number of diffusion steps. Not given in the sources.
*   **Variance Schedule ($\beta_t$):** Fixed sequence defining noise addition over steps [S2].
*   **Conditioning ($y$):** Optional signal such as text, images, or other modalities [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Accumulation of noise and denoising steps can be sensitive to floating-point precision, especially in deep networks [G].
*   **Boundary Conditions:** The variance schedule must ensure $\beta_T \approx 1$ to fully diffuse the data to noise [S2].
*   **Degenerate Input:** If the conditioning signal $y$ is missing or invalid, the model may generate unstructured noise or default outputs [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_ddpm(data_loader, network, num_epochs, num_steps, beta_schedule, weight_fn, lr):
    """
    Trains a DDPM network to predict noise.
    """
    alpha = 1.0 - beta_schedule
    alpha_bar = np.cumprod(alpha)
    for epoch in range(num_epochs):
        for x0 in data_loader:
            t = np.random.randint(0, num_steps)
            epsilon = np.random.normal(0, 1, x0.shape)
            sqrt_alpha_bar = np.sqrt(alpha_bar[t])
            sqrt_one_minus_alpha_bar = np.sqrt(1 - alpha_bar[t])
            xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * epsilon
            epsilon_pred = network(xt, t)
            loss = weight_fn(t) * np.mean((epsilon_pred - epsilon) ** 2)
            grad = compute_gradient(loss, network.parameters)
            network.parameters = network.parameters - lr * grad

def compute_gradient(loss, params):
    """Standard backpropagation step to compute gradients."""
    return np.gradient(loss, params)

def sample_ddpm(network, num_steps, beta_schedule, shape, conditioning=None):
    """
    Samples from a trained DDPM.
    """
    alpha = 1.0 - beta_schedule
    alpha_bar = np.cumprod(alpha)
    z = np.random.normal(0, 1, shape)
    for t in range(num_steps - 1, -1, -1):
        epsilon_pred = network(z, t, conditioning)
        sqrt_alpha = np.sqrt(alpha[t])
        sqrt_alpha_bar = np.sqrt(alpha_bar[t])
        sqrt_one_minus_alpha_bar = np.sqrt(1 - alpha_bar[t])
        mean = (1.0 / sqrt_alpha) * (z - ((1 - alpha[t]) / sqrt_one_minus_alpha_bar) * epsilon_pred)
        if t > 0:
            sigma_t = np.sqrt((1 - alpha_bar[t-1]) / (1 - alpha_bar[t]) * (1 - alpha[t]))
            z_noise = np.random.normal(0, 1, shape)
            z = mean + sigma_t * z_noise
        else:
            z = mean
    return z
```

## Subtopics

### [Latent Diffusion Models (LDM) for 3D](12787-latent-diffusion-models-ldm-for-3d.md)
Latent Diffusion Models (LDM) for 3D perform diffusion in a latent space, significantly improving computational efficiency and output quality. In the context of 3D volume rendering, hierarchical LDMs define a generative model over latent variables representing scene geometry, camera trajectories, and fine details, enabling the synthesis of voxel-based neural fields. This approach sets it apart from standard Denoising Diffusion Probabilistic Models (DDPMs) by performing diffusion in a latent space rather than pixel space, allowing for stable and efficient generation of complex 3D scenes conditioned on hierarchical inputs.

### [Diffusion Model Training for Triplane Features](18292-diffusion-model-training-for-triplane-features.md)
This method trains a Denoising Diffusion Probabilistic Model (DDPM) to generate triplane feature representations for 3D scenes. It solves the problem of synthesizing novel 3D geometries and textures by learning the distribution of triplane features rather than raw voxels or meshes. It differs from [Latent Diffusion Models (LDM) for 3D](12787-latent-diffusion-models-ldm-for-3d.md) by operating directly in the triplane feature space without an intermediate latent bottleneck, and from [Point Upsampling Diffusion](20024-point-upsampling-diffusion.md) by generating structured planar features suitable for neural rendering rather than point clouds.

### [Point Upsampling Diffusion](20024-point-upsampling-diffusion.md)
Point Upsampling Diffusion is a generative method that samples a dense surface point cloud $x_d$ from a sparse input point cloud $x_s$ by progressively denoising Gaussian noise, conditioned on a sparse prior point cloud $z_0$. It solves the lack of dense large-scale outdoor point cloud ground truth by learning a super-resolution distribution, enabling the generation of optional points for rendering stages to reduce sampling space. Unlike standard NeRF which samples individual points, this method samples regions rather than individual points from unbounded scenes, making it easier to fill sampled regions and complement the background for new viewpoint synthesis.

### Ancestral Sampling
Ancestral Sampling is a sampling method for Denoising Diffusion Probabilistic Models (DDPM) that generates images by iteratively denoising a random noise vector, conditioned on a signal $y$ (e.g., a caption) [S5, unofficial]. It initializes $z_t$ as random normal noise, iterates $t$ from $t_{max}$ down to $t_{min}$, evaluates the score function, and updates $z_t$ using the DDPM update rule [S5, unofficial]. At $t_{min}$, it applies Tweedie's formula to denoise the final step [S5, unofficial]. Typically, $t_{max} = 1$ and $t_{min} = 1/n_{step}$ [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Sampling requires $T$ iterations of network evaluation, where $T$ is the number of diffusion steps [S3, unofficial].
*   **Memory Complexity:** Depends on the resolution of the data and the size of the denoising network [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Handles multimodal distributions well [S3, unofficial].
*   **Limitations:** Slow sampling due to iterative nature, high computational cost for large volumes [S3, unofficial].
*   **When to use:** When iterative refinement is needed for complex distributions and computational resources allow [S3, unofficial].
*   **When not to use:** When real-time performance is critical and iterative sampling is too slow [G].

## Background
Diffusion Models (DDPMs) were introduced by Ho et al. [2020] and Sohl-Dickstein et al. [2015] [S2]. They entered volume visualization after Wang and Han’s survey [147] [S3, unofficial]. They are used for volume generation, Transfer Function (TF) design, and visualization synthesis [S3, unofficial]. Latent Diffusion Models (LDMs) perform diffusion in a latent space to improve efficiency [S4]. Stable Diffusion leverages pre-trained models [S4]. DiSR-NeRF uses DDPMs for super-resolution NeRF [S1]. DreamFusion uses DDPMs for text-to-3D [S5, unofficial].

## Sources
[S1] DiSR-NeRF: Diffusion-Guided View-Consistent Super-Resolution NeRF, https://doi.org/10.1109/cvpr52733.2024.01943, fetched 2026-10-26
[S2] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26
[S3] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S4] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S5] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
