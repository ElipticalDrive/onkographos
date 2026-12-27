# pi-GAN

Also called: 3D Generative Adversarial Models (GANs), GRAF / pi-GAN, Periodic Implicit Generative Adversarial Networks

## Overview
pi-GAN is a generative adversarial network that learns an unconditional 3D-aware image synthesis model by embedding a periodic implicit radiance field (parameterized by a SIREN network) within a GAN framework [S3]. It solves the problem of generating high-quality, view-consistent 3D scenes from unposed 2D images without requiring explicit 3D supervision [S3]. It distinguishes itself from its sibling GRAF by replacing concatenation-based conditioning with a StyleGAN-inspired mapping network that uses Feature-wise Linear Modulation (FiLM) to condition the SIREN on a single noise vector, and by employing a progressive growing strategy for the discriminator [S3]. It builds on [Generative and Style-based Models](9572-generative-and-style-based-models.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A latent noise vector $\mathbf{z} \sim p_z$ (typically $\mathcal{N}(0, I)$) and a camera pose $\xi$ (defined by origin $\mathbf{o}$ and viewing direction $\mathbf{d}$) [S3].
*   **Output:** A 2D RGB image $I$ rendered from the camera pose $\xi$ [S3].

**Data Structures:**
1.  **Mapping Network ($M$):** A Multi-Layer Perceptron (MLP) with ReLU activations [S3].
    *   Input: Noise vector $\mathbf{z} \in \mathbb{R}^D$ [S3].
    *   Output: A set of frequency parameters $\{\gamma_i\}_{i=0}^{n-1}$ and phase shift parameters $\{\beta_i\}_{i=0}^{n-1}$, where $n$ is the number of layers in the SIREN backbone [S3].
2.  **SIREN Backbone ($\Phi$):** A periodic implicit radiance field representation [S3].
    *   Input: 3D coordinate $\mathbf{x} \in \mathbb{R}^3$ [S3].
    *   Internal State: Layer-wise weights $\mathbf{W}_i$, biases $\mathbf{b}_i$, and conditioned frequencies $\gamma_i$, phase shifts $\beta_i$ [S3].
    *   Output: Feature vector $\Phi(\mathbf{x})$ with dimension matching the final hidden layer size [S3].
3.  **Density Head:**
    *   Input: $\Phi(\mathbf{x})$ [S3].
    *   Parameters: $\mathbf{W}_\sigma, \mathbf{b}_\sigma$ [S3].
    *   Output: Density $\sigma(\mathbf{x}) \in \mathbb{R}$ [S3].
4.  **Color Head:**
    *   Input: Concatenation of $\Phi(\mathbf{x})$ and viewing direction $\mathbf{d}$ [S3].
    *   Parameters: $\mathbf{W}_c, \mathbf{b}_c$ [S3].
    *   Activation: $\phi_c$ (standard ReLU or Sigmoid) [G].
    *   Output: Color $\mathbf{c}(\mathbf{x}, \mathbf{d}) \in \mathbb{R}^3$ [S3].
5.  **Discriminator ($D$):** A standard convolutional neural network (CNN) that takes a 2D image as input and outputs a scalar real/fake score [S3].

**Numbered Steps:**

1.  **Latent Sampling:** Sample a noise vector $\mathbf{z}$ from the prior distribution $p_z$ [S3].
2.  **Conditioning Parameter Generation:** Pass $\mathbf{z}$ through the Mapping Network $M$ to generate layer-specific frequencies $\gamma_i$ and phase shifts $\beta_i$ for all layers $i=0 \dots n-1$ of the SIREN [S3].
3.  **Radiance Field Evaluation:** For a given 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$:
    a. Compute the SIREN backbone output $\Phi(\mathbf{x})$ using the conditioned parameters:
       $$ \Phi(\mathbf{x}) = \phi_{n-1} \circ \phi_{n-2} \circ \dots \circ \phi_0(\mathbf{x}) $$
       where each layer $\phi_i$ is defined as:
       $$ \phi_i(\mathbf{x}_i) = \sin(\gamma_i \cdot (\mathbf{W}_i \mathbf{x}_i + \mathbf{b}_i) + \beta_i) $$
       Here, $\mathbf{x}_i$ is the input to layer $i$, $\mathbf{W}_i \in \mathbb{R}^{N_i \times M_i}$ is the weight matrix, $\mathbf{b}_i \in \mathbb{R}^{N_i}$ is the bias, $\gamma_i$ is the scalar frequency, and $\beta_i$ is the scalar phase shift [S3].
    b. Compute density $\sigma(\mathbf{x})$:
       $$ \sigma(\mathbf{x}) = \mathbf{W}_\sigma \Phi(\mathbf{x}) + \mathbf{b}_\sigma $$
       where $\mathbf{W}_\sigma$ and $\mathbf{b}_\sigma$ are additional weight and bias parameters [S3].
    c. Compute color $\mathbf{c}(\mathbf{x}, \mathbf{d})$:
       $$ \mathbf{c}(\mathbf{x}, \mathbf{d}) = \mathbf{W}_c \phi_c \left( [\Phi(\mathbf{x}), \mathbf{d}]^T \right) + \mathbf{b}_c $$
       where $[\Phi(\mathbf{x}), \mathbf{d}]^T$ denotes the concatenation of the feature vector and viewing direction, and $\mathbf{W}_c, \mathbf{b}_c$ are additional weight and bias parameters [S3].
4.  **Neural Volume Rendering:** Cast rays from camera origin $\mathbf{o}$ with direction $\mathbf{d}$ (derived from pose $\xi$) [S3]. Sample points $\mathbf{x}_i$ along the ray [S3]. Compute pixel color $C(\mathbf{r})$ using the standard volumetric rendering equation:
    $$ C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $\delta_i$ is the distance between adjacent samples along the ray [G].
5.  **Adversarial Training:**
    a. Generate a fake image $I_{fake}$ using steps 1-4 [S3].
    b. Sample a real image $I_{real}$ from the dataset [S3].
    c. Compute adversarial loss using the Discriminator $D$ on both $I_{fake}$ and $I_{real}$ [S3].
    d. Update Generator (Mapping Network, SIREN weights, Heads) and Discriminator weights via backpropagation [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def relu(x):
    return np.maximum(0.0, x)

def sin(x):
    return np.sin(x)

def concat(a, b, axis=0):
    return np.concatenate([a, b], axis=axis)

def ones(shape):
    return np.ones(shape)

def mapping_network(z, weights):
    """Simple ReLU MLP mapping z to SIREN parameters [S3]."""
    h = z
    for W, b in weights[:-1]:
        h = relu(W @ h + b)
    params = weights[-1][0] @ h + weights[-1][1]
    num_layers = len(weights) - 1
    return params[:num_layers], params[num_layers:]

def siren_layer(x, W, b, gamma, beta):
    """SIREN layer with FiLM conditioning [S3]."""
    return sin(gamma * (W @ x + b) + beta)

def evaluate_radiance_field(z, x, mapping_weights, siren_weights, density_weights, color_weights):
    """Evaluates density and feature vector for a given latent and 3D point [S3]."""
    gammas, betas = mapping_network(z, mapping_weights)
    x_curr = x
    for i in range(len(siren_weights)):
        W_i, b_i = siren_weights[i]
        x_curr = siren_layer(x_curr, W_i, b_i, gammas[i], betas[i])
    Phi_x = x_curr
    W_sigma, b_sigma = density_weights
    sigma = W_sigma @ Phi_x + b_sigma
    return sigma, Phi_x

def evaluate_color(Phi_x, d, color_weights):
    """Computes color from features and viewing direction [S3]."""
    W_c, b_c = color_weights
    input_vec = concat(Phi_x, d, axis=0)
    c = relu(W_c @ input_vec + b_c) # [G] Standard activation for color head
    return c

def render_ray(z, camera_origin, camera_direction, near, far, num_samples, mapping_weights, siren_weights, density_weights, color_weights):
    """Renders a single ray using volumetric integration [S3]."""
    # Uniform sampling along ray
    t = np.linspace(near, far, num_samples)
    points = camera_origin + t[:, np.newaxis] * camera_direction
    # Evaluate network at each sample point
    sigmas = np.zeros(num_samples)
    colors = np.zeros((num_samples, 3))
    for i in range(num_samples):
        sigma_i, Phi_i = evaluate_radiance_field(z, points[i], mapping_weights, siren_weights, density_weights, color_weights)
        sigmas[i] = sigma_i
        colors[i] = evaluate_color(Phi_i, camera_direction, color_weights)
    # Volume rendering
    deltas = np.diff(t, prepend=near) # distance between samples
    alphas = 1.0 - np.exp(-sigmas * deltas)
    transmittances = ones(num_samples)
    for i in range(1, num_samples):
        transmittances[i] = transmittances[i-1] * (1.0 - alphas[i-1])
    pixel_color = np.sum(transmittances * alphas[:, np.newaxis] * colors, axis=0)
    return pixel_color
```

**Parameters:**
*   $\mathbf{z}$: Latent noise vector, dimension $D$ (e.g., 512) [S3].
*   $\gamma_i$: Frequency parameter for the sine activation in layer $i$, output by the mapping network [S3].
*   $\beta_i$: Phase shift parameter for the sine activation in layer $i$, output by the mapping network [S3].
*   $\mathbf{W}_i, \mathbf{b}_i$: Weights and biases of the SIREN layers [S3].
*   $\mathbf{W}_\sigma, \mathbf{b}_\sigma$: Weights and biases of the density head [S3].
*   $\mathbf{W}_c, \mathbf{b}_c$: Weights and biases of the color head [S3].
*   Typical values for frequencies $\gamma_i$ are not explicitly fixed in the text but are learned via the mapping network [S3].

**Edge Cases and Pitfalls:**
*   **Local Overfitting:** SIREN networks are prone to local overfitting to the last batch if sufficient coverage of the 3D space is not maintained during training [S3]. This is a key reason why pi-GAN does not use a patch-based discriminator (unlike GRAF) [S3].
*   **Rendering Coverage:** The quality of the generated image depends on the density field being well-defined along the sampled rays. If the latent code $\mathbf{z}$ produces a sparse or degenerate density field, the rendering may be black or noisy [G].

## Subtopics

### GRAF
The predecessor to pi-GAN. Uses concatenation-based conditioning of a NeRF on latent codes. pi-GAN improves upon this with FiLM conditioning and SIREN. GRAF

### Generative Latent Optimization (GLO)
Generative Latent Optimization (GLO) jointly optimizes latent codes with a scene model to reconstruct images [S1]. It is not a generative model in the GAN sense [S1]. [Generative Latent Optimization](11963-generative-latent-optimization.md)

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive due to the need to evaluate the SIREN network for every sample along every ray during every iteration, combined with the adversarial training loop [S3]. Progressive growing helps accelerate training [S3].
*   **Memory Complexity:** The SIREN network stores weights for all layers [S3].
*   **Measured Performance:** Achieved state-of-the-art results on CelebA, Cats, and CARLA datasets for 3D-aware image synthesis [S3]. Outperformed GRAF [S1, S3].
*   **Strengths:** High-quality, view-consistent image synthesis; interpretable 3D proxy shapes can be extracted via marching cubes [S3]; unconditional generation from a simple noise vector [S3].
*   **Limitations:** SIREN is prone to local overfitting if spatial coverage is insufficient [S3]; not suitable for complex, multi-object scenes without extension (like GIRAFFE) [S4].
*   **When to use:** When high-fidelity, 3D-consistent image generation is required from unposed 2D images, and interpretability of the 3D shape is beneficial [S3].

## Background
pi-GAN (Periodic Implicit Generative Adversarial Networks) was developed by Chan et al. in December 2020, approximately three months after the introduction of GRAF [S1]. It was proposed as a generative approach to learning radiance field representations from unlabeled 2D images, aiming to synthesize high-quality view-consistent images without explicit 3D supervision [S3]. The method leverages SIREN (Sinusoidal Representation Networks) [SMB* 20] as the backbone for the implicit radiance field, replacing the standard ReLU activations with periodic sine activations [S1, S3]. It introduces a StyleGAN-inspired mapping network to condition the SIREN via FiLM (Feature-wise Linear Modulation) [S3], and employs a progressive growing strategy for the discriminator to stabilize training [S3]. The method achieved state-of-the-art results on several datasets and demonstrated the ability to extract interpretable 3D proxy shapes [S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] pi-GAN: Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis, https://doi.org/10.1109/cvpr46437.2021.00574, fetched 2026-10-26
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
