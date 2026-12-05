# pi-GAN

Also called: 3D Generative Adversarial Models (GANs), GRAF / pi-GAN, Periodic Implicit Generative Adversarial Networks

## Overview
pi-GAN is a generative adversarial network that learns an unconditional 3D-aware image synthesis model by embedding a conditional neural radiance field (NeRF) within a GAN framework [S2, unofficial][S3]. It solves the problem of synthesizing photorealistic, view-consistent images from unposed 2D data by conditioning a SIREN-based implicit radiance field on a latent noise vector using Feature-wise Linear Modulation (FiLM) [S3]. It distinguishes itself from its sibling GRAF by replacing concatenation-based conditioning with a StyleGAN-inspired mapping network for FiLM conditioning and employing a progressive growing strategy for the discriminator, which yields superior image quality and stability [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A latent noise vector $\mathbf{z}$ sampled from a prior distribution (typically standard normal $\mathcal{N}(0, I)$) and a camera pose $\boldsymbol{\xi}$ (defined by origin $\mathbf{o}$ and viewing direction $\mathbf{d}$) [S3].
*   **Output:** A 2D RGB image $\mathbf{C}$ rendered from the camera pose $\boldsymbol{\xi}$ [S3].

**Data Structures:**
1.  **Mapping Network ($M$):** A Multi-Layer Perceptron (MLP) with ReLU activations [S3].
    *   Input: Latent vector $\mathbf{z} \in \mathbb{R}^{d_z}$.
    *   Output: A sequence of frequency parameters $\{\gamma_i\}$ and phase shift parameters $\{\beta_i\}$ for each layer $i$ of the SIREN backbone [S3].
2.  **SIREN Backbone ($\Phi$):** A periodic implicit radiance field representation [S3].
    *   Input: 3D coordinate $\mathbf{x} \in \mathbb{R}^3$.
    *   Internal State: Layer-wise weights $\mathbf{W}_i$, biases $\mathbf{b}_i$, and conditioned parameters $\gamma_i, \beta_i$ [S3].
    *   Output: Feature vector $\Phi(\mathbf{x}) \in \mathbb{R}^{N_{n-1}}$, where $N_{n-1}$ is the output dimension of the final layer [S3].
3.  **Density Head:**
    *   Input: $\Phi(\mathbf{x})$.
    *   Parameters: $\mathbf{W}_\sigma, \mathbf{b}_\sigma$ [S3].
    *   Output: Density $\sigma(\mathbf{x}) \in \mathbb{R}$ [S3].
4.  **Color Head:**
    *   Input: Concatenation $[\Phi(\mathbf{x}), \mathbf{d}]^T \in \mathbb{R}^{N_{n-1} + 3}$.
    *   Parameters: $\mathbf{W}_c, \mathbf{b}_c$ [S3].
    *   Output: Color $\mathbf{c}(\mathbf{x}, \mathbf{d}) \in \mathbb{R}^3$ [S3].
5.  **Discriminator ($D$):** A convolutional neural network (CNN) that takes a 2D image as input and outputs a scalar real/fake score [S3].

**Numbered Steps:**

1.  **Latent Sampling:** Sample a latent vector $\mathbf{z}$ from the prior distribution $p_z$ [S2, unofficial][S3].
2.  **Conditioning (Mapping):** Pass $\mathbf{z}$ through the Mapping Network $M$ to obtain the modulation parameters for the SIREN layers:
    $$ \{\gamma_i, \beta_i\}_{i=0}^{n-1} = M(\mathbf{z}) $$
    where $n$ is the number of layers in the SIREN backbone [S3].
3.  **Radiance Field Evaluation:** For a given 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$:
    a. Compute the SIREN backbone output $\Phi(\mathbf{x})$ using the conditioned parameters:
    $$ \Phi(\mathbf{x}) = \phi_{n-1} \circ \phi_{n-2} \circ \dots \circ \phi_0(\mathbf{x}) $$
    $$ \phi_i(\mathbf{x}_i) = \sin(\gamma_i \cdot (\mathbf{W}_i \mathbf{x}_i + \mathbf{b}_i) + \beta_i) $$
    where $\mathbf{x}_0 = \mathbf{x}$, $\mathbf{x}_i = \phi_{i-1}(\mathbf{x}_{i-1})$, $\mathbf{W}_i \in \mathbb{R}^{N_i \times M_i}$, and $\mathbf{b}_i \in \mathbb{R}^{N_i}$ [S3].
    b. Compute density $\sigma(\mathbf{x})$:
    $$ \sigma(\mathbf{x}) = \mathbf{W}_\sigma \Phi(\mathbf{x}) + \mathbf{b}_\sigma $$
    c. Compute color $\mathbf{c}(\mathbf{x}, \mathbf{d})$:
    $$ \mathbf{c}(\mathbf{x}, \mathbf{d}) = \mathbf{W}_c \phi_c \left( [\Phi(\mathbf{x}), \mathbf{d}]^T \right) + \mathbf{b}_c $$
    where $\phi_c$ is typically a ReLU activation (implied by standard MLP heads in this context, though not explicitly named, the structure is affine + bias) [S3].
4.  **Neural Volume Rendering:** Cast rays from camera origin $\mathbf{o}$ with direction $\mathbf{d}$ defined by pose $\boldsymbol{\xi}$ [S3]. For each ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, sample points $t_k$ within near/far bounds $[t_n, t_f]$ [S3]. Compute pixel color $\mathbf{C}$ using the standard volume rendering equation:
    $$ \mathbf{C}(\mathbf{r}) = \sum_{k=1}^K T_k \alpha_k \mathbf{c}(\mathbf{r}(t_k), \mathbf{d}) $$
    where $\alpha_k = 1 - \exp(-\sigma_k \delta_k)$, $T_k = \exp\left(-\sum_{j=1}^{k-1} \sigma_j \delta_j\right)$, $\sigma_k = \sigma(\mathbf{r}(t_k))$, and $\delta_k = t_{k} - t_{k-1}$ [S3]. (Note: The integral form from the parent article is discretized here as per standard NeRF rendering practices cited in [S3]).
5.  **Adversarial Training:**
    a. Generate a fake image $\mathbf{I}_{fake}$ using steps 1-4 [S3].
    b. Pass $\mathbf{I}_{fake}$ and real images $\mathbf{I}_{real}$ to the Discriminator $D$ [S3].
    c. Compute adversarial loss (e.g., WGAN-GP or standard GAN loss) and update Generator (Mapping Network, SIREN weights, Heads) and Discriminator weights [S3].
6.  **Progressive Growing:** A progressive growing strategy is used during training to accelerate training and offset the increased computational complexity of 3D GANs [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SIRENLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x, gamma, beta):
        # x: (..., in_features)
        # gamma, beta: (..., out_features) - conditioned parameters
        out = self.linear(x)
        return torch.sin(gamma * out + beta)

class MappingNetwork(nn.Module):
    def __init__(self, z_dim, siren_dims, hidden_dim=512):
        super().__init__()
        layers = []
        layers.append(nn.Linear(z_dim, hidden_dim))
        layers.append(nn.ReLU())
        total_params = sum(d * 2 for d in siren_dims)
        layers.append(nn.Linear(hidden_dim, total_params))
        self.net = nn.Sequential(*layers)
        self.siren_dims = siren_dims

    def forward(self, z):
        out = self.net(z)
        params = []
        offset = 0
        for dim in self.siren_dims:
            gamma = out[:, offset:offset+dim]
            beta = out[:, offset+dim:offset+2*dim]
            params.append((gamma, beta))
            offset += 2 * dim
        return params

class PiGANGenerator(nn.Module):
    def __init__(self, z_dim, siren_dims, feature_dim=256):
        super().__init__()
        self.mapping = MappingNetwork(z_dim, siren_dims)
        self.siren_dims = siren_dims
        
        self.backbone_layers = nn.ModuleList()
        for i, dim in enumerate(siren_dims):
            in_dim = siren_dims[i-1] if i > 0 else 3
            self.backbone_layers.append(SIRENLayer(in_dim, dim))
            
        self.density_head = nn.Linear(siren_dims[-1], 1)
        
        self.color_head = nn.Sequential(
            nn.Linear(siren_dims[-1] + 3, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 3)
        )

    def forward(self, z, xyz, d):
        params = self.mapping(z)
        x = xyz
        for i, layer in enumerate(self.backbone_layers):
            gamma, beta = params[i]
            gamma_exp = gamma.unsqueeze(1).expand(-1, xyz.shape[1], -1)
            beta_exp = beta.unsqueeze(1).expand(-1, xyz.shape[1], -1)
            x = layer(x, gamma_exp, beta_exp)
            
        sigma = self.density_head(x).squeeze(-1)
        concat = torch.cat([x, d], dim=-1)
        c = self.color_head(concat)
        return sigma, c

def render_ray(ray_o, ray_d, sigma, c, n_samples):
    t = torch.linspace(0, 1, n_samples) * 2.0
    points = ray_o.unsqueeze(0) + t.unsqueeze(1) * ray_d.unsqueeze(0)
    deltas = t[1:] - t[:-1]
    delta_inf = 1e10
    deltas = torch.cat([deltas, delta_inf], dim=0)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.cat([torch.ones(1), 1.0 - alpha + 1e-10], dim=0)[:-1], dim=0)
    weights = alpha * T
    color = torch.sum(weights.unsqueeze(-1) * c, dim=0)
    return color

def train_step(generator, discriminator, real_images, z, ray_o, ray_d, optimizer_g, optimizer_d):
    n_samples = 128
    t_vals = torch.linspace(0, 1, n_samples).to(z.device)
    t_vals = t_vals.unsqueeze(0).expand(ray_o.shape[0], -1)
    points = ray_o.unsqueeze(1) + t_vals.unsqueeze(2) * ray_d.unsqueeze(1)
    directions = ray_d.unsqueeze(1).expand(-1, n_samples, -1)
    
    sigma, c = generator(z, points, directions)
    
    fake_images = []
    for i in range(ray_o.shape[0]):
        img = render_ray(ray_o[i], ray_d[i], sigma[i], c[i], n_samples)
        fake_images.append(img)
    fake_images = torch.stack(fake_images)
    
    d_real = discriminator(real_images)
    d_fake = discriminator(fake_images.detach())
    
    # Adversarial Loss computation omitted for brevity
    optimizer_g.zero_grad()
    # ... compute gen loss ...
    optimizer_g.step()
    
    optimizer_d.zero_grad()
    # ... compute disc loss ...
    optimizer_d.step()
```

**Parameters:**
*   $\mathbf{z}$: Latent vector dimension. Not given in the sources.
*   SIREN Layers: Number of layers and hidden dimensions are hyperparameters; typical SIREN architectures use 4-8 layers with hidden size 256-512 [S3].
*   Progressive Growing: Resolution starts low and grows to target resolution to accelerate training [S3].

**Edge Cases and Pitfalls:**
*   **Local Overfitting:** SIREN networks are prone to local overfitting to the last batch if sufficient coverage of the 3D space is not maintained during training [S3]. This is a key reason why pi-GAN avoids the patch-based discriminator used in GRAF, opting instead for a global convolutional discriminator [S3].
*   **Ray Sampling:** Insufficient sampling along rays can lead to aliasing or inaccurate density estimation, affecting the quality of the rendered image and the stability of the GAN training [S3].

## Subtopics

### GRAF
The predecessor to pi-GAN. It uses a conditional NeRF with concatenation-based conditioning of shape and appearance codes. pi-GAN improves upon GRAF by using FiLM conditioning and progressive growing. [GRAF](8658-graf.md)

### StyleNeRF
Uses style-based conditioning but typically for style transfer or specific attribute manipulation rather than unconditional generation via GANs. [StyleNeRF](8659-stylenerf.md)

### HyperNeRFGAN
Uses a hypernetwork to generate NeRF parameters, offering a different approach to conditional generation compared to direct FiLM modulation of a SIREN. [HyperNeRFGAN](8765-hypernerfgan.md)

### Latent-NeRF
Optimizes latent codes jointly with the NeRF parameters for reconstruction, rather than learning a generative prior via GANs. [Latent-NeRF](9110-latent-nerf.md)

### GIRAFFE
Extends the generative NeRF concept by using compositional neural feature fields to disentangle objects and backgrounds, allowing for more complex scene composition. [GIRAFFE](11360-giraffe.md)

### Generative Latent Optimization (GLO)
Optimizes latent codes to match real images, but is not a generative model in the GAN sense (no discriminator, no prior sampling) [S1]. [GLO](11963-generative-latent-optimization.md)

### Adversarial Training (GAN)
The underlying training framework used by pi-GAN. [Adversarial Training (GAN)](14030-adversarial-training-gan.md)

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive due to the 3D nature of the radiance field and the need for volume rendering per image. Progressive growing helps mitigate this by starting with lower resolutions [S3].
*   **Memory Complexity:** High memory usage due to storing the SIREN parameters and the need to evaluate the network at many sample points along rays for each pixel [S3].
*   **Measured Performance:** Achieved state-of-the-art results on CelebA, Cats, and CARLA datasets at the time of publication [S3]. Outperformed GRAF in image quality [S1].
*   **Strengths:** High-quality, view-consistent image synthesis; interpretable 3D proxy shapes can be extracted via marching cubes [S3].
*   **Limitations:** Limited to simple objects (as noted in [S4]); SIREN training can be unstable without careful conditioning and coverage [S3].
*   **When to Use:** When high-fidelity, 3D-aware image generation from unposed 2D data is required, and computational resources allow for GAN training of implicit representations [G].
*   **When Not to Use:** For complex scenes with many objects or occlusions (better handled by compositional models like GIRAFFE); when training stability is a primary concern without careful tuning [G].

## Background
pi-GAN (Periodic Implicit Generative Adversarial Networks) was developed by Chan et al. in December 2020, approximately three months after the introduction of GRAF [S1]. It was proposed as a generative approach to learning radiance field representations from unlabeled 2D images, aiming to synthesize high-quality, view-consistent images [S3]. The method leverages SIREN (Sinusoidal Representation Networks) for the implicit radiance field and StyleGAN-inspired FiLM conditioning [S3]. It achieved state-of-the-art results on several datasets and demonstrated the ability to extract interpretable 3D proxy shapes [S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] pi-GAN: Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis, https://doi.org/10.1109/cvpr46437.2021.00574, fetched 2026-10-26
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
