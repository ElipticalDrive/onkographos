# pi-GAN

Also called: Periodic Implicit Generative Adversarial Networks, 3D Generative Adversarial Models (GANs), GRAF / pi-GAN

## Overview
pi-GAN is a generative adversarial network that learns an unconditional 3D-aware image synthesis model by embedding a periodic implicit radiance field (parameterized by a SIREN network) within a GAN framework [S3]. It solves the problem of synthesizing high-quality, view-consistent images from unposed 2D data without requiring explicit 3D supervision [S3]. It distinguishes itself from its sibling GRAF by replacing concatenation-based latent conditioning with a StyleGAN-inspired mapping network that uses Feature-wise Linear Modulation (FiLM) to condition the SIREN layers, and by employing a progressive growing strategy for the discriminator [S3].

## How it works
### Inputs and Outputs
*   **Inputs:** A batch of unposed 2D images, a latent noise vector $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and a camera pose $\xi$ (defined by origin $\mathbf{o}$ and direction $\mathbf{d}$) [S2, unofficial][S3].
*   **Outputs:** A synthesized 2D image $\mathbf{I}_{syn}$ and discriminator scores for real and generated images [S3].

### Data Structures
The core data structure is the **Conditioned SIREN Radiance Field** [S3]. It consists of:
1.  **Mapping Network:** A ReLU MLP that maps $\mathbf{z} \in \mathbb{R}^d$ to modulation parameters [S3].
2.  **SIREN Backbone:** A sequence of layers $\phi_i$ with sinusoidal activations [S3].
3.  **Density Head:** A linear layer mapping SIREN output to density $\sigma$ [S3].
4.  **Color Head:** A linear layer mapping concatenated SIREN output and viewing direction to color $\mathbf{c}$ [S3].

### Numbered Steps

1.  **Latent Mapping:** Sample $\mathbf{z}$ from a standard normal distribution. Pass $\mathbf{z}$ through the Mapping Network (a ReLU MLP) to produce frequency parameters $\gamma_i$ and phase shift parameters $\beta_i$ for each layer $i$ of the SIREN [S3].
2.  **Radiance Field Construction:** Construct the implicit radiance field using the conditioned SIREN backbone $\Phi(\mathbf{x})$ [S3]:
    $$ \Phi(\mathbf{x}) = \phi_{n-1} \circ \phi_{n-2} \circ \dots \circ \phi_0(\mathbf{x}) $$
    where each layer $\phi_i$ is defined as:
    $$ \phi_i(\mathbf{x}_i) = \sin(\gamma_i \cdot (\mathbf{W}_i \mathbf{x}_i + \mathbf{b}_i) + \beta_i) $$
    Here, $\mathbf{W}_i \in \mathbb{R}^{N_i \times M_i}$ is the weight matrix, $\mathbf{b}_i \in \mathbb{R}^{N_i}$ is the bias, $\mathbf{x}_i \in \mathbb{R}^{M_i}$ is the input to layer $i$, $\gamma_i$ is the element-wise frequency multiplier, and $\beta_i$ is the element-wise phase shift [S3].
3.  **Density and Color Prediction:** Compute density $\sigma(\mathbf{x})$ and view-dependent color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ using the SIREN output $\Phi(\mathbf{x})$ [S3]:
    $$ \sigma(\mathbf{x}) = \mathbf{W}_\sigma \Phi(\mathbf{x}) + \mathbf{b}_\sigma $$
    $$ \mathbf{c}(\mathbf{x}, \mathbf{d}) = \mathbf{W}_c \phi_c \left( [\Phi(\mathbf{x}), \mathbf{d}]^T \right) + \mathbf{b}_c $$
    where $\mathbf{W}_\sigma, \mathbf{b}_\sigma$ are density head parameters, $\mathbf{W}_c, \mathbf{b}_c$ are color head parameters, and $\phi_c$ is the activation function for the color head (typically ReLU) [G].
4.  **Neural Volume Rendering:** Cast rays from camera origin $\mathbf{o}$ with direction $\mathbf{d}$ through the volume. Sample points $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ at depths $t \in [t_n, t_f]$ [G]. Compute pixel color $\mathbf{C}$ using standard volume rendering equation [S3]:
    $$ \mathbf{C}(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}(\mathbf{r}(t_i), \mathbf{d}) $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$, and $\delta_i = t_{i+1} - t_i$ [G].
5.  **Adversarial Training:** Feed the rendered image $\mathbf{I}_{syn}$ and real images $\mathbf{I}_{real}$ into a traditional convolutional discriminator $D$ [S3]. Update generator and discriminator parameters to minimize adversarial loss [S3].
6.  **Progressive Growing:** During training, progressively increase the resolution of the discriminator and generator to stabilize training and offset computational complexity [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MappingNetwork(nn.Module):
    def __init__(self, latent_dim, hidden_dim, num_layers, num_siren_layers):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(latent_dim, hidden_dim))
            layers.append(nn.ReLU())
            latent_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.gamma_head = nn.Linear(hidden_dim, num_siren_layers)
        self.beta_head = nn.Linear(hidden_dim, num_siren_layers)

    def forward(self, z):
        h = self.mlp(z)
        return self.gamma_head(h), self.beta_head(h)

class SIRENLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.linear.weight.data.uniform_(-1 / in_features, 1 / in_features)
        self.linear.bias.data.uniform_(-1 / in_features, 1 / in_features)

    def forward(self, x, gamma, beta):
        return torch.sin(gamma * self.linear(x) + beta)

class PiGANGenerator(nn.Module):
    def __init__(self, latent_dim, siren_hidden_dim, num_siren_layers):
        super().__init__()
        self.mapping = MappingNetwork(latent_dim, siren_hidden_dim, num_layers=8, num_siren_layers=num_siren_layers)
        self.siren_layers = nn.ModuleList()
        for i in range(num_siren_layers):
            in_f = siren_hidden_dim if i > 0 else 3
            self.siren_layers.append(SIRENLayer(in_f, siren_hidden_dim))
        self.density_head = nn.Linear(siren_hidden_dim, 1)
        self.color_head = nn.Linear(siren_hidden_dim + 3, 3)

    def query(self, x, gamma, beta):
        h = x
        for i, layer in enumerate(self.siren_layers):
            g = gamma[:, i].unsqueeze(1)
            b = beta[:, i].unsqueeze(1)
            h = layer(h, g, b)
        return h

    def forward(self, z, cam_poses, t_vals):
        gamma, beta = self.mapping(z)
        o = cam_poses[:, :3].unsqueeze(1)
        d = cam_poses[:, 3:].unsqueeze(1)
        pts = o + d * t_vals.unsqueeze(0)
        d_rep = d.expand(-1, pts.shape[1], -1)
        phi_x = self.query(pts, gamma, beta)
        sigma = self.density_head(phi_x).squeeze(-1)
        concat = torch.cat([phi_x, d_rep], dim=-1)
        c = self.color_head(concat)
        return sigma, c

def volume_render(sigma, c, t_vals):
    deltas = t_vals[1:] - t_vals[:-1]
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.exp(-sigma * deltas), dim=1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    weights = alpha * T
    color = torch.sum(weights.unsqueeze(-1) * c, dim=1)
    return color

def train_step(generator, discriminator, real_images, cam_poses, z, t_vals):
    sigma, c = generator(z, cam_poses, t_vals)
    gen_images = volume_render(sigma, c, t_vals)
    d_real = discriminator(real_images)
    d_gen = discriminator(gen_images.detach())
    d_loss = F.softplus(d_gen) + F.softplus(-d_real)
    g_loss = F.softplus(-d_gen)
    return d_loss, g_loss
```

### Parameters
*   **$\gamma_i$ (Frequency):** Output by the mapping network for layer $i$. Controls the oscillation frequency of the sine activation [S3].
*   **$\beta_i$ (Phase Shift):** Output by the mapping network for layer $i$. Controls the phase shift of the sine activation [S3].
*   **Camera Pose $\xi$:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$. Arbitrary poses can be used at test time [S3].
*   **Near/Far Bounds ($t_n, t_f$):** Not given in the sources. Standard volume rendering uses depth bounds for sampling [G].

### Edge Cases and Pitfalls
*   **Local Overfitting:** SIREN networks are prone to local overfitting to the last batch if sufficient coverage of the space is not maintained. This is why pi-GAN does not use a patch-based discriminator (unlike GRAF), but instead uses a traditional convolutional discriminator [S3].
*   **Representation Expressiveness:** Simple MLPs may lack expressiveness, leading to view-inconsistent rendering. The use of SIREN and FiLM conditioning addresses this [S3].

## Subtopics

### GRAF
The predecessor to pi-GAN. Uses concatenation-based conditioning of a NeRF on latent codes. pi-GAN improves upon GRAF by using FiLM conditioning and progressive growing [S2, unofficial][S3].

### StyleNeRF
Uses style-based conditioning but focuses on style transfer rather than unconditional generative modeling from unposed images [G].

### GIRAFFE
Extends the generative radiance field concept by using compositional neural feature fields for disentanglement of objects and backgrounds [S4].

## Operating characteristics
*   **Time Complexity:** Training is computationally expensive due to the 3D nature of the GAN and volume rendering. Progressive growing helps mitigate this [S3].
*   **Memory Complexity:** High, as it stores a dense 3D implicit representation (SIREN) and requires ray marching for rendering [S3].
*   **Performance:** Achieved state-of-the-art results on CelebA, Cats, and CARLA datasets at the time of publication [S3]. Outperformed GRAF [S1].
*   **Strengths:** High-quality 3D-aware image synthesis; interpretable 3D proxy shapes can be extracted via marching cubes [S3].
*   **Limitations:** Computational cost; SIREN sensitivity to batch coverage [S3].

## Background
pi-GAN (Periodic Implicit Generative Adversarial Networks) was developed by Chan et al. in December 2020, approximately three months after the introduction of GRAF [S1]. It was proposed to address the limitations of GRAF, specifically by introducing a more expressive FiLM-based conditioning scheme and a progressive growing strategy for the discriminator [S3]. The method leverages SIREN (Sinusoidal Representation Networks) for the implicit radiance field, which allows for high-frequency detail representation [S3]. It is used for unsupervised 3D representation learning from 2D images [S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] pi-GAN: Periodic Implicit Generative Adversarial Networks for 3D-Aware Image Synthesis, https://doi.org/10.1109/cvpr46437.2021.00574, fetched 2026-10-26
[S4] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
