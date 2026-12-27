# Hierarchical Latent Diffusion Models

Also called: Global Latent Diffusion Model, NF-LDM

## Overview
Hierarchical Latent Diffusion Models (H-LDM) are generative models that fit a diffusion process to a compressed, hierarchical latent representation of 3D scene voxels to generate novel 3D scenes [S1]. Unlike standard diffusion models that operate on raw data, this method operates in the latent space produced by a Latent Voxel Auto-Encoder, focusing generative capacity on core scene structures rather than extraneous details [S1]. It sets itself apart from sibling methods by decomposing the scene into three distinct latent types (global, coarse, and fine) and training separate conditional Denoising Diffusion Models (DDMs) for each, enabling the generation of complex open-world 3D scenes with texture and geometry [S1].

## How it works
The method consists of four main phases: compression, decomposition, diffusion training, and decoding [S1].

### Inputs and Outputs
*   **Input:** Explicit voxel grids representing density and features, derived from a Scene Auto-Encoder. For the global model, inputs also include camera trajectory information (flattened 1D) [S1].
*   **Output:** A neural field represented as density and feature voxel grids, which can be rendered to any viewpoint [S1].

### Data Structures
The scene voxels are decomposed into a tri-latent representation: a 1D global latent, a 3D coarse latent, and a 2D fine latent [S1]. The specific voxel dimensions depend on the dataset: $32 \times 128 \times 128$ ($Z \times X \times Y$) for VizDoom, Replica, and Carla, with varying physical voxel sizes per dataset [S1]. AVD uses non-uniform voxel sizes [S1].

### Algorithm Steps
1.  **Compression:** Compress the explicit voxel grids into the set of latent representations ($g, c, f$) using the trained latent-autoencoder [S1].
2.  **Decomposition:** The latent-autoencoder explicitly decomposes the scene voxels into the 3D coarse latent, 2D fine latent, and 1D global latent [S1].
3.  **Diffusion Training:** Train separate conditional DDMs on the tri-latent representation to model the distribution and generate novel latents [S1].
    *   **Global Model ($\psi_g$):** Trained on the global latent $g$ and camera trajectory [S1].
    *   **Coarse/Fine Models:** Trained on $c$ and $f$ respectively (conditional on global context) [S1].
4.  **Sampling:** Sample the latents from the trained diffusion models [S1].
5.  **Decoding:** Decode the sampled latents back into a neural field (density and feature voxel grids) using the decoder from the Latent Voxel Auto-Encoder [S1].

### Formulas

**Diffusion Objective:**
The DDMs are trained with denoising score matching to model the data distribution $q(x_0)$ [S1]. The loss function is:

$$
\mathbb {E}_{x \sim q(x_0), t \sim p_{t}, \epsilon \sim \mathcal {N}(\mathbf {0}, \mathbf {I})} \left [\Vert y - \psi (x_t; t) \Vert _2^2 \right ]
$$

Where:
*   $x_t = \alpha_t x + \sigma_t \epsilon$ is the diffused input at time step $t$ [S1].
*   $\psi$ is the neural network model (e.g., $\psi_g$) [S1].
*   The target $y$ is defined as $v = \alpha_t \epsilon - \sigma_t x$ [S1]. This target is used instead of raw noise $\epsilon$ to demonstrate faster convergence [S1].
*   $t$ is the time step [S1].

**Noise Schedule:**
A variance-preserving noise schedule is used [S1]:
$$
\sigma_t^2 = 1 - \alpha_t^2
$$
The time distribution is uniform discrete: $p_t \sim U\{0, 1000\}$ [S1].

### Global Latent Diffusion Model Architecture ($\psi_g$)
The global model $\psi_g$ is implemented using linear blocks with residual connections and timestep embedding, forming a 1D analogous version of a 2D U-Net [S1].

**Linear Block:**
Each linear block processes input $x$ and timestep embedding $t_{emb}$ as follows [S1]:

$$
\begin{split}
h &= \text{linear}(x) \\
h_{emb} &= \text{linear}(t_{emb}) \\
h &= h + h_{emb} \\
h &= \text{linear}(h) \\
\text{return } & \text{linear}(x) + h
\end{split}
$$

**U-Net Connectivity:**
The model consists of $N$ such linear blocks [S1]. The inputs to the second half of the linear blocks are the concatenation of the previous block’s output and the output of the corresponding first half of the linear block in a U-Net fashion [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

class TimestepEmbedding(nn.Module):
    """Standard sinusoidal timestep embedding following [60]."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.dim % 2 == 1:
            emb = nn.functional.pad(emb, (0, 1))
        return emb

class LinearBlock(nn.Module):
    """Implements Eq. 9: residual block with timestep embedding."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(in_dim, out_dim)
        self.timestep_linear = nn.Linear(out_dim, out_dim)
        self.act = nn.ReLU()
    def forward(self, x, t_emb):
        h = self.act(self.linear1(x))
        h_emb = self.timestep_linear(t_emb)
        h = h + h_emb
        h = self.act(self.linear2(h))
        return self.linear3(x) + h

class GlobalLatentDiffusionModel(nn.Module):
    """Global Latent Diffusion Model (ψg) with U-Net connectivity [S1]."""
    def __init__(self, latent_dim, trajectory_dim, num_blocks, channel_dim):
        super().__init__()
        self.input_dim = latent_dim + trajectory_dim
        self.num_blocks = num_blocks
        self.input_proj = nn.Linear(self.input_dim, channel_dim)
        self.timestep_embedder = TimestepEmbedding(channel_dim)
        self.timestep_proj = nn.Linear(channel_dim, channel_dim)
        # Split blocks into encoder and decoder halves
        half = num_blocks // 2
        self.encoder_blocks = nn.ModuleList([LinearBlock(channel_dim, channel_dim) for _ in range(half)])
        self.decoder_blocks = nn.ModuleList([LinearBlock(channel_dim, channel_dim) for _ in range(half)])
        self.output_proj = nn.Linear(channel_dim, latent_dim)

    def forward(self, x, t):
        h = self.input_proj(x)
        t_emb = self.timestep_proj(self.timestep_embedder(t))
        # Encoder path
        skips = []
        for block in self.encoder_blocks:
            h = block(h, t_emb)
            skips.append(h)
        # Decoder path with U-Net skip connections [S1]
        for i, block in enumerate(self.decoder_blocks):
            # Concatenate previous block's output and corresponding first half output
            h = torch.cat([h, skips.pop()], dim=1)
            h = block(h, t_emb)
        return self.output_proj(h)
```

### Parameters
Typical hyperparameters for the Global Latent Diffusion Model $\psi_g$ are provided in Table 9 of [S1]:

| Dataset | Global Latent Dim | Trajectory Dim | Linear Blocks | Channel Dim | Learning Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| VizDoom | 128 | 200 | 10 | 2048 | 5e-05 |
| Replica | 128 | 400 | 10 | 2048 | 5e-05 |
| Carla | 128 | 18 | 10 | 512 | 5e-05 |
| AVD | 128 | 24 | 6 | 2048 | 5e-05 |

*   **Time Distribution:** $p_t \sim U\{0, 1000\}$ [S1].
*   **Noise Schedule:** Variance-preserving, $\sigma_t^2 = 1 - \alpha_t^2$ [S1].

### Edge Cases and Pitfalls
*   **Trajectory Dimension:** The trajectory dimension varies significantly by dataset (e.g., 18 for Carla vs 400 for Replica) depending on the number of timesteps and spatial dimensions modeled [S1].
*   **Voxel Size:** Non-uniform voxel sizes (e.g., AVD) require careful handling during the initial Scene Auto-Encoder stage, though the diffusion model itself operates on the latent space [S1].
*   **Target Definition:** Using $v = \alpha_t \epsilon - \sigma_t x$ as the target is critical for faster convergence compared to predicting raw noise $\epsilon$ [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method achieves state-of-the-art scene generation results on four challenging datasets (VizDoom, Replica, Carla, AVD) [S1].
*   **Strengths:** Substantial improvement over existing state-of-the-art scene generation models; enables conditional scene generation, scene inpainting, and style manipulation [S1].
*   **Limitations:** Requires a pre-trained Scene Auto-Encoder and Latent Auto-Encoder; relies on score distillation from image diffusion models for quality optimization [S1].
*   **When to use:** When generating complex open-world 3D scenes with texture and geometry is required, and high-quality 3D data is scarce [S1].

## Background
The method was introduced in "NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models" [S1]. It builds upon Denoising Diffusion Models (DDMs) and Latent Diffusion Models (LDM) [S1]. The authors note that DDMs avoid mode dropping behaviors of GANs but require ground-truth 3D data, which is not readily available at scale [S1]. By operating in the latent space of a neural field, the method focuses generative capacity on core scene parts [S1]. The work was done during an internship at NVIDIA [S1].

## Sources
[S1] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29
