# Strata-NeRF


## Overview
Strata-NeRF is a neural radiance field method designed to implicitly capture scenes with multiple hierarchical levels (stratified scenes) using a single network [S1]. It solves the problem of modeling sudden structural changes between levels, such as exterior versus interior environments, which standard continuous NeRFs fail to handle when trained jointly, resulting in cloudy artifacts and haziness [S1]. Unlike standard NeRFs, Strata-NeRF conditions the radiance field on discrete Vector Quantized (VQ) latent representations, allowing for explicit discontinuities in scene structure [S1].

## How it works
**Inputs and Outputs:**
- **Input:** 3D point coordinates $\mathbf{x}$ along a ray and their integrated positional encoding $\boldsymbol{\gamma}(\mathbf{x})$ [S1]. Camera parameters are implicit in the base NeRF architecture [G].
- **Output:** Color $\mathbf{c}$ and opacity $\sigma$ for volume rendering [S1].

**Data Structures:**
1.  **Codebook ($\mathbf{E}$):** A lookup table of discrete latent vectors.
    -   Size: $N \times D$ where $N=1024$ and $D=48$ [S1].
2.  **Latent Generator Encoder:**
    -   Architecture: Two linear layers [S1].
    -   Hidden size: 48 [S1].
3.  **Latent Generator Decoder:**
    -   Architecture: One linear layer [S1].
    -   Hidden size: 96 [S1].
4.  **Latent Router:**
    -   Architecture: Two linear layers [S1].
    -   Hidden size: 256 [S1].

**Numbered Steps:**
1.  **Positional Encoding:** Compute the integrated positional encoding $\boldsymbol{\gamma}(\mathbf{x})$ for the 3D point $\mathbf{x}$ [S1].
2.  **Latent Generation:**
    a. Pass $\boldsymbol{\gamma}(\mathbf{x})$ through the Latent Generator Encoder to obtain a continuous latent vector $\mathbf{z}$ [S1].
    b. Quantize $\mathbf{z}$ by finding the nearest neighbor in the Codebook $\mathbf{E}$ to obtain the discrete latent code $\mathbf{z}_e$ [S1].
    c. Pass $\mathbf{z}_e$ through the Latent Generator Decoder to obtain a reconstruction $\mathbf{y}$ [S1].
3.  **Latent Routing:**
    a. Pass the quantized latent code $\mathbf{z}_e$ through the Latent Router MLP [S1].
    b. The output of the Latent Router conditions the first two layers of the Radiance Field MLP [S1].
4.  **Radiance Field Evaluation:**
    a. Combine the conditioned features with the positional encoding $\boldsymbol{\gamma}(\mathbf{x})$ and pass through the remaining layers of the Radiance Field MLP [S1].
    b. Predict density $\sigma$ and color $\mathbf{c}$ [S1].
5.  **Volume Rendering:** Render the color $\mathbf{c}$ along the ray using standard volume rendering integration [S1].

**Formulas:**
-   **Latent Generator VQ Loss ($L_{vq}$):**
    $$L_{vq} = ||\boldsymbol{\gamma}(\mathbf{x}) - \mathbf{y}||_2^2 + ||sg(\mathbf{z}_e) - \mathbf{z}||_2^2 + \beta||\mathbf{z}_e - sg(\mathbf{z})||_2^2$$
    Where:
    -   $\boldsymbol{\gamma}(\mathbf{x})$: Integrated Positional Encoded input [S1].
    -   $\mathbf{z}$: Continuous latent vector from the encoder [S1].
    -   $\mathbf{z}_e$: Quantized latent code from codebook $\mathbf{E}$ [S1].
    -   $\mathbf{y}$: Reconstructed output from the decoder [S1].
    -   $sg$: Stop-gradient operator [S1].
    -   $\beta$: VQ commitment loss weight, set to 1.0 [S1].

-   **Total Loss ($L_{total}$):**
    $$L_{total} = L_{recon}(\mathbf{c}(\mathbf{r}, t), \mathbf{c}^*(\mathbf{r})) + \lambda_1 L_{dist}(\mathbf{s}, \mathbf{w}) + \lambda_2 L_{vq}$$
    Where:
    -   $L_{recon}$: Reconstruction loss between estimated color $\mathbf{c}(\mathbf{r}, t)$ and ground truth $\mathbf{c}^*(\mathbf{r})$ [S1].
    -   $L_{dist}$: Distortion loss [S1].
    -   $\mathbf{s}$: Normalized ray distances [S1].
    -   $\mathbf{w}$: Weight vector from volume rendering [S1].
    -   $\lambda_1$: Distortion loss weight, set to 0.01 [S1].
    -   $\lambda_2$: VQ loss weight, set to 0.1 [S1].

**Parameters:**
-   $\lambda_1 = 0.01$ [S1].
-   $\lambda_2 = 0.1$ [S1].
-   $\beta = 1.0$ [S1].
-   Training iterations: 150,000 [S1].
-   Optimizer: Adam, learning rate $1 \times 10^{-6}$ [S1].

**Pitfalls:**
-   Training a standard NeRF (e.g., Mip-NeRF 360) jointly on images from all hierarchical levels produces unsatisfactory results, specifically white artifacts on outer structures and haziness in front of inner structures, due to the continuous nature of NeRFs being unsuitable for modeling sudden structural changes [S1].
-   The method relies on the discrete nature of VQ latents to handle these discontinuities; using continuous latents without quantization may fail to separate levels effectively [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class StrataNeRF:
    def __init__(self, codebook_size=1024, codebook_dim=48, hidden_encoder=48, hidden_decoder=96, hidden_router=256):
        super().__init__()
        # Codebook: N=1024, D=48 [S1]
        self.codebook = nn.Embedding(codebook_size, codebook_dim)
        
        # Latent Generator Encoder: 2 linear layers, hidden size 48 [S1]
        self.encoder = nn.Sequential(
            nn.Linear(codebook_dim, hidden_encoder),
            nn.ReLU(),
            nn.Linear(hidden_encoder, codebook_dim)
        )
        
        # Latent Generator Decoder: 1 linear layer, hidden size 96 [S1]
        self.decoder = nn.Sequential(
            nn.Linear(codebook_dim, hidden_decoder),
            nn.ReLU(),
            nn.Linear(hidden_decoder, codebook_dim)
        )
        
        # Latent Router: 2 linear layers, hidden size 256 [S1]
        self.router = nn.Sequential(
            nn.Linear(codebook_dim, hidden_router),
            nn.ReLU(),
            nn.Linear(hidden_router, hidden_router)
        )
        
        # Radiance Field MLP (Base NeRF/MipNeRF360 structure) [S1]
        # The router conditions the first two layers [S1]
        self.nerf_mlp = nn.Sequential(
            nn.Linear(codebook_dim + hidden_router, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 4) # sigma + rgb
        )

    def forward(self, gamma_x):
        """
        gamma_x: Integrated Positional Encoding of x, shape (..., D)
        """
        # 1. Latent Generation
        z = self.encoder(gamma_x) # (..., D)
        y = self.decoder(z)       # (..., D)
        
        # Quantization: Find nearest neighbor in codebook
        dist = torch.cdist(z.unsqueeze(-2), self.codebook.weight.unsqueeze(0)) # (..., 1, N)
        min_indices = dist.argmin(dim=-1).squeeze(-1) # (...,)
        z_e = self.codebook(min_indices) # (..., D)
        
        # Straight-through estimator
        z_e_st = z + (z_e - z).detach()
        
        # 2. Latent Routing
        router_out = self.router(z_e_st) # (..., D)
        
        # 3. Radiance Field Conditioning
        # Condition first two layers by concatenating router output with gamma_x [S1]
        h1_input = torch.cat([gamma_x, router_out], dim=-1)
        h1 = self.nerf_mlp[0](h1_input)
        h1 = F.relu(h1)
        
        h2_input = torch.cat([h1, router_out], dim=-1)
        h2 = self.nerf_mlp[1](h2_input)
        h2 = F.relu(h2)
        
        # Remaining layers
        h3 = self.nerf_mlp[2](h2)
        h3 = F.relu(h3)
        out = self.nerf_mlp[3](h3)
        
        sigma = out[..., 0]
        rgb = torch.sigmoid(out[..., 1:])
        
        return sigma, rgb

    def compute_loss(self, gamma_x, z, z_e, y, target_rgb, s, w):
        """
        Computes the total loss components.
        """
        # VQ Loss [S1]
        z_e_sg = z_e.detach()
        z_sg = z.detach()
        l_vq = torch.mean((gamma_x - y)**2) + \
               torch.mean((z_e_sg - z)**2) + \
               1.0 * torch.mean((z_e - z_sg)**2)
               
        # Distortion Loss: Formula not provided in sources; standard Mip-NeRF 360 implementation required [G].
        # l_dist = ... 
        l_dist = torch.zeros_like(s)
        
        # Total Loss components [S1]
        lambda1 = 0.01
        lambda2 = 0.1
        
        return l_vq, l_dist
```

## Subtopics

### HyperNeRF
A method for dynamic scenes using hypernetworks to generate NeRF weights. It differs from Strata-NeRF by focusing on temporal dynamics rather than spatial stratification. Choose it for time-varying scenes. [HyperNeRF](13906-hypernerf.md)

### Mip-NeRF 360
The base radiance field architecture used by Strata-NeRF. It handles multi-scale rendering but fails on stratified scenes without the VQ conditioning. Choose it for standard single-level scenes. [Mip-NeRF 360](13906-hypernerf.md)

## Operating characteristics
-   **Time Complexity:** Training requires 150,000 iterations [S1].
-   **Memory Complexity:** The additional parameters from the Latent Generator and Router are significantly fewer than training independent NeRFs for each level, reducing memory usage [S1].
-   **Performance:** Demonstrates proficiency in depicting stratified scenes, reducing artifacts, and creating high-fidelity views, surpassing current methods when trained jointly on stratified levels [S1, S2].
-   **Strengths:** Handles sudden structural changes between levels; reduces artifacts such as cloudiness and haziness; efficient parameter usage [S1].
-   **Limitations:** Requires a stratified scene definition; relies on discrete VQ which may introduce quantization artifacts if the codebook is insufficient [S1].
-   **When to use:** Scenes with distinct hierarchical levels (e.g., interior/exterior) where standard NeRFs fail [S1].
-   **When not to use:** Single-level scenes where standard NeRFs perform well [S1].

## Background
Strata-NeRF was proposed in 2023 by Ati et al. [S1]. It addresses the limitations of existing NeRF methods in modeling stratified scenes, which are scenes deconstructible into several tiers or groupings of structure [S1]. The method builds on the Mip-NeRF 360 architecture [S1]. It was evaluated on a synthetic Stratified Scenes dataset and the real-world RealEstate10K dataset [S1].

## Sources
[S1] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
