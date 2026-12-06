# SF-VAE (Spherical Folding Variational Autoencoder)
Also called: SFVAE, Spherical Folding VAE

## Overview
SF-VAE is a neural network architecture that encodes 3D Gaussian parameters into a latent space and decodes them using a spherical folding grid to reconstruct the geometry and color of the Gaussians [S1, unofficial]. It serves as a learning-based initialization method for 3D Gaussian Splatting, building on [Learning-based and Generative Initialization](12356-learning-based-and-generative-initialization.md) [G].

## How it works
**Inputs and Outputs:**
The model takes a 7-dimensional vector per sample as input [S1, unofficial]. The output is a reconstructed point cloud (geometry) and potentially color information [S1, unofficial]. The latent space is a 32-dimensional vector $z$ [S1, unofficial].

**Data Structures:**
*   **SFModel:** Contains an encoder, a latent space, and a decoder [S1, unofficial].
*   **SFDecoder Grid:** A 2D grid of shape `[grid_dim^2, 2]` representing local coordinates, repeated for the batch size [S1, unofficial].
*   **Parameters:**
    *   `input_dim`: 7 [S1, unofficial].
    *   `embedding_dim` (latent size $z$): 32 [S1, unofficial].
    *   `grid_dim`: 24 [S1, unofficial].
    *   `norm_weight`: 0 (default) [S1, unofficial].
    *   `geo_weight`: 0.5 (for Chamfer loss) [S1, unofficial].

**Algorithm Steps:**
1.  **Encoding:** The input 7D vector is passed through the encoder to produce the mean $\mu$ and log-variance $\log\text{var}$ of the latent distribution [G].
2.  **Reparameterization:** A latent vector $z$ is sampled from $\mathcal{N}(\mu, \exp(\log\text{var}))$ using the reparameterization trick [G].
3.  **Decoding (Spherical Folding):** The latent vector $z$ is decoded using the SFDecoder [S1, unofficial]. The decoder utilizes a spherical folding grid to map the latent features to 3D coordinates [S1, unofficial]. The grid consists of local coordinates arranged in a 2D structure of size `grid_dim` × `grid_dim` [S1, unofficial].
4.  **Loss Calculation:**
    *   **Chamfer Loss:** Compute the Chamfer distance between the input data points and the reconstructed output points. The loss is weighted by `geo_weight` (0.5) [S1, unofficial].
    *   **KL Divergence:** If operating in VAE mode, compute the KL divergence loss:
        $$ L_{KL} = -0.5 \times \frac{1}{N} \sum_{i=1}^{N} (1 + \log\text{var}_i - \mu_i^2 - \exp(\log\text{var}_i)) $$
        where $N$ is the batch size [S1, unofficial].
    *   **Normalization Loss:** If `norm_weight` > 0, apply a normalization loss term [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SFVAE(nn.Module):
    def __init__(self, input_dim=7, embedding_dim=32, grid_dim=24, vae=True, deterministic=False):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.grid_dim = grid_dim
        self.vae = vae
        self.deterministic = deterministic
        
        # Encoder: Maps input_dim to 2 * embedding_dim (mu and logvar)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * embedding_dim)
        )
        
        # Decoder: Maps embedding_dim to 3D coordinates using spherical folding
        # The decoder uses a grid of shape [grid_dim^2, 2] for local coordinates
        self.decoder = SFDecoder(embedding_dim, grid_dim)
        
        # Loss criterion
        self.criterion = ChamferLoss(geo_weight=0.5)
        self.norm_weight = 0.0

    def reparameterize(self, mu, logvar):
        if self.deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # x shape: [batch_size, input_dim]
        params = self.encoder(x)
        mu = params[:, :self.embedding_dim]
        logvar = params[:, self.embedding_dim:]
        
        z = self.reparameterize(mu, logvar)
        
        # Decode to 3D points
        # The decoder takes z and the grid structure to produce reconstructed points
        reconstructed_points = self.decoder(z)
        
        return reconstructed_points, mu, logvar

    def loss(self, x, reconstructed_points, mu, logvar):
        # Chamfer Loss
        chamfer_loss = self.criterion(x, reconstructed_points)
        
        # KL Divergence Loss
        kl_loss = 0
        if self.vae:
            # L_KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar)) / N
            kl_loss = -0.5 * torch.mean(1 + logvar - mu**2 - torch.exp(logvar))
        
        # Normalization Loss (if enabled)
        norm_loss = 0
        if self.norm_weight > 0:
            # Normalization loss logic not detailed in sources [G]
            norm_loss = torch.tensor(0.0) 
            
        total_loss = chamfer_loss + kl_loss + self.norm_weight * norm_loss
        return total_loss

class SFDecoder(nn.Module):
    def __init__(self, embedding_dim, grid_dim):
        super().__init__()
        self.grid_dim = grid_dim
        # Grid of shape [grid_dim^2, 2] representing local coordinates
        self.grid = nn.Parameter(torch.randn(grid_dim**2, 2))
        
        # Mapping from latent z to grid indices or weights
        self.proj = nn.Linear(embedding_dim, grid_dim**2)
        
        # Final projection to 3D coordinates
        self.out_proj = nn.Linear(2, 3)

    def forward(self, z):
        # z shape: [batch_size, embedding_dim]
        # Project z to grid weights
        weights = torch.softmax(self.proj(z), dim=-1) # [batch_size, grid_dim^2]
        
        # Expand grid for batch
        grid = self.grid.unsqueeze(0).expand(z.size(0), -1, -1) # [batch_size, grid_dim^2, 2]
        
        # Weighted sum of grid coordinates
        local_coords = torch.sum(weights.unsqueeze(-1) * grid, dim=1) # [batch_size, 2]
        
        # Project to 3D
        # Exact spherical folding projection not detailed in sources [G]
        points = self.out_proj(local_coords) # [batch_size, 3]
        return points

class ChamferLoss(nn.Module):
    def __init__(self, geo_weight=0.5):
        super().__init__()
        self.geo_weight = geo_weight

    def forward(self, x, y):
        # Compute Chamfer distance between x and y
        # x, y shape: [batch_size, 3]
        dist = torch.cdist(x, y, p=2)
        loss = torch.mean(torch.min(dist, dim=1)[0]) + torch.mean(torch.min(dist, dim=0)[0])
        return loss * self.geo_weight
```

## Subtopics

### Gaussian VAE
A Variational Auto-encoder that compresses Gaussian Splatting Functions into a regularized latent space, mapping functions of each shape into one latent vector [S2]. It uses an Encoder and Decoder with Triplane representation [S2]. Unlike SF-VAE which uses a spherical folding grid, Gaussian VAE (as part of DiffGS) disentangles 3DGS into three Gaussian Splatting Functions (probability, colors, transforms) and uses a Triplane for encoding/decoding [S2]. It is chosen when generating diverse 3DGS shapes via a Latent Diffusion Model (LDM) is required [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] cilix-ai/gs-embedding, https://github.com/cilix-ai/gs-embedding, fetched 2026-10-27 (unofficial)
[S2] DiffGS: Functional Gaussian Splatting Diffusion, https://arxiv.org/abs/2410.19657v2, fetched 2026-10-26
