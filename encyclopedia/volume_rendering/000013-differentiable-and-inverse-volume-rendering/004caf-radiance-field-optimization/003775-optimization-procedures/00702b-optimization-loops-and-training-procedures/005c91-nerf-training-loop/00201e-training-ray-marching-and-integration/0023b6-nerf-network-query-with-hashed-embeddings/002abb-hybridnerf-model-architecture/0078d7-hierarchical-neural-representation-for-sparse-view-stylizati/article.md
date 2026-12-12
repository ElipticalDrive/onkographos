# Hierarchical Neural Representation for Sparse-View Stylization

Also called: Coarse-to-Fine Hierarchical NeRF, Two-Stage Stylization with Hash Grids

## Overview
This method renders novel views of a 3D scene with an artistic style from a reference image using only sparse input views [S1]. It solves the problem of cross-view inconsistency and geometric artifacting common in sparse-view stylization by decoupling geometry generation from stylization [S1]. Unlike 2D style transfer methods that suffer from view inconsistency, or standard 3D NeRF stylization methods that fail to capture fine details on sparse data, this approach uses a coarse-to-fine hierarchical representation to ensure multi-view consistency while allowing high-frequency stylization [S1].

## How it works
The method consists of two sequential optimization stages: coarse geometry generation and fine stylization.

### Inputs and Outputs
**Inputs:**
- Sparse set of input images of a 3D scene (e.g., 3 views per scene).
- A reference image containing the target artistic style.
- Camera poses for the input and novel view rays.

**Outputs:**
- Stylized novel views of the scene with consistent geometry and appearance.

### Data Structures

**1. Coarse Representation ($\mathcal{F}_c$)**
- **Structure:** Multi-Layer Perceptron (MLP).
- **Architecture:** 6 hidden layers.
- **Input:** Positional encoding of 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$.
- **Output:** Tuple $(\sigma_c, \mathbf{e}_c, \mathbf{c}_c)$.
    - $\sigma_c$: Base volume density.
    - $\mathbf{e}_c$: Geometric feature vector (intermediate feature passed to fine stage).
    - $\mathbf{c}_c$: Base color.

**2. Fine Representation ($\mathcal{F}_f$)**
- **Structure:** Multi-Layer Perceptron (MLP) combined with Multi-Resolution Hash Grids.
- **MLP Architecture:** 2 hidden layers, each of size 256.
- **Hash Grids ($\psi(\mathbf{x})$):**
    - **Levels:** $M=8$ resolution levels.
    - **Resolutions:** $N_m$ computed per level $m \in [0, M-1]$.
        - $N_{\min} = 128$.
        - $N_{\max} = 512$.
        - Scaling factor $b := \exp\left(\frac{\ln N_{\max} - \ln N_{\min}}{M-1}\right)$.
        - Resolution $N_m := \lfloor N_{\min} \cdot b^m \rfloor$.
    - **Feature Dimension:** 4 per level.
    - **Hash Table Length:** $2^{19}$.
    - **Encoding:** Tri-linear interpolation of features at the 8 corners of the surrounding voxel in the grid.
- **Input:** Hash features $\psi(\mathbf{x})$ and coarse geometric feature $\mathbf{e}_c$.
- **Output:** Tuple $(\sigma', \mathbf{c}_f)$.
    - $\sigma'$: Residual volume density.
    - $\mathbf{c}_f$: Predicted stylized color.

### Numbered Steps

**Stage 1: Coarse Geometry Generation**
1.  **Initialize** the coarse MLP $\mathcal{F}_c$.
2.  **Positional Encoding:** Apply fixed positional encoding $\gamma$ to input 3D positions $\mathbf{x}$. The maximum frequency level is set to 7 to avoid overfitting artifacts common with sparse views [S1].
3.  **Query:** For each sample point $\mathbf{x}$ along a ray $\mathbf{r}$ with direction $\mathbf{d}$, compute:
    $$ (\sigma_c, \mathbf{e}_c, \mathbf{c}_c) = \mathcal{F}_c(\gamma(\mathbf{x}), \mathbf{d}) $$
4.  **Volume Rendering:** Render the coarse image $\hat{C}_c(\mathbf{r})$ using standard differentiable volume rendering (alpha compositing) with $\sigma_c$ and $\mathbf{c}_c$ [S1].
5.  **Loss Calculation:** Compute the RGB reconstruction loss against the ground truth input image $C_c(\mathbf{r})$:
    $$ \mathcal{L}_{recon} = \|C_c(\mathbf{r}) - \hat{C}_c(\mathbf{r})\|_2^2 $$
6.  **Optimization:** Optimize $\mathcal{F}_c$ using the Adam optimizer for 50,000 iterations with a learning rate of $5 \times 10^{-4}$ [S1].

**Stage 2: Fine Stylization**
1.  **Initialize** the fine MLP $\mathcal{F}_f$ and Hash Grids $\psi$. The coarse representation $\mathcal{F}_c$ is frozen or kept fixed for geometry [S1].
2.  **Query Coarse Geometry:** For each sample point $\mathbf{x}$, retrieve the coarse geometric feature $\mathbf{e}_c$ from the trained $\mathcal{F}_c$ (using the same $\gamma(\mathbf{x})$ and $\mathbf{d}$) [S1].
3.  **Hash Encoding:** Compute multi-resolution hash features $\psi(\mathbf{x})$ for position $\mathbf{x}$ using the defined resolutions and tri-linear interpolation [S1].
4.  **Query Fine Representation:** Compute residual density and stylized color:
    $$ (\sigma', \mathbf{c}_f) = \mathcal{F}_f(\psi(\mathbf{x}), \mathbf{e}_c) $$
5.  **Final Density:** Combine coarse and fine densities:
    $$ \sigma_f = \sigma' + \sigma_c $$
6.  **Volume Rendering:** Render the stylized image $\hat{C}_f(\mathbf{r})$ using $\sigma_f$ and $\mathbf{c}_f$ [S1].
7.  **Feature Extraction:** Extract feature maps from the rendered image $\hat{C}_f$ and the content image (coarse render or input) using the Conv3 block of a pre-trained VGG-16 network [S1].
8.  **Loss Calculation:** Compute the total loss:
    $$ \mathcal{L}_{total} = \lambda \mathcal{L}_{content} + \mathcal{L}_{style} $$
    -   **Content Loss ($\mathcal{L}_{content}$):** $\ell_2$ distance between VGG-16 Conv3 feature maps of the rendered image and the content image [S1].
    -   **Style Loss ($\mathcal{L}_{style}$):** Cosine distance between neural features of the rendered image and the nearest neighbor neural features of the reference style image [S1].
    -   **Annealing Factor ($\lambda$):**
        $$ \lambda = \begin{cases} \lambda_0 \cdot \alpha^{\frac{t}{T}} & t \leq T \\ \lambda_0 \cdot \alpha & t > T \end{cases} $$
        Where $\lambda_0 = 10$, $\alpha = 0.01$, $T = 100$, and $t$ is the current iteration index [S1].
9.  **Optimization:** Optimize $\mathcal{F}_f$ and Hash Grids using the Adam optimizer ($\beta_1=0.9, \beta_2=0.999$) with an initial learning rate of $5 \times 10^{-3}$. The learning rate decays by a factor of 0.33 at iterations 50 and 100 [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Standard Volume Rendering Helper (Assumed from Parent Article)
def volume_rendering(ray_origins, ray_directions, sigma, color, num_samples, near, far):
    """
    Performs standard differentiable volume rendering (alpha compositing).
    Returns rendered color C.
    """
    # Implementation details for standard NeRF volume rendering
    # 1. Sample points along ray
    # 2. Compute transmittance and weights
    # 3. Composite color
    pass

# Positional Encoding Helper
def positional_encoding(x, L=7):
    """
    Fixed positional encoding with max frequency L.
    Maps x to higher dimension.
    """
    # Standard NeRF positional encoding
    pass

# Coarse MLP
class CoarseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 6 hidden layers
        self.layers = nn.ModuleList([
            nn.Linear(64, 256), # Input dim depends on PE, typically 64 for L=7
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        ])
        self.sigma_head = nn.Linear(256, 1)
        self.color_head = nn.Linear(256, 3)
        self.geo_head = nn.Linear(256, 256) # Geometric feature dim

    def forward(self, x_encoded, d):
        # Concatenate position and direction features
        # x_encoded is already PE encoded
        x_d = torch.cat([x_encoded, d], dim=-1)
        h = x_d
        for layer in self.layers:
            h = layer(h)
            if not isinstance(layer, nn.Linear) or layer != self.layers[-1]:
                h = torch.relu(h)
        
        sigma = torch.sigmoid(self.sigma_head(h)) # Density
        c_c = torch.sigmoid(self.color_head(h))   # Color
        e_c = self.geo_head(h)                    # Geometric feature
        return sigma, e_c, c_c

# Fine MLP
class FineMLP(nn.Module):
    def __init__(self, geo_dim=256):
        super().__init__()
        # 2 hidden layers of size 256
        self.layers = nn.ModuleList([
            nn.Linear(geo_dim + 32, 256), # Input: geo_feat + hash_features (8 levels * 4 dim)
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        ])
        self.sigma_head = nn.Linear(256, 1)
        self.color_head = nn.Linear(256, 3)

    def forward(self, hash_features, e_c):
        h = torch.cat([e_c, hash_features], dim=-1)
        for layer in self.layers:
            h = layer(h)
            if not isinstance(layer, nn.Linear) or layer != self.layers[-1]:
                h = torch.relu(h)
        
        sigma_prime = torch.sigmoid(self.sigma_head(h))
        c_f = torch.sigmoid(self.color_head(h))
        return sigma_prime, c_f

# Hash Grids Helper
class MultiResolutionHashGrids:
    def __init__(self, M=8, N_min=128, N_max=512, feat_dim=4, hash_size=2**19):
        self.M = M
        self.N_min = N_min
        self.N_max = N_max
        self.feat_dim = feat_dim
        self.hash_size = hash_size
        
        # Compute resolutions
        b = np.exp((np.log(N_max) - np.log(N_min)) / (M - 1))
        self.Ns = [int(np.floor(N_min * (b ** m))) for m in range(M)]
        
        # Initialize features
        self.grids = [nn.Embedding(hash_size, feat_dim) for _ in range(M)]
        for grid in self.grids:
            nn.init.uniform_(grid.weight, -1.0, 1.0)

    def get_features(self, x):
        """
        x: [N, 3] tensor of 3D positions
        Returns: [N, M * feat_dim] tensor of concatenated hash features
        """
        all_features = []
        for m in range(self.M):
            N_m = self.Ns[m]
            grid = self.grids[m]
            
            # Normalize x to [0, 1] assuming scene bounds are known
            # x_norm = (x - min_bound) / (max_bound - min_bound)
            
            # Compute voxel coordinates
            voxel_coords = x * N_m
            
            # Get floor and ceil indices
            x0 = torch.floor(voxel_coords).long()
            x1 = x0 + 1
            
            # Wrap around if necessary (periodic boundary)
            x0 = x0 % N_m
            x1 = x1 % N_m
            
            # Get 8 corner indices
            corners = []
            for i in [0, 1]:
                for j in [0, 1]:
                    for k in [0, 1]:
                        idx = torch.stack([
                            x0[:, 0] + i,
                            x0[:, 1] + j,
                            x0[:, 2] + k
                        ], dim=-1)
                        # Map to hash table index
                        # Simple hash: sum of coordinates * large primes + level
                        # Or standard hash function
                        h_idx = (idx[:, 0] * 73856093 ^ idx[:, 1] * 19349663 ^ idx[:, 2] * 83492791) % self.hash_size
                        corners.append(h_idx)
            
            # Gather features
            corner_feats = torch.stack([grid(c) for c in corners], dim=-2) # [N, 8, feat_dim]
            
            # Tri-linear interpolation weights
            # Weights based on fractional part of voxel_coords
            frac = voxel_coords - x0
            w000 = (1-frac[:,0]) * (1-frac[:,1]) * (1-frac[:,2])
            w100 = frac[:,0] * (1-frac[:,1]) * (1-frac[:,2])
            w010 = (1-frac[:,0]) * frac[:,1] * (1-frac[:,2])
            w110 = frac[:,0] * frac[:,1] * (1-frac[:,2])
            w001 = (1-frac[:,0]) * (1-frac[:,1]) * frac[:,2]
            w101 = frac[:,0] * (1-frac[:,1]) * frac[:,2]
            w011 = (1-frac[:,0]) * frac[:,1] * frac[:,2]
            w111 = frac[:,0] * frac[:,1] * frac[:,2]
            
            weights = torch.stack([w000, w100, w010, w110, w001, w101, w011, w111], dim=-1) # [N, 8]
            
            # Interpolate
            feat = torch.sum(corner_feats * weights.unsqueeze(-1), dim=-2) # [N, feat_dim]
            all_features.append(feat)
            
        return torch.cat(all_features, dim=-1)

# VGG-16 Feature Extractor (Simplified)
class VGG16Conv3(nn.Module):
    def __init__(self):
        super().__init__()
        # Load pre-trained VGG16 and extract Conv3 features
        # This is a placeholder for the actual VGG16 implementation
        pass
    
    def forward(self, x):
        # x is image tensor
        pass

# Training Loop
def train_coarse_stage(model_c, input_images, rays, num_iters=50000, lr=5e-4):
    optimizer = optim.Adam(model_c.parameters(), lr=lr)
    model_c.train()
    
    for t in range(num_iters):
        # Sample rays
        # Render coarse image
        # Compute L_recon
        # Backprop
        pass

def train_fine_stage(model_f, model_c, hash_grids, input_images, style_image, rays, num_iters=200, lr=5e-3):
    optimizer = optim.Adam(list(model_f.parameters()) + list(hash_grids.parameters()), lr=lr, betas=(0.9, 0.999))
    model_f.train()
    hash_grids.train()
    
    lambda_0 = 10
    alpha = 0.01
    T = 100
    
    for t in range(num_iters):
        # Anneal lambda
        if t <= T:
            lambda_val = lambda_0 * (alpha ** (t / T))
        else:
            lambda_val = lambda_0 * alpha
            
        # Sample rays
        # Get coarse features from model_c
        # Get hash features from hash_grids
        # Render fine image
        # Compute L_content and L_style using VGG16
        # Compute L_total
        # Backprop
        # Decay LR at t=50 and t=100
        if t in [50, 100]:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.33
```

### Parameters
- **Coarse MLP:** 6 hidden layers. Positional encoding level: 7 [S1].
- **Fine MLP:** 2 hidden layers, size 256 each [S1].
- **Hash Grids:** $M=8$ levels, $N_{\min}=128$, $N_{\max}=512$, feature dim 4, hash table size $2^{19}$ [S1].
- **Feature Extractor:** Pre-trained VGG-16, Conv3 block [S1].
- **Stage 1 Optimizer:** Adam, 50K iterations, LR $5 \times 10^{-4}$ [S1].
- **Stage 2 Optimizer:** Adam, $\beta_1=0.9$, $\beta_2=0.999$, initial LR $5 \times 10^{-3}$, decays by 0.33 at iterations 50 and 100 [S1].
- **Annealing:** $\lambda_0=10$, $\alpha=0.01$, $T=100$ [S1].

### Edge Cases and Pitfalls
- **Overfitting with Sparse Views:** High-frequency positional encoding causes overfitting and artifacts. The solution is to use a simplified NeRF with lower max frequency (level 7) and a shallower MLP (6 layers) [S1].
- **Content vs. Style Balance:** A fixed large $\lambda$ preserves content but limits stylization; a small $\lambda$ causes over-stylization and loss of detail. The annealing strategy is critical to handle this [S1].

## Operating characteristics
- **Time Complexity:** Two-stage optimization. Stage 1 is 50K iterations. Stage 2 is significantly shorter (implied by annealing T=100 and decay steps at 50/100, though total iterations not explicitly capped, the annealing suggests a focused fine-tuning phase) [S1].
- **Memory Complexity:** Depends on Hash Grid size ($2^{19}$ entries $\times$ 8 levels $\times$ 4 floats) and MLP sizes. Hash grids are memory efficient compared to dense 3D grids [S1].
- **Strengths:** Captures fine geometric details better than 3D baselines (ARF, Hyper, StyleRF) which rely on multi-view supervised reconstruction that fails on sparse views. Avoids cross-view inconsistency artifacts of 2D methods (AdaIN) by modeling 3D geometry explicitly [S1].
- **Limitations:** Relies on the quality of the coarse geometry. If coarse geometry fails, fine stylization may propagate errors. Requires a reference style image [S1].
- **When to use:** Sparse-view scene stylization where multi-view consistency and geometric detail are required.
- **When not to use:** Dense-view reconstruction (simpler NeRF suffices) or real-time rendering (training is offline) [S1].

## Background
The method was proposed in "Stylizing Sparse-View 3D Scenes with Hierarchical Neural Representation" (2024) [S1]. It addresses limitations in existing 3D stylization methods (ARF, Hyper, StyleRF) that fail on sparse views due to poor reconstruction quality, and 2D methods that lack view consistency [S1]. It builds on NeRF [S1] and multi-resolution hash encoding [S1].

## Sources
[S1] Stylizing Sparse-View 3D Scenes with Hierarchical Neural Representation, https://doi.org/10.48550/arXiv.2404.05236, fetched 2026-10-29
