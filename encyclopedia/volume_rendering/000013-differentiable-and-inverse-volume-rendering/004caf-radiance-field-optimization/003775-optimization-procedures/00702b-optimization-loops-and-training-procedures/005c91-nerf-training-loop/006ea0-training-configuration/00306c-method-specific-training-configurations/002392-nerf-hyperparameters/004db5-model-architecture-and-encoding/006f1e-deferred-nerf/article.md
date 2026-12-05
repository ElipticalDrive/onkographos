# Deferred NeRF

Also called: Def-NeRF, Deferred NeRF Variant (Def-NeRF†)

## Overview
Deferred NeRF is a radiance field optimization method that decouples view-independent diffuse geometry and color from view-dependent specular effects to enable real-time rendering via voxel grid baking [S1]. Unlike standard NeRF which encodes all view-dependent effects directly in the MLP output, Deferred NeRF separates the rendering equation into an accumulated diffuse component and a residual specular component predicted by a secondary network, allowing the diffuse properties to be stored in a dense 3D grid [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D position $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in \mathbb{R}^3$.
*   **Output:** Volume density $\sigma$, diffuse color $\mathbf{c}$, and a low-dimensional feature vector $\mathbf{v}$ (typically 3 or 4 dimensions) from the primary MLP; final pixel color $\hat{C}(\mathbf{r})$ from the rendering process.

**Data Structures:**
1.  **Primary MLP ($\text{MLP}_{\Theta}$):** A deep network mapping $(\mathbf{x}, \mathbf{d})$ to $(\mathbf{c}, \sigma, \mathbf{v})$.
2.  **Secondary MLP ($\text{MLP}_{\Phi}$):** A "tiny" network mapping $(\mathbf{V}(\mathbf{r}), \mathbf{d})$ to specular color.
3.  **Voxel Grid (Post-training):** Stores $\sigma$, $\mathbf{c}$, and $\mathbf{v}$ for real-time ray marching.

**Numbered Steps:**

1.  **Initialization:** Initialize the opacity/density prediction MLP from a non-converged standard NeRF model [S1]. Fix the parameters of this pre-trained backbone MLP ($\Theta$) [S1].
2.  **Primary Network Forward Pass:** For a sample point $\mathbf{x}$ and direction $\mathbf{d}$, compute the diffuse color $\mathbf{c}$, volume density $\sigma$, and feature vector $\mathbf{v}$ using the primary MLP:
    $$ \mathbf{c}, \sigma, \mathbf{v} = \text{MLP}_{\Theta}(\mathbf{x}, \mathbf{d}) $$
    where $\mathbf{v}$ is a feature vector of dimension $D_v$ (typically 3 or 4) [S1].
3.  **Ray Marching (Diffuse Accumulation):** For a ray $\mathbf{r}$ with $N$ samples, compute the accumulated diffuse color $\hat{C}_d(\mathbf{r})$ and accumulated transmittance $T_i$:
    $$ \hat{C}_d(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    where $\delta_i$ is the distance between samples $i-1$ and $i$ [S1].
4.  **Feature Accumulation:** Compute the accumulated feature vector $\mathbf{V}(\mathbf{r})$ along the ray, weighted by the same alpha compositing weights used for color:
    $$ \mathbf{V}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{v}_i $$
    *Note: The source text implies $\mathbf{V}(\mathbf{r})$ is the accumulated feature vector passed to the secondary MLP, structurally analogous to the color accumulation [S1].*
5.  **Specular Residual Prediction:** Pass the accumulated feature vector $\mathbf{V}(\mathbf{r})$ and the viewing direction $\mathbf{d}$ to the secondary tiny MLP to predict the specular color:
    $$ \mathbf{c}_{spec} = \text{MLP}_{\Phi}(\mathbf{V}(\mathbf{r}), \mathbf{d}) $$
6.  **Final Color Composition:** Combine the diffuse and specular components:
    $$ \hat{C}(\mathbf{r}) = \mathbf{c}_{spec} + \hat{C}_d(\mathbf{r}) $$
7.  **Background Regularization:** Incorporate a background regularization term $\mathcal{L}_{BG}$ to ensure the reconstruction focuses on the object of interest rather than the background:
    $$ \mathcal{L}_{BG} = - \sum (\log(T_{BG}) + \log(1 - T_{BG})) $$
    where $T_{BG}$ is the background transmittance [S1].
8.  **Optimization:** Train the parameters of the secondary MLP ($\Phi$) and the diffuse color $\mathbf{c}$, feature vector $\mathbf{v}$, and density $\sigma$ (if not fully fixed) while keeping the backbone geometry features fixed. Training for several epochs is sufficient as the subsequent voxel grid optimization is robust to imperfect initialization [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class DeferredNeRF:
    def __init__(self, primary_mlp, secondary_mlp, feature_dim=4):
        """
        primary_mlp: nn.Module representing MLP_Theta. 
                     Outputs [c_diffuse, sigma, v_feature].
        secondary_mlp: nn.Module representing MLP_Phi.
                       Inputs [v_accumulated, d_direction].
                       Outputs c_specular.
        feature_dim: Dimension of the feature vector v (3 or 4).
        """
        self.primary_mlp = primary_mlp
        self.secondary_mlp = secondary_mlp
        self.feature_dim = feature_dim
        # Primary MLP weights are fixed during the specific Def-NeRF training phase
        for param in self.primary_mlp.parameters():
            param.requires_grad = False

    def forward(self, x, d, num_samples=128):
        """
        Renders a single ray.
        x: Ray origin (3,)
        d: Ray direction (3,)
        Returns: Final color (3,)
        """
        # 1. Sample points along the ray
        # Assuming a helper function get_ray_samples exists which returns
        # t_values (num_samples,) representing distances along the ray.
        # For implementation completeness, we assume standard stratified sampling
        # between near and far planes.
        t_vals = torch.linspace(0.0, 1.0, num_samples)
        t_vals = 0.5 * (t_vals[1:] + t_vals[:-1])
        z_vals = t_vals # Placeholder for actual depth calculation based on scene bounds
        
        # 2. Evaluate Primary MLP at sample points
        # x_samples: (num_samples, 3)
        # d_samples: (num_samples, 3) - direction is constant for straight rays
        x_samples = x.unsqueeze(0) + d.unsqueeze(0) * z_vals.unsqueeze(1)
        d_samples = d.unsqueeze(0).expand_as(x_samples)
        
        # Primary MLP output: [c_diffuse, sigma, v_feature]
        # Assuming primary_mlp returns a tensor of shape (num_samples, 3 + 1 + feature_dim)
        primary_out = self.primary_mlp(torch.cat([x_samples, d_samples], dim=-1))
        
        c_diffuse = primary_out[:, :3]
        sigma = primary_out[:, 3:4]
        v_feature = primary_out[:, 4:]
        
        # 3. Compute weights and transmittance
        # delta = distance between samples
        # Assuming uniform spacing for simplicity, or compute from z_vals
        delta = z_vals[1:] - z_vals[:-1]
        delta = torch.cat([delta, torch.tensor([1e10])], dim=0) # Last term large
        
        # Alpha
        alpha = 1.0 - torch.exp(-sigma * delta)
        
        # Transmittance T_i
        # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
        # Using cumulative sum
        accum_transmittance = torch.cumsum(sigma * delta, dim=0)
        T = torch.exp(-accum_transmittance)
        # Shift T for T_i (transmittance BEFORE sample i)
        # T_0 = 1.0, T_i = exp(-sum_{j=0}^{i-1} ...)
        # The formula uses T_i for sample i. 
        # Let's align indices: weight_i = T_i * (1 - exp(-sigma_i * delta_i))
        # T_i is transmittance arriving at sample i.
        # T_arriving = torch.cat([torch.ones_like(T[:1]), T[:-1]]) 
        # However, standard NeRF implementation:
        # weights_i = alpha_i * prod_{j<i} (1 - alpha_j)
        weights = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1.0 - alpha[:-1]], dim=0), dim=0)
        
        # 4. Accumulate Diffuse Color and Feature Vector
        # C_d(r) = sum(weights_i * c_diffuse_i)
        c_accum = torch.sum(weights.unsqueeze(-1) * c_diffuse, dim=0)
        
        # V(r) = sum(weights_i * v_feature_i)
        v_accum = torch.sum(weights.unsqueeze(-1) * v_feature, dim=0)
        
        # 5. Compute Specular Color using Secondary MLP
        # MLP_Phi(V(r), d)
        c_specular = self.secondary_mlp(torch.cat([v_accum, d], dim=-1))
        
        # 6. Final Color
        c_final = c_accum + c_specular
        
        return c_final

    def compute_loss(self, pred_color, gt_color, T_BG):
        """
        Computes the total loss including background regularization.
        T_BG: Background transmittance scalar or tensor.
        """
        l1_loss = torch.mean(torch.abs(pred_color - gt_color))
        
        # Background regularization term
        # L_BG = - sum(log(T_BG) + log(1 - T_BG))
        # Assuming T_BG is the transmittance of the background (often 1 - object transmittance)
        bg_loss = -torch.mean(torch.log(T_BG) + torch.log(1 - T_BG))
        
        return l1_loss + bg_loss
```

**Parameters:**
*   **Feature Vector Dimension:** 3 dimensions are sufficient to preserve most high-frequency lighting details, though the base SNeRG formulation uses 4 dimensions [S1].
*   **Training Duration:** Training Def-NeRF† for several epochs is sufficient, as the subsequent voxel grid optimization stage is robust to imperfect initialization [S1].

**Edge Cases and Pitfalls:**
*   **Initialization:** The method relies on a non-converged NeRF for initialization. Poor geometry initialization may hinder performance, although the specular features can sometimes be learned from scratch if geometry is good [S1].
*   **Background:** Without the background regularization term $\mathcal{L}_{BG}$, the network may fail to reconstruct the object of interest, leaking energy into the background [S1].

## Operating characteristics
*   **Time Complexity:** Training involves two stages: the initial MLP training (similar to standard NeRF but with fixed backbone) and the secondary MLP training. The secondary MLP is "tiny," making the per-ray evaluation cost low.
*   **Memory Complexity:** The primary benefit is post-training. The diffuse color, density, and feature vector can be baked into a 3D voxel grid, enabling real-time rendering without querying a large MLP for every sample [S1].
*   **Strengths:** Enables real-time rendering via voxel grid baking; separates geometry/diffuse from specular effects for easier manipulation and compression.
*   **Limitations:** Requires a two-stage process (MLP training followed by grid baking/optimization); relies on the quality of the initial NeRF geometry.

## Background
Deferred NeRF was introduced as a remedy to the difficulty of storing view-dependent emitted colors in a voxel grid, a problem inherent to standard NeRF which relies on $(\theta, \phi)$ and geometry feature mapping to encode view-dependent effects [S1]. The architecture was originally proposed in SNeRG [S1]. The variant Def-NeRF† introduces specific initialization and regularization techniques to improve robustness for real-time view synthesis with detail preservation [S1].

## Sources
[S1] Digging into Radiance Grid for Real-Time View Synthesis with Detail Preservation, https://doi.org/10.1007/978-3-031-19784-0_42, fetched 2026-10-26
