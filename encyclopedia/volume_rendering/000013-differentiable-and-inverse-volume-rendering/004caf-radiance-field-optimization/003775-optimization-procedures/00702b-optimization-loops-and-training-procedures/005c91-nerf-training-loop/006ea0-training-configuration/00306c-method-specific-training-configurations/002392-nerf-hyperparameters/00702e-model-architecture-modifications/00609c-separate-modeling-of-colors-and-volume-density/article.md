# Separate Modeling of Colors and Volume Density

Also called: Color Branch and Density Branch, Dual-Branch NeRF, Separate MLP for Color and Density

## Overview
This method addresses overfitting and artifact issues in few-shot view synthesis by decoupling the prediction of volume density (geometry) and color (appearance) into two distinct neural networks [S1]. Unlike the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) which uses a single monolithic MLP to predict both outputs synchronously, this approach employs separate branches with different positional encoding frequencies, prioritizing low-frequency information for geometry and high-frequency information for appearance [S1].

## How it works
The method replaces the single output head of the baseline NeRF with two specialized Multi-Layer Perceptrons (MLPs): a Density Branch $D_\theta$ and a Color Branch $C_\theta$ [S1]. The core innovation is the use of distinct positional encoding frequencies for the inputs of each branch, based on the assumption that geometry is smoother (lower frequency) than appearance (higher frequency) [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $\mathbf{x} \in \mathbb{R}^3$: 3D spatial coordinate.
    *   $\mathbf{d} \in \mathbb{R}^3$: Viewing direction vector.
*   **Outputs:**
    *   $\sigma \in \mathbb{R}$: Volume density.
    *   $\mathbf{c} \in \mathbb{R}^3$: View-dependent color.

### Data Structures and Parameters
The network parameters $\theta$ are split into $\theta_D$ for the Density Branch and $\theta_C$ for the Color Branch [S1].

**Hyperparameters:**
*   $L_1, L_2, L_3$: Integers controlling the number of frequency bands in the positional encoding.
*   Constraint: $L_3 \le L_1 \le L_2$ [S1].
    *   $L_1$: Frequency for Density Branch spatial input.
    *   $L_2$: Frequency for Color Branch spatial input.
    *   $L_3$: Frequency for Color Branch directional input.
*   $\gamma_L(\mathbf{v})$: Positional encoding function applied to vector $\mathbf{v}$ with $L$ frequency bands [S1].

### Network Topology and Formulas

**1. Density Branch ($D_\theta$)**
The Density Branch estimates $\sigma$ using only the spatial coordinate $\mathbf{x}$ with low-frequency encoding $L_1$ [S1]. It incorporates inputs into every layer to improve few-shot performance [S1].

For layer $i$ (where $i \ge 1$):
$$
f_1^D = \phi_1^D(\gamma_{L_1}(\mathbf{x}))
$$
$$
f_i^D = \phi_i^D(f_{i-1}^D, \gamma_{L_1}(\mathbf{x})) \quad \text{for } i \ge 2
$$
Where:
*   $\phi_i^D$ is the $i$-th layer of the Density Branch MLP [S1].
*   $f_i^D$ is the output feature of layer $i$ [S1].
*   The final volume density is $\sigma = f_{N_D}^D$ (assuming $N_D$ layers) [S1].

**2. Color Branch ($C_\theta$)**
The Color Branch estimates $\mathbf{c}$ using the spatial coordinate $\mathbf{x}$ with high-frequency encoding $L_2$ and the viewing direction $\mathbf{d}$ with frequency $L_3$ [S1]. It uses a residual connection within its layers, which the source notes is beneficial for geometry recovery [S1].

For layer $i$ (where $i \ge 1$):
$$
f_1^C = \phi_1^C(\gamma_{L_2}(\mathbf{x}))
$$
For $i \ge 2$:
$$
f_i^C = \phi_i^C(f_{i-1}^C, \gamma_{L_3}(\mathbf{d})) + f_{i-1}^C
$$
Where:
*   $\phi_i^C$ is the $i$-th layer of the Color Branch MLP [S1].
*   $f_i^C$ is the output feature of layer $i$ [S1].
*   The final color is $\mathbf{c} = f_{N_C}^C$ (assuming $N_C$ layers) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """Standard NeRF positional encoding with L frequency bands."""
    def __init__(self, L):
        super().__init__()
        self.L = L
        self.freq_bands = torch.tensor([2.0 ** i for i in range(L)], dtype=torch.float32)

    def forward(self, v):
        # v: (..., 3)
        scaled_v = v.unsqueeze(-2) * self.freq_bands.unsqueeze(0).unsqueeze(-1)
        sin_vals = torch.sin(scaled_v)
        cos_vals = torch.cos(scaled_v)
        return torch.cat([sin_vals, cos_vals], dim=-1)  # (..., 6*L)

class DensityBranch(nn.Module):
    def __init__(self, hidden_dim, num_layers, L1):
        super().__init__()
        self.pe = PositionalEncoding(L1)
        self.layers = nn.ModuleList()
        in_features = self.pe.L * 6
        
        # First layer
        self.layers.append(nn.Linear(in_features, hidden_dim))
        self.layers.append(nn.ReLU())
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim + in_features, hidden_dim))
            self.layers.append(nn.ReLU())
            
        # Output layer
        self.layers.append(nn.Linear(hidden_dim + in_features, 1))

    def forward(self, x):
        pe_x = self.pe(x)
        h = pe_x
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:  # Linear layer
                h = torch.cat([h, pe_x], dim=-1)
            h = layer(h)
        return h.squeeze(-1)

class ColorBranch(nn.Module):
    def __init__(self, hidden_dim, num_layers, L2, L3):
        super().__init__()
        self.pe_x = PositionalEncoding(L2)
        self.pe_d = PositionalEncoding(L3)
        self.layers = nn.ModuleList()
        in_features_x = self.pe_x.L * 6
        in_features_d = self.pe_d.L * 6
        
        # First layer takes only spatial input
        self.layers.append(nn.Linear(in_features_x, hidden_dim))
        self.layers.append(nn.ReLU())
        
        # Hidden layers take previous feature and direction
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim + in_features_d, hidden_dim))
            self.layers.append(nn.ReLU())
            
        # Output layer
        self.layers.append(nn.Linear(hidden_dim + in_features_d, 3))

    def forward(self, x, d):
        pe_x = self.pe_x(x)
        pe_d = self.pe_d(d)
        
        h = pe_x
        for i, layer in enumerate(self.layers):
            if i == 0:
                h = layer(h)
            else:
                h_input = torch.cat([h, pe_d], dim=-1)
                h_new = layer(h_input)
                h = h_new + h  # Residual connection
        return h

class SeparateModel(nn.Module):
    def __init__(self, hidden_dim, num_layers_density, num_layers_color, L1, L2, L3):
        super().__init__()
        self.density_branch = DensityBranch(hidden_dim, num_layers_density, L1)
        self.color_branch = ColorBranch(hidden_dim, num_layers_color, L2, L3)
        
    def forward(self, x, d):
        sigma = self.density_branch(x)
        c = self.color_branch(x, d)
        return sigma, c
```

### Edge Cases and Pitfalls
*   **Frequency Selection:** The constraint $L_3 \le L_1 \le L_2$ is critical [S1]. The method is specifically designed for few-shot scenarios where this hierarchy prevents overfitting [S1].
*   **Residual Implementation:** The residual connection in the Color Branch ($f_i^C = \phi_i^C(f_{i-1}^C, \gamma_{L3}(\mathbf{d})) + f_{i-1}^C$) must be implemented carefully to ensure stable gradient flow during training [S1].

## Operating characteristics
*   **Complexity:** The method increases the number of parameters compared to a single shared MLP because two separate networks are trained, but the Density Branch uses lower-dimensional embeddings ($L_1$), partially offsetting the cost [S1].
*   **Performance:** It significantly reduces artifacts in few-shot view synthesis compared to vanilla NeRF [S1].
*   **Strengths:** Better geometry recovery in object-centric scenes; reduced overfitting in few-shot settings [S1].
*   **Limitations:** Requires careful tuning of $L_1, L_2, L_3$ [S1].

## Background
This method was introduced in the paper "Is Vanilla MLP in Neural Radiance Field Enough for Few-Shot View Synthesis?" (CVPR 2024) [S1]. It was developed to address the limitations of the standard NeRF architecture when applied to few-shot view synthesis, where the shared MLP tends to overfit and produce geometric artifacts [S1]. The design is motivated by the observation that geometry is typically smoother than appearance [S1].

## Sources
[S1] Is Vanilla MLP in Neural Radiance Field Enough for Few-Shot View Synthesis?, https://doi.org/10.1109/cvpr52733.2024.01918, fetched 2026-10-26
