# Multi-input MLP (mi-MLP)
Also called: mi-MLP, per-layer inputs incorporation

## Overview
The multi-input MLP (mi-MLP) is a network structure modification for Neural Radiance Fields that incorporates the raw input embeddings (3D location and viewing direction) into every layer of the MLP, rather than only at the input layer [S1]. It addresses the overfitting problem in few-shot view synthesis by creating shorter paths between inputs and outputs, allowing synthesis with fewer parameters while preserving overall model capacity [S1]. Unlike vanilla NeRF, which relies on deep hierarchical mappings to implicitly encode input awareness, mi-MLP ensures each layer is explicitly aware of the input embeddings, alleviating overfitting without requiring architectural changes to the input or output spaces [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 5D coordinate vector $\mathbf{x} = [\mathbf{p}, \mathbf{d}]$, where $\mathbf{p} \in \mathbb{R}^3$ is the 3D spatial position and $\mathbf{d}$ represents the viewing direction [S1].
*   **Output:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$, typically modeled through separate output heads after the feature extraction path [S1].

**Data Structures:**
The network consists of $N$ linear layers followed by activation functions [S1].
*   $\mathbf{x}$: Input vector of dimension 5 [S1].
*   $\gamma_L(\mathbf{x})$: Positional encoding of $\mathbf{x}$, mapped to $\mathbb{R}^{d_1}$ [S1].
*   $\mathbf{f}_i$: Feature vector at layer $i$, size $\mathbb{R}^{d_2}$ [S1].
*   $\mathbf{w}_i^{j0} \in \mathbb{R}^{1 \times d_1}$: Weights connecting the input embedding to the $j$-th neuron of layer $i$ [S1].
*   $\mathbf{w}_i^{j1} \in \mathbb{R}^{1 \times d_2}$: Weights connecting the previous layer's output to the $j$-th neuron of layer $i$ [S1].
*   $\mathbf{b}_i \in \mathbb{R}^{d_2}$: Bias vector for layer $i$ [S1].

**Positional Encoding:**
The input $\mathbf{x}$ is encoded using $\gamma_L(\mathbf{x})$ [S1]:
$$ \gamma_L(\mathbf{x}) = (\sin(2^0 \mathbf{x}), \cos(2^0 \mathbf{x}), \dots, \sin(2^{L-1} \mathbf{x}), \cos(2^{L-1} \mathbf{x})) $$
where $L$ is a hyperparameter controlling the number of frequency bands [S1].

**Algorithm:**
1.  **Encode Input:** Compute $\mathbf{e} = \gamma_L(\mathbf{x})$ [S1].
2.  **First Layer:** Compute $\mathbf{f}_1 = \phi_1(\mathbf{e})$ [S1].
3.  **Subsequent Layers:** For each layer $i$ from 2 to $N$:
    *   Concatenate the encoded input $\mathbf{e}$ with the previous layer's output $\mathbf{f}_{i-1}$ [S1].
    *   Apply the linear transformation and activation: $\mathbf{f}_i = \epsilon(\mathbf{W}_i [\mathbf{e}, \mathbf{f}_{i-1}]^T + \mathbf{b}_i)$, where $\epsilon$ is the activation function (default ReLU) [S1].
4.  **Output:** The final feature $\mathbf{f}_N$ is passed to output heads for $\sigma$ and $\mathbf{c}$ [S1].

**Detailed Layer Computation:**
For the $j$-th element of the output feature $\mathbf{f}_i$, denoted $\phi_i^j$, the computation is [S1]:
$$ \phi_i^j(\gamma_L(\mathbf{x})) = \epsilon\left( \mathbf{w}_i^{j0} \gamma_L(\mathbf{x}) + \mathbf{w}_i^{j1} \mathbf{f}_{i-1} + b_i^j \right) $$
where $\epsilon$ denotes the activation function (default ReLU) [S1].

**Parameters:**
*   **$L$ (Frequency Bands):** Hyperparameter in $\gamma_L(\mathbf{x})$. Not given in the sources.
*   **Weight Initialization:** Default PyTorch initialization is used, which satisfies $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ [S1].
*   **Activation:** ReLU is the default [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def positional_encoding(x, L):
    """
    Computes gamma_L(x) as defined in the source.
    x: Tensor of shape (..., 5)
    L: Integer, number of frequency bands.
    Returns: Tensor of shape (..., 4*L)
    """
    scales = torch.tensor([2**k for k in range(L)], dtype=x.dtype, device=x.device)
    x_expanded = x.unsqueeze(-1) * scales.unsqueeze(0).unsqueeze(0)
    sin_enc = torch.sin(x_expanded)
    cos_enc = torch.cos(x_expanded)
    return torch.cat([sin_enc, cos_enc], dim=-1)

class MiMLP(nn.Module):
    def __init__(self, hidden_dim=256, num_layers=8, freq_bands=10):
        super(MiMLP, self).__init__()
        self.freq_bands = freq_bands
        self.pe_dim = 4 * freq_bands
        self.relu = nn.ReLU()
        
        # Layer 1: f1 = phi1(gamma_L(x))
        self.layer1 = nn.Linear(self.pe_dim, hidden_dim)
        
        # Layers 2 to N: fi = phi_i(f_{i-1}, gamma_L(x))
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim + self.pe_dim, hidden_dim) 
            for _ in range(num_layers - 1)
        ])
        
        # Output heads
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        # 1. Encode input
        x_encoded = positional_encoding(x, self.freq_bands)
        
        # 2. First layer
        f_prev = self.relu(self.layer1(x_encoded))
        
        # 3. Subsequent layers
        for layer in self.layers:
            combined = torch.cat([x_encoded, f_prev], dim=-1)
            f_prev = self.relu(layer(combined))
            
        # 4. Output
        sigma = self.sigma_head(f_prev)
        color = self.color_head(f_prev)
        
        return sigma, color
```

**Edge Cases and Pitfalls:**
*   **Gradient Amplitude:** During early training, vanilla MLPs result in similar gradient amplitudes for all layers, whereas mi-MLP ensures deeper layers (close to outputs) are updated with large gradients and shallower layers with extremely small ones [S1].
*   **Gradient Ratio:** The ratio of gradient amplitudes between adjacent layers is given by $\| \frac{\partial \mathcal{L}}{\partial \mathbf{w}_i} \|_1 / \| \frac{\partial \mathcal{L}}{\partial \mathbf{w}_{i-1}} \|_1 = \frac{1}{d_2} \sum_{j=1}^{d_2} \frac{\|\gamma_L(\mathbf{x})\|_1 + \|\mathbf{f}_{i-1}\|_1}{\|\sum \mathbf{w}_i^{j1}\|_1 \cdot \{\|\gamma_L(\mathbf{x})\|_1 + \|\mathbf{f}_{i-2}\|_1\}}$, which holds $\ge 1$ with high probability during early training when $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ [S1].
*   **Weight Initialization:** The default PyTorch initialization must satisfy $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ to maintain the desired gradient flow properties [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** mi-MLP boosts the PSNR of the baseline from 14.73 to 24.23 on few-shot view synthesis benchmarks [S1].
*   **Strengths:** Prevents overfitting in few-shot scenarios without reducing model capacity; preserves high-frequency detail synthesis; acts as a plug-and-play solution to existing NeRF-based pipelines [S1].
*   **Limitations:** Requires weight initialization satisfying $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ to maintain gradient flow properties [S1].

## Background
The mi-MLP was introduced in the paper "Is Vanilla MLP in Neural Radiance Field Enough for Few-Shot View Synthesis?" (CVPR 2024) [S1]. It addresses the observation that trivially reducing model parameters alleviates overfitting but harms detail synthesis, providing an orthogonal method from the perspective of network structure [S1].

## Sources
[S1] Is Vanilla MLP in Neural Radiance Field Enough for Few-Shot View Synthesis?, https://doi.org/10.1109/cvpr52733.2024.01918, fetched 2026-10-26
