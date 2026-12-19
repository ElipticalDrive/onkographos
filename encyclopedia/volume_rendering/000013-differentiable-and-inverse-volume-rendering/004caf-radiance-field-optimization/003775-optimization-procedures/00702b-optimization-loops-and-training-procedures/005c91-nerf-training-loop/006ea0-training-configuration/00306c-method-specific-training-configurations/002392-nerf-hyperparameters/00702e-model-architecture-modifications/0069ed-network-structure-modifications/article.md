# Network Structure Modifications
## Overview
Network Structure Modifications alter the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ by modifying the input space, network topology, or output space [Parent]. Unlike the baseline NeRF [Parent](3065-nerf-hyperparameters.md), which uses a monolithic MLP, these architectures employ specialized branches, hybrid structures, or multi-input/output designs to improve rendering quality, training speed, or semantic consistency [Network Architectures](15530-network-architectures.md).

## Shared principles
The baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. The rendering process integrates these outputs along rays using standard volume rendering equations [G]. Most modifications in this family retain the core volume rendering equation and the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) [G]. The modifications generally fall into three categories: Input Space Augmentation, Network Topology Changes, and Output Space Extension [Parent].

## Subtopics

### [Network Architectures](15530-network-architectures.md)
Network Architectures refers to structural modifications of the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ [Network Architectures](15530-network-architectures.md). These modifications alter the input space, network topology, or output space to address specific challenges such as dynamic scenes, noise, semantic understanding, or computational efficiency [Network Architectures](15530-network-architectures.md). Unlike the baseline NeRF [Parent](3065-nerf-hyperparameters.md), which uses a monolithic MLP, these architectures employ specialized branches, hybrid structures, or multi-input/output designs to improve rendering quality, training speed, or semantic consistency [Network Architectures](15530-network-architectures.md).

**Standard Baseline Parameters:** The baseline NeRF uses an MLP with 8 hidden layers and 256 units per layer [G]. Positional encoding $\gamma(\cdot)$ is applied to inputs $\mathbf{x}$ and $\mathbf{d}$ [G].

**Specific Architectural Variants:**
*   **Dynamic Scene Network Architecture:** Divides dynamic scenes into static and dynamic parts modeled by two separate MLPs [Network Architectures](15530-network-architectures.md).
    *   **Inputs:** Dynamic Network $F_{\Theta}^{dy}$ takes positional encoding of position $\gamma(\mathbf{x})$, direction $\gamma(\mathbf{d})$, and time $\gamma(t)$. Static Network $F_{\Theta}^{st}$ takes positional encoding of position $\gamma(\mathbf{x})$ and direction $\gamma(\mathbf{d})$ [Network Architectures](15530-network-architectures.md).
    *   **Outputs:** Dynamic Network outputs color $\mathbf{c}_t$, density $\sigma_t$, scene flow $\mathcal{F}_t$, and disocclusion weights $\mathcal{W}_t$. Static Network outputs color $\mathbf{c}$, density $\sigma$, and blending weight $v$ [Network Architectures](15530-network-architectures.md).
    *   **Formulas:**
        $$ (\mathbf{c}_t, \sigma_t, \mathcal{F}_t, \mathcal{W}_t) = F_{\Theta}^{dy}(\gamma(\mathbf{x}), \gamma(\mathbf{d}), \gamma(t)) \quad (22) $$
        $$ (\mathbf{c}, \sigma, v) = F_{\Theta}^{st}(\gamma(\mathbf{x}), \gamma(\mathbf{d})) \quad (23) $$
        where $\gamma(\cdot)$ denotes positional encoding [Network Architectures](15530-network-architectures.md).
    *   **Steps:** Use equidistant sampling to obtain spatial points along rays, instead of hierarchical sampling. Use predicted scene flow $\mathcal{F}_t$ to establish inter-frame relationship for time consistency. Jointly optimize camera parameters and MLPs $F_{\Theta}^{dy}, F_{\Theta}^{st}$ [Network Architectures](15530-network-architectures.md).

*   **NeRF Network Architecture with Blend Weight Field:** Extends the radiance field with a blend weight field $F_{\Delta w}$ to handle dynamic human bodies [Network Architectures](15530-network-architectures.md).
    *   **Parameters:** Sampling uses single-level NeRF, sampling 64 points along each camera ray. Appearance code dimension is 128. Blend weight field code dimension is 128 [Network Architectures](15530-network-architectures.md).
    *   **Network Layout:** Radiance fields $F_\sigma, F_c$ follow original NeRF. Blend weight field $F_{\Delta w}$ is almost same as $F_\sigma$, except the final output layer has 24 channels and applies $\exp(\cdot)$ to the output [Network Architectures](15530-network-architectures.md).
    *   **Steps:** Train parameters of $F_\sigma, F_c, F_{\Delta w}$, appearance codes $\{\mathbf{l}_i\}$, and blend weight field codes $\{\boldsymbol{\psi}_i\}$ jointly over the input video. Learn neural blend weight fields under novel human poses using equation (9) from the source [Network Architectures](15530-network-architectures.md).

*   **Residual-NeRF-S:** An ablation variant of Residual-NeRF where background and residual NeRFs are merged by simply adding their outputs before activation, instead of using a Mixnet [Network Architectures](15530-network-architectures.md).
    *   **Formulas:**
        $$ \hat{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-(\sigma_{bg} + \sigma_{res})_i \delta_i)) (\mathbf{c}_{bg} + \mathbf{c}_{res})_i \quad (8) $$
        with
        $$ \mathbf{c}_{bg+res} = S(\mathbf{c}'_{bg} + \mathbf{c}'_{res}) $$
        $$ (\mathbf{c}'_{bg}, \sigma_{bg}) = \Phi_{bg}(h(\mathbf{x}, y, z, \theta, \phi)) $$
        $$ (\mathbf{c}'_{res}, \sigma_{res}) = \Phi_{res}(h(\mathbf{x}, y, z, \theta, \phi)) $$
        $$ S(\mathbf{x}) = \frac{1}{1 + e^{-\mathbf{x}}} $$
        where $S(\cdot)$ is the sigmoid activation [Network Architectures](15530-network-architectures.md).
    *   **Comparison:** Residual-NeRF-S produces worse depth and view reconstruction compared to Residual-NeRF with Mixnet, especially for partially opaque objects [Network Architectures](15530-network-architectures.md).

*   **OccNet:** Occupancy Networks, a single-level version of NeRF that does not leverage positional encodings [Network Architectures](15530-network-architectures.md).
    *   **Performance:** 2D Images: 13.90 PSNR / 0.437 SSIM. Radiance Field: 20.60 PSNR / 0.849 SSIM. Training Time: 02:17 / 100:23. Model Size: 0.38 / 0.43 [Network Architectures](15530-network-architectures.md).

*   **Pyramid NeRF:** Accomplishes rapid NeRF training and inference through the application of an image pyramid and a strategy based on frequency optimization [Network Architectures](15530-network-architectures.md).
    *   **Steps:** Utilizes a 'low-frequency-first, high-frequency-second' approach. Substitutes large MLPs with thousands of smaller ones via progressive segmentation. Introduces a sampling approach that is aware of depth to enhance rendering quality and hasten training convergence [Network Architectures](15530-network-architectures.md).
    *   **Performance:** Enhances training speed by 15x and inference speed by 805x relative to the original NeRF [Network Architectures](15530-network-architectures.md).

*   **MobileNeRF Architectures (A, F, H):** MobileNeRF exploits the polygon rasterization pipeline for efficient neural field rendering on mobile architectures [Network Architectures](15530-network-architectures.md).
    *   **Parameters:** MLPs A and F use the MLP designed in NeRF, with hidden layer sizes increased from 256 to 384. Small MLP H is same as the small MLP used in SNeRG, with two hidden layers, each consisting 16 neurons [Network Architectures](15530-network-architectures.md).
    *   **Usage:** MLPs A and F are not used during inference, allowing more time on training [Network Architectures](15530-network-architectures.md).

### [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md)
The multi-input MLP (mi-MLP) is a network structure modification for Neural Radiance Fields (NeRF) that incorporates the raw input embeddings (3D location and viewing direction) into every layer of the MLP, rather than only at the input layer [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md). It solves the overfitting problem in few-shot view synthesis by creating shorter paths between inputs and outputs, allowing the model to synthesize high-quality details with fewer parameters while preserving overall model capacity [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md). Unlike vanilla NeRF, which relies on deep hierarchical mappings to implicitly encode input awareness, mi-MLP ensures each layer is explicitly aware of the input embeddings, alleviating overfitting without requiring architectural changes to the input or output spaces [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Inputs and Outputs:**
*   **Input:** A 5D coordinate vector $\mathbf{x} = [\mathbf{p}, \mathbf{d}]$, where $\mathbf{p} \in \mathbb{R}^3$ is the 3D spatial position and $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   **Output:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ (typically modeled separately in the full mi-MLP framework, but the core mi-MLP structure applies to the feature extraction path) [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Data Structures:**
The network consists of $L_{layers}$ linear layers followed by activation functions [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $\mathbf{x}$: Input vector.
*   $\gamma_L(\mathbf{x})$: Positional encoding of $\mathbf{x}$, mapped to $\mathbb{R}^{d_1}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $\mathbf{f}_i$: Feature vector at layer $i$, size $\mathbb{R}^{d_2}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $\mathbf{W}_i$: Weight matrix for layer $i$, size $\mathbb{R}^{d_2 \times (d_1 + d_2)}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $\mathbf{b}_i$: Bias vector for layer $i$, size $\mathbb{R}^{d_2}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Positional Encoding:**
The input $\mathbf{x}$ is encoded using $\gamma_L(\mathbf{x})$:
$$ \gamma_L(\mathbf{x}) = (\sin(2^0 \mathbf{x}), \cos(2^0 \mathbf{x}), \dots, \sin(2^{L-1} \mathbf{x}), \cos(2^{L-1} \mathbf{x})) $$
where $L$ is a hyperparameter controlling the number of frequency bands [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Algorithm:**
1.  **Encode Input:** Compute $\mathbf{e} = \gamma_L(\mathbf{x})$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
2.  **First Layer:** Compute $\mathbf{f}_1 = \phi_1(\mathbf{e})$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
3.  **Subsequent Layers:** For each layer $i$ from 2 to $L_{layers}$:
    *   Concatenate the encoded input $\mathbf{e}$ with the previous layer's output $\mathbf{f}_{i-1}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
    *   Apply the linear transformation and activation:
        $$ \mathbf{f}_i = \epsilon(\mathbf{W}_i [\mathbf{e}, \mathbf{f}_{i-1}]^T + \mathbf{b}_i) $$
        where $\epsilon$ is the activation function (default ReLU) [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
4.  **Output:** The final feature $\mathbf{f}_{L_{layers}}$ is passed to output heads for $\sigma$ and $\mathbf{c}$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Detailed Layer Computation:**
For the $j$-th element of the output feature $\mathbf{f}_i$, denoted $\phi_i^j$, the computation is:
$$ \phi_i^j(\mathbf{e}) = \epsilon\left( \mathbf{w}_i^{j0} \mathbf{e} + \mathbf{w}_i^{j1} \mathbf{f}_{i-1} + b_i^j \right) $$
where:
*   $\mathbf{w}_i^{j0} \in \mathbb{R}^{1 \times d_1}$ are the weights connecting the input embedding to the $j$-th neuron [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $\mathbf{w}_i^{j1} \in \mathbb{R}^{1 \times d_2}$ are the weights connecting the previous layer's output to the $j$-th neuron [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   $b_i^j$ is the bias term [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Parameters:**
*   **$L$ (Frequency Bands):** Hyperparameter in $\gamma_L(\mathbf{x})$. Not given in the sources.
*   **Weight Initialization:** Default PyTorch initialization is used. This ensures $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   **Activation:** ReLU is the default [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def positional_encoding(x, L):
    scales = torch.tensor([2**k for k in range(L)], dtype=x.dtype, device=x.device)
    x_expanded = x.unsqueeze(-1) * scales.unsqueeze(0).unsqueeze(0)
    sin_enc = torch.sin(x_expanded)
    cos_enc = torch.cos(x_expanded)
    return torch.cat([sin_enc, cos_enc], dim=-1)

class MiMLP(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=256, num_layers=8, freq_bands=10):
        super(MiMLP, self).__init__()
        self.freq_bands = freq_bands
        self.pe_dim = 4 * freq_bands
        
        # Layer 1: f1 = phi1(gamma_L(x))
        self.layer1 = nn.Linear(self.pe_dim, hidden_dim)
        self.relu = nn.ReLU()
        
        # Layers 2 to N: fi = phi_i(f_{i-1}, gamma_L(x))
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim + self.pe_dim, hidden_dim) 
            for _ in range(num_layers - 1)
        ])
        
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        x_encoded = positional_encoding(x, self.freq_bands)
        
        # First layer
        f_prev = self.relu(self.layer1(x_encoded))
        
        # Subsequent layers
        for layer in self.layers:
            combined = torch.cat([x_encoded, f_prev], dim=-1)
            f_prev = self.relu(layer(combined))
            
        sigma = self.sigma_head(f_prev)
        color = self.color_head(f_prev)
        
        return sigma, color
```

**Edge Cases and Pitfalls:**
*   **Gradient Amplitude:** During early training, vanilla MLPs result in similar gradient amplitudes for all layers. mi-MLP ensures deeper layers (close to outputs) are updated with large gradients while shallower layers have extremely small ones. This is due to the ratio of gradient amplitudes between adjacent layers being $\ge 1$ with high probability when $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).
*   **Weight Initialization:** The default PyTorch initialization must satisfy $\|\mathbf{w}_i^{j1}\|_1 \in (0, 1]$ to maintain the desired gradient flow properties [Multi-input MLP (mi-MLP)](16599-multi-input-mlp-mi-mlp.md).

#### NeRF Model Architecture
*   **Definition:** The neural network architecture for NeRF, consisting of dense layers with ReLU activations, potentially using view directions as input [S1, unofficial].
*   **Parameters:**
    *   `D`: The depth of the network (number of hidden layers). Default is 8 [S1, unofficial].
    *   `input_ch_views`: The number of input channels for view directions. Default is 3 [S1, unofficial].
    *   `output_ch`: The number of output channels. Default is 4 (RGB + density) [S1, unofficial].
    *   `use_viewdirs`: Boolean flag to determine if view directions are used as input to the network [S1, unofficial].

## Background
The baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. The rendering process integrates these outputs along rays using standard volume rendering equations [G].

Most modifications in this family retain the core volume rendering equation but alter one or more of the following components:
1.  **Input Space:** Augmenting $\mathbf{x}$ and $\mathbf{d}$ with external feature vectors or conditioning signals [G].
2.  **Network Topology:** Replacing the monolithic MLP with specialized branches, modular experts, or hybrid structures [G].
3.  **Output Space:** Extending the output tuple $(\sigma, \mathbf{c})$ to include additional fields [G].

## Sources
[S1] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
