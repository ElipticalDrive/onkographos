# Volume-Augmented NeRF

Also called: Fluid volume augmented NeRF, Volume-Augmented Radiance Field

## Overview
Volume-Augmented NeRF is a neural rendering method designed for dynamic fluid scenes by binding explicit fluid volume values to the input of a standard Neural Radiance Field (NeRF) [S1, unofficial]. Unlike the original NeRF which assumes static scenes, this variant augments the spatial position input with a fluid volume field $V$ inferred from a differentiable Eulerian simulator, allowing the network to learn density and color variations driven by fluid flow [S1, unofficial]. It serves as the rendering component in an inverse rendering framework that jointly optimizes the simulator and renderer to match observed video sequences [S1, unofficial].

## How it works
**Inputs and Outputs:**
The network $F_\Psi$ takes three inputs:
1. Spatial position $\mathbf{x}_i$ of a sample point on a ray [S1, unofficial].
2. Viewing direction $\mathbf{d}$ [S1, unofficial].
3. Fluid volume value $v_i$ at position $\mathbf{x}_i$, obtained by interpolating the global fluid volume field $V$ [S1, unofficial].

The network outputs:
1. Volume density $\sigma_i$ [S1, unofficial].
2. View-dependent RGB color $\mathbf{c}_i$ [S1, unofficial].

**Data Structures:**
*   **Fluid Volume Field ($V$):** A 3D grid representing the Eulerian fluid volume. The grid size depends on the dataset: $40 \times 40 \times 40$ for generated datasets and $54 \times 60 \times 32$ for the DPI Dam Break dataset [S1, unofficial].
*   **Network Architecture:** A Multi-Layer Perceptron (MLP) with fully connected layers [S1, unofficial].

**Numbered Steps:**

1.  **Simulator Integration:** Assign the fluid volume field $V$ from the neural Euler simulator into the scene space [S1, unofficial].
2.  **Ray Sampling:** Emit rays $\mathbf{r}(k) = \mathbf{o} + k\mathbf{d}$ from camera position $\mathbf{o}$ and direction $\mathbf{d}$, sampling $N$ points $\mathbf{x}_i$ along the ray between near and far bounds [S1, unofficial].
3.  **Volume Interpolation:** For each sampled point $\mathbf{x}_i$, perform trilinear interpolation on the fluid volume field $V$ to obtain the scalar volume value $v_i$ [S1, unofficial].
4.  **Positional Encoding:** Apply positional encoding $\gamma(\cdot)$ to the spatial position $\mathbf{x}_i$ and viewing direction $\mathbf{d}$ [S1, unofficial].
5.  **Density and Feature Regression:**
    *   Concatenate the positional encoding $\gamma(\mathbf{x}_i)$ and the volume value $v_i$ [S1, unofficial].
    *   Pass the concatenated vector through 8 fully connected ReLU layers, each with 256 channels [S1, unofficial].
    *   Include a skip connection that concatenates the initial input $(\gamma(\mathbf{x}_i), v_i)$ to the activation of the 5th layer [S1, unofficial].
    *   Pass the output of the 8th layer through an additional fully connected layer to produce:
        *   Density $\sigma_i$, rectified using ReLU to ensure non-negativity [S1, unofficial].
        *   A 256-dimensional feature vector $\mathbf{f}$ [S1, unofficial].
6.  **Color Regression:**
    *   Concatenate the feature vector $\mathbf{f}$ with the positional encoding of the viewing direction $\gamma(\mathbf{d})$ [S1, unofficial].
    *   Process the concatenated vector through a fully connected ReLU layer with 128 channels [S1, unofficial].
    *   Pass the result through a final fully connected layer with sigmoid activation to output the RGB color $\mathbf{c}_i$ [S1, unofficial].
7.  **Volume Rendering:** Compute the pixel color $\hat{C}(\mathbf{r})$ by integrating the samples along the ray using standard volume rendering equations [S1, unofficial]:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $\delta_i$ is the distance between adjacent samples, and $T_i$ is the accumulated transmittance:
    $$
    T_i = \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right)
    $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VolumeAugmentedNeRF(nn.Module):
    def __init__(self, pos_enc_dim: int = 36, density_channels: int = 256, color_channels: int = 128):
        super().__init__()
        self.pos_enc_dim = pos_enc_dim
        # Density network: 8 FC layers
        self.density_layers = nn.ModuleList([nn.Linear(density_channels, density_channels) for _ in range(8)])
        # Output layer: density_channels -> 1 (sigma) + 256 (feature)
        self.output_layer = nn.Linear(density_channels, 1 + density_channels)
        # Color network: feature(256) + pos_enc_dim -> color_channels -> 3 (RGB)
        self.color_layer1 = nn.Linear(256 + pos_enc_dim, color_channels)
        self.color_layer2 = nn.Linear(color_channels, 3)

    def forward(self, x: torch.Tensor, d: torch.Tensor, v: torch.Tensor) -> tuple:
        """
        x: (N, 3) spatial positions
        d: (N, 3) viewing directions
        v: (N, 1) fluid volume values
        """
        # Positional encoding (standard NeRF implementation) [G]
        gamma_x = self._pos_enc(x)
        gamma_d = self._pos_enc(d)

        # Concatenate positional encoding and volume value
        h = torch.cat([gamma_x, v], dim=-1)

        # 8 fully connected ReLU layers with skip connection at 5th layer
        for i, layer in enumerate(self.density_layers):
            h = F.relu(layer(h))
            if i == 4:  # 5th layer (0-indexed)
                h = torch.cat([h, torch.cat([gamma_x, v], dim=-1)], dim=-1)

        # Output density and feature vector
        out = self.output_layer(h)
        sigma = F.relu(out[:, :1])
        feature_vec = out[:, 1:]

        # Color regression
        color_input = torch.cat([feature_vec, gamma_d], dim=-1)
        h_color = F.relu(self.color_layer1(color_input))
        rgb = torch.sigmoid(self.color_layer2(h_color))

        return sigma, rgb

    def _pos_enc(self, x: torch.Tensor) -> torch.Tensor:
        # Standard NeRF positional encoding [G]
        scales = torch.tensor([2**i for i in range(6)]).to(x.device).view(1, -1, 1)
        periodic = x.view(-1, 1, 3) * scales
        periodic = periodic.view(-1, 6 * 6)
        return torch.cat([torch.sin(periodic), torch.cos(periodic)], dim=-1)
```

**Parameters:**
*   Hidden layer size for the first 8 layers: 256 channels [S1, unofficial].
*   Hidden layer size for the view-dependent layer: 128 channels [S1, unofficial].
*   Positional encoding frequencies: Not given in the sources. Standard NeRF implementations typically use 6 frequencies per axis [G].
*   Learning rate for pre-training: $5 \times 10^{-4}$ with decay of 0.5 every 5k iterations [S1, unofficial].
*   Learning rate for joint training (simulator): $5 \times 10^{-5}$ [S1, unofficial].
*   Learning rate for joint training (renderer): $1 \times 10^{-6}$ [S1, unofficial].
*   Batch size: 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Fluid Volume Boundary:** The volume field $V$ must be correctly initialized. If a grid center is inside the initial fluid mesh, $v=1.0$; otherwise, $v=0$ [S1, unofficial].
*   **Density Non-negativity:** The density $\sigma$ must be rectified using ReLU to ensure non-negativity, as required by the volume rendering equation [S1, unofficial].
*   **Interpolation Accuracy:** Trilinear interpolation is used to map the discrete grid $V$ to continuous ray samples. This may introduce smoothing artifacts if the grid resolution is too low relative to the fluid features [S1, unofficial].

## Subtopics

### Inverse Rendering for Fluid Dynamics
A method that jointly trains a differentiable fluid simulator and the volume-augmented NeRF renderer to infer fluid dynamics from observed images [S1, unofficial]. It avoids the spatial and temporal ambiguities of particle-based representations (like NeuroFluid) by using an Eulerian volume field, allowing generalizable learning across multiple sequences rather than overfitting to a single sequence [S1, unofficial]. It is chosen when the goal is to learn generalizable fluid dynamics from video data rather than simulating a specific known sequence [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** The method requires storing a 3D fluid volume grid (e.g., $40^3$ or $54 \times 60 \times 32$ cells) and performing trilinear interpolation for each sample point on every ray [S1, unofficial]. The network inference cost is comparable to standard NeRF but with an additional input channel for volume [S1, unofficial].
*   **Measured Performance:** Trained on 4 NVIDIA RTX 3090 GPUs with a batch size of 4 [S1, unofficial]. Pre-training takes 20k iterations; joint training takes 60k iterations [S1, unofficial].
*   **Strengths:** Handles dynamic scenes where density and color change with fluid flow; avoids ambiguities of particle-based methods; allows generalizable learning across multiple sequences [S1, unofficial].
*   **Limitations:** Requires a differentiable fluid simulator to provide the volume field; performance depends on the accuracy of the Euler grid resolution [S1, unofficial].
*   **When to use:** For dynamic fluid scenes where the fluid dynamics can be modeled by an Eulerian simulator and generalizable learning is desired [S1, unofficial].
*   **When not to use:** For static scenes (standard NeRF is sufficient) or for scenes where fluid dynamics are not the primary focus or cannot be modeled by a volume field [S1, unofficial].

## Background
The method was introduced in the paper "Inferring Fluid Dynamics via Inverse Rendering" [S1, unofficial]. It extends the original NeRF [G] (Mildenhall et al., 2020) [S1, unofficial] to dynamic scenes by incorporating a fluid volume representation. The approach bridges a neural Euler simulator and a neural renderer in a joint differentiable way, allowing the simulator to be driven by scene radiance field learned from images [S1, unofficial]. It was developed to address the limitations of particle-based representations (like NeuroFluid) which suffer from ambiguities and overfitting to single sequences [S1, unofficial].

## Sources
[S1] Inferring Fluid Dynamics via Inverse Rendering, https://doi.org/10.48550/arxiv.2304.04446, fetched 2026-10-26 (unofficial)
