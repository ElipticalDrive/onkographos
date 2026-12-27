# Position-Only NeRF Field

Also called: NeRF (Fourier Encoding), NeRF MLP, NeuralRadianceField, Position-only MLP, Simplified Neural Radiance Field, Single-MLP NeRF

## Overview
A position-only NeRF field is an implicit neural representation that maps 3D spatial coordinates directly to volume density and color, omitting the viewing direction input to reduce model size and training time [S2, S4, unofficial]. Unlike the original NeRF architecture which uses a view-dependent MLP, this variant omits the viewing direction input to keep the model small enough to train quickly on a single scene [S2, unofficial]. It serves as a simplified baseline for neural radiance fields, trading view-dependent accuracy for computational efficiency [S2, unofficial].

## How it works

### Inputs and Outputs
*   **Input**: A batch of 3D points $\mathbf{x} \in \mathbb{R}^{3}$ with shape `(*batch, 3)` [S2, unofficial].
*   **Output**: A tuple of `(density, color)` where `density` has shape `(*batch, 1)` representing volume density $\sigma$, and `color` has shape `(*batch, 3)` representing RGB values [S2, unofficial].

### Data Structures
*   **HarmonicEmbedding**: A positional encoding module that maps input coordinates to a higher-dimensional space using sinusoidal functions [S4, unofficial].
*   **MLP Layers**: A sequence of linear layers with specific activation functions [S2, unofficial].
    *   Hidden layers: Linear transformations with ReLU activation [S2, unofficial].
    *   Density Head: Linear layer mapping `hidden_features` to 1 [S2, unofficial].
    *   Color Head: Linear layer mapping `hidden_features` to 3 [S2, unofficial].

### Parameters
*   `num_octaves`: Integer, typically 10. Number of octaves for the positional encoding [S2, unofficial].
*   `hidden_features`: Integer, typically 256. Width of the hidden layers [S2, unofficial].
*   `hidden_layers`: Integer, typically 4. Number of hidden linear layers in the MLP [S2, unofficial].
*   `skip_layer`: Integer, typically 2. The index of the layer where the original encoded position is concatenated with the hidden representation [S2, unofficial].
*   `iters`: Integer, typically 20000. Number of training iterations [S2, unofficial].

### Algorithm Steps

1.  **Positional Encoding**:
    Apply Fourier encoding (positional encoding) to the input 3D coordinates $\mathbf{x}$ [S4, unofficial]. This maps $\mathbf{x}$ to a higher-dimensional vector $\gamma(\mathbf{x})$ using sinusoidal functions [S1, S2, unofficial].
    $$ \gamma(\mathbf{x}) = (\sin(\mathbf{x}f_1), \cos(\mathbf{x}f_1), \dots, \sin(\mathbf{x}f_L), \cos(\mathbf{x}f_L)) $$
    where $f_1(\mathbf{x}) = \mathbf{x}$ and $L$ is determined by `num_octaves` [S1, unofficial].

2.  **MLP Forward Pass**:
    Pass the encoded vector $\gamma(\mathbf{x})$ through the MLP [S2, unofficial].
    *   Iterate through hidden layers $i = 0$ to `hidden_layers` - 1 [S2, unofficial].
    *   For each layer, apply a linear transformation followed by a ReLU activation [S2, unofficial].
    *   **Skip Connection**: If the current layer index $i$ equals `skip_layer`, concatenate the original encoded input $\gamma(\mathbf{x})$ to the hidden representation along the feature dimension [S2, unofficial].

3.  **Output Heads**:
    Split the final hidden representation into two heads:
    *   **Density Head**: Apply a linear transformation to produce a scalar value. Apply the **softplus** activation function to ensure non-negative density [S2, unofficial].
        $$ \sigma = \text{softplus}(W_{\sigma} \mathbf{h} + b_{\sigma}) $$
    *   **Color Head**: Apply a linear transformation to produce a 3D vector. Apply the **sigmoid** activation function to constrain color values to $[0, 1]$ [S2, S4, unofficial].
        $$ \mathbf{c} = \text{sigmoid}(W_{c} \mathbf{h} + b_{c}) $$

4.  **Volume Rendering**:
    The density and color outputs are used by a volume renderer [S2, unofficial]. Rays are sampled through the scene, and the field is queried at sample points [S2, unofficial]. The final pixel color is computed via alpha-compositing (transmittance-weighted sum of colors) [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class HarmonicEmbedding(nn.Module):
    """Positional encoding using sinusoidal functions. Maps input x to a higher dimensional space."""
    def __init__(self, num_octaves=10):
        super().__init__()
        self.num_octaves = num_octaves

    def forward(self, x):
        # x shape: (*, 3)
        device = x.device
        batch_shape = x.shape[:-1]
        freq_bands = 2.0 ** torch.arange(self.num_octaves, device=device)
        
        # sin(2^l * pi * x) and cos(2^l * pi * x)
        sin_vals = torch.sin(x.unsqueeze(1).unsqueeze(-1) * freq_bands.unsqueeze(0).unsqueeze(-1) * math.pi)
        cos_vals = torch.cos(x.unsqueeze(1).unsqueeze(-1) * freq_bands.unsqueeze(0).unsqueeze(-1) * math.pi)
        
        encoded = torch.cat([sin_vals, cos_vals], dim=-1)
        return encoded.view(*batch_shape, -1)

class PositionOnlyNeRFField(nn.Module):
    """Position-only NeRF field. Maps 3D coordinates to density and color."""
    def __init__(self, hidden_features=256, hidden_layers=4, skip_layer=2, num_octaves=10):
        super().__init__()
        self.num_octaves = num_octaves
        self.skip_layer = skip_layer
        input_dim = 3 * num_octaves * 2
        
        self.layers = nn.ModuleList()
        for i in range(hidden_layers):
            in_dim = input_dim if i == 0 else hidden_features
            self.layers.append(nn.Linear(in_dim, hidden_features))
            self.layers.append(nn.ReLU())
            
        self.density_head = nn.Linear(hidden_features, 1)
        self.color_head = nn.Linear(hidden_features, 3)
        self.harmonic_embedding = HarmonicEmbedding(num_octaves)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (*, 3) representing 3D coordinates.
        Returns:
            density: Tensor of shape (*, 1)
            color: Tensor of shape (*, 3)
        """
        encoded_x = self.harmonic_embedding(x)
        h = encoded_x
        for i in range(0, len(self.layers), 2):
            h = self.layers[i](h)
            if i // 2 == self.skip_layer:
                h = torch.cat([h, encoded_x], dim=-1)
            h = self.layers[i+1](h)
            
        density = torch.nn.functional.softplus(self.density_head(h))
        color = torch.sigmoid(self.color_head(h))
        return density, color
```

### Edge Cases and Pitfalls
*   **Non-negative Density**: Density must be non-negative for volume rendering to be physically meaningful. Softplus activation is applied to the density head output to ensure this [S2, unofficial].
*   **Color Range**: Color values must be in $[0, 1]$. Sigmoid activation on the color head ensures this [S2, S4, unofficial].
*   **View Dependence**: This model does not account for view-dependent effects (specularities, reflections) [S2, unofficial].
*   **Precision**: Fourier encoding can be sensitive to the scale of input coordinates. Coordinates should be normalized (e.g., to a unit ball or cube) before encoding [S1, unofficial].

## Subtopics

### Unbounded inward-facing scene parameterization
Not given in the sources. [Link](957-unbounded-inward-facing-scene-parameterization.md)

### Tiny NeRF
Not given in the sources. [Link](1275-tiny-nerf.md)

### MLPRender_Fea
Not given in the sources. [Link](2414-mlprender-fea.md)

### View-Dependent MLP
A NeRF variant using a single Multi-Layer Perceptron (MLP) to map 5D coordinates (3D location and 2D viewing direction) to color and volume density, replacing the original two-MLP (coarse/fine) architecture to halve the number of parameters [S5, unofficial]. [Link](2444-view-dependent-mlp.md)

### NeUDF Network Architecture
Not given in the sources. [Link](3732-neudf-network-architecture.md)

### InstantNGP Network Architecture
Not given in the sources. [Link](5049-instantngp-network-architecture.md)

### Neural Depth Fields (NeDF)
Not given in the sources. [Link](21101-neural-depth-fields-nedf.md)

## Operating characteristics

*   **Time Complexity**: Training time is significantly faster than view-dependent NeRF due to the reduced number of parameters and simpler input space [S2, unofficial].
*   **Memory Complexity**: Lower memory footprint compared to view-dependent NeRF because the MLP does not need to encode viewing direction [S2, unofficial].
*   **Performance**: On small MLPs, results may be blurred but clearly 3D. Training is fast on GPU and runs on CPU, albeit more slowly [S2, unofficial].
*   **Strengths**: Fast training, low memory usage, simple implementation. Suitable for Lambertian scenes or rapid prototyping.
*   **Limitations**: Cannot model view-dependent effects (specularities, reflections). Quality may be lower than view-dependent NeRF for complex materials.
*   **When to Use**: When view dependence is negligible, when training resources are limited, or for baseline comparisons.
*   **When Not to Use**: For scenes with strong specularities or anisotropic reflections.

## Background

The Position-Only NeRF field is a simplified variant of the original Neural Radiance Fields (NeRF) proposed by Mildenhall et al. in 2020 [S2, S5, unofficial]. The original NeRF used two MLPs (coarse and fine) and a view-dependent MLP to model 5D coordinates (3D position + viewing direction) [S5, unofficial]. The position-only variant removes the view-dependent component, mapping only 3D position to density and color [S2, S4, unofficial]. This simplification halves the number of parameters compared to the original two-MLP architecture and simplifies camera pose parameters for structured light fields [S5, unofficial]. The use of Fourier encoding for coordinates was introduced in Factor Fields as a way to enable high-frequency signal representation in MLPs [S1, unofficial].

## Sources

[S1] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S2] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S3] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S4] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S5] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
