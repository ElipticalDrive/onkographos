# ResNet Architecture

Also called: ResNet, Residual Block, Residual Layer

## Overview
The ResNet architecture (Residual Block) is a computational layer where the input is linearly stacked with the output of the second unit and then activated [S1, unofficial]. It serves as the basic building block for residual connections in 3D and 2D convolutions [S2, unofficial]. It sets itself apart from standard convolutional layers by explicitly modeling residual functions with skip connections rather than direct mappings [S2, unofficial].

## How it works
The ResNet architecture implements a residual block where the input is added to the transformed output of a series of convolutional or linear layers [S4, unofficial]. The specific implementation varies between 2D and 3D contexts, but the core logic remains consistent: pass input through non-linear transformations, scale the result, and add the original input [S4, unofficial].

### Inputs and Outputs
- **Input**: A tensor $x$ of shape $(C_{in}, H, W)$ for 2D or $(C_{in}, D, H, W)$ for 3D [S2, unofficial].
- **Output**: A tensor of the same shape as the input, resulting from $x + F(x)$ [S4, unofficial].

### Data Structures
The residual block consists of:
1. **Convolutional Layers**: Sequential layers performing spatial filtering [S4, unofficial].
   - **3D Variant**: Two $3 \times 3 \times 3$ 3D convolutions [S2, unofficial].
   - **2D Variant**: Two 2D convolutions; kernel size is not specified in the sources [G].
2. **Activation Functions**: Applied after each convolution [S2, unofficial].
   - Standard implementations use ReLU [S4, unofficial].
   - RenderNet uses Parametric ReLU (PReLU) [S2, unofficial].
3. **Scaling Factor**: A float multiplier `res_scale` applied to the residual branch before addition [S4, unofficial]. Default value is 2 [S4, unofficial].
4. **Skip Connection**: A direct path adding the input $x$ to the scaled output [S2, unofficial].

### Numbered Steps
1. **Forward Pass through Residual Branch**: Apply the first convolutional layer to input $x$ [S4, unofficial]. Apply the activation function (e.g., ReLU or PReLU) [S2, unofficial]. Apply the second convolutional layer [S4, unofficial]. Apply the activation function again if specified by the variant [S2, unofficial].
2. **Scaling**: Multiply the output of the residual branch by `res_scale` [S4, unofficial].
3. **Skip Connection**: Add the original input $x$ to the scaled output [S4, unofficial].
4. **Return**: The result is the output of the block [S4, unofficial].

### Formulas
For a standard residual block with scaling:
$$ y = x + \text{res\_scale} \cdot F(x) $$
Where:
- $x$ is the input to the block [S4, unofficial].
- $F(x)$ is the residual mapping learned by the convolutional layers [S4, unofficial].
- $\text{res\_scale}$ is the scaling factor (default 2) [S4, unofficial].

In the Global Latent Diffusion Model variant (Linear Block), the formula is:
$$ h = \text{linear}(x) $$
$$ h_{emb} = \text{linear}(t_{emb}) $$
$$ h = h + h_{emb} $$
$$ h = \text{linear}(h) $$
$$ \text{output} = \text{linear}(x) + h $$
Where $t_{emb}$ is the timestep embedding for diffusion time step $t$ [S5].

### Parameters
- `res_scale`: Float multiplier for the residual branch. Default: 2 [S4, unofficial].
- `kernel_size`: Size of the convolution kernel. 3D blocks use $3 \times 3 \times 3$ [S2, unofficial]. 2D blocks use unspecified kernel size [G].
- `n_feats`: Number of feature channels [S4, unofficial].
- `N`: Number of linear blocks in the diffusion model variant [S5].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    Residual block for 3D or 2D feature extraction.
    Consists of two convolutions with activation, scaled residual branch, and skip connection.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, res_scale=2.0, activation='relu'):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=kernel_size, padding=1)
        self.act = nn.ReLU(inplace=True) if activation == 'relu' else nn.PReLU()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.act(out)
        out = self.conv2(out)
        out = out * self.res_scale
        out = out + residual
        return out

class LinearBlockDiffusion(nn.Module):
    """
    Linear block for Global Latent Diffusion Model.
    Implements the specific residual formula with timestep embedding.
    """
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.linear3 = nn.Linear(dim, dim)
        self.t_emb_linear = nn.Linear(dim, dim)

    def forward(self, x, t_emb):
        h = self.linear1(x)
        h_emb = self.t_emb_linear(t_emb)
        h = h + h_emb
        h = self.linear2(h)
        output = self.linear3(x) + h
        return output
```

### Edge Cases and Pitfalls
- **Channel Mismatch**: If the number of input channels does not match the output channels of the residual branch, the skip connection cannot be added directly [G].
- **Precision**: Adding scaled residuals can lead to numerical instability if `res_scale` is too large or inputs are not normalized [S4, unofficial].
- **Degenerate Input**: Zero inputs should pass through the skip connection unchanged, preserving the identity mapping [S2, unofficial].

## Subtopics

### ResNet_Grad Architecture
A variant used in inverse problems for CT scans [S3, unofficial]. It contains a sequential model with 4 layers [S3, unofficial]. Each layer consists of a GradBlock (taking operator A) followed by a ResBlock with `in_channels=2` and `out_channels=1` [S3, unofficial]. The forward pass passes input `x` through `self.model` to get `f_recon` and returns `f_recon` and `self.head(f_recon)` [S3, unofficial].

### Global Latent Diffusion Model Linear Block
A residual block with skip connections used in the global latent diffusion model $\psi_g$, implemented as a 1D analogous version of the 2D U-Net [S5]. The inputs to the second half of the linear blocks are the concatenation of the previous block’s output and the output of the corresponding first half of the linear block in a U-net fashion [S5]. It uses a specific formula involving timestep embeddings $t_{emb}$ [S5].

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of layers and input size, similar to standard convolutions [G].
- **Memory Complexity**: Slightly higher than standard convolutions due to the need to store intermediate activations for the skip connection [G].
- **Strengths**: Enables training of deeper networks; mitigates gradient flow issues; often leads to better accuracy [G].
- **Limitations**: Requires careful initialization and scaling (e.g., `res_scale`) to ensure stable training [S4, unofficial].
- **When to use**: When building deep feature extractors for 3D volumes or 2D images where gradient flow is critical [S2, unofficial].
- **When not to use**: For very shallow networks where the benefit of residual connections is negligible [G].

## Background
The specific 3D residual block variant is used in RenderNet for differentiable rendering from 3D shapes [S2, unofficial]. The scaling factor `res_scale` is a specific implementation detail found in some 3D super-resolution and compression networks [S4, unofficial]. The Global Latent Diffusion Model uses a 1D linear block variant for scene generation [S5]. The ResNet_Grad variant is applied in inverse problems for CT scans [S3, unofficial].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] RenderNet: A deep convolutional network for differentiable rendering from 3D shapes, https://doi.org/10.48550/arxiv.1806.06575, fetched 2026-10-26 (unofficial)
[S3] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
[S4] asheibanifard/EndtoEndCompression, https://github.com/asheibanifard/EndtoEndCompression, fetched 2026-10-27 (unofficial)
[S5] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29
