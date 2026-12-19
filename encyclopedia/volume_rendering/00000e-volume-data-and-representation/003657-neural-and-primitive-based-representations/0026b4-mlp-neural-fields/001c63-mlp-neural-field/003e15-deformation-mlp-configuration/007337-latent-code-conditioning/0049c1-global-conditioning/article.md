# Global Conditioning

Also called: Mapping Network

## Overview
Global conditioning encodes the entirety of a data instance's information into a single latent vector $z \in \mathbb{R}^D$ [S2, unofficial]. This vector is processed by a mapping network to produce an intermediate latent representation that conditions a shared neural field decoder [S1]. Unlike local conditioning, which distributes information across spatial regions, global conditioning treats the instance as a monolithic entity [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: A global latent code $z \in \mathbb{R}^D$ [S1].
*   Output: A transformed latent vector $w \in \mathbb{R}^{128}$ for the standard mapping network, or a 2D grid of local codes $W$ for the Global Generator variant [S1].

**Data Structures:**
*   **Mapping Network:** A sequential stack of three linear layers [S1].
*   **Global Generator:** A stack of modulated convolutional layers operating on a tensor of shape $C \times H \times W$ [S1].

**Steps (Mapping Network):**
1.  **Normalization:** The input vector $z$ is normalized [S1].
2.  **Linear Transformation:** The normalized $z$ is passed through three consecutive linear layers [S1].
3.  **Activation:** After each linear layer, a LeakyReLU activation with a negative slope of 0.2 is applied [S1].
4.  **Output:** The final output shape is 128 [S1].

**Steps (Global Generator):**
1.  **Initialization:** Initialize with a constant learnable input tensor of shape $256 \times 4 \times 4$ [S1].
2.  **First Layer:** Apply a $3 \times 3$ modulated convolution conditioned on $z$, followed by LeakyReLU(0.2) [S1].
3.  **Upsampling Pairs:** For subsequent layers, apply pairs of modulated convolutions. Each pair upsamples the spatial resolution by $2\times$ using a transposed convolution (stride 2) followed by bilinear filtering [S1].
4.  **Activation:** Apply LeakyReLU(0.2) after each convolution [S1].
5.  **Final Layer:** The final output is a $32 \times 32$ grid with 32 channels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class ModulatedConv2d(nn.Module):
    """Simplified modulated convolution applying affine modulation from z [G]."""
    def __init__(self, in_ch, out_ch, kernel_size, z_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size//2)
        self.modulation = nn.Linear(z_dim, in_ch * out_ch * kernel_size * kernel_size)

    def forward(self, x, z):
        mod = self.modulation(z).view(x.size(0), -1, 1, 1)
        weight = self.conv.weight * mod + self.conv.weight
        return nn.functional.conv2d(x, weight, self.conv.bias, padding=self.conv.padding)

class MappingNetwork(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 128)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = torch.nn.functional.layer_norm(z, (z.size(-1),))
        x = torch.nn.functional.leaky_relu(self.fc1(z_norm), negative_slope=0.2)
        x = torch.nn.functional.leaky_relu(self.fc2(x), negative_slope=0.2)
        x = torch.nn.functional.leaky_relu(self.fc3(x), negative_slope=0.2)
        return x

class GlobalGenerator(nn.Module):
    def __init__(self, z_dim: int):
        super().__init__()
        self.constant_input = nn.Parameter(torch.randn(256, 4, 4))
        self.conv1 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv2 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv3 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv4 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv5 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv6 = ModulatedConv2d(256, 256, 3, z_dim)
        self.conv7 = ModulatedConv2d(256, 32, 3, z_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.constant_input.unsqueeze(0)
        x = torch.nn.functional.leaky_relu(self.conv1(x, z), negative_slope=0.2)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.nn.functional.leaky_relu(self.conv2(x, z), negative_slope=0.2)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.nn.functional.leaky_relu(self.conv3(x, z), negative_slope=0.2)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.nn.functional.leaky_relu(self.conv4(x, z), negative_slope=0.2)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.nn.functional.leaky_relu(self.conv5(x, z), negative_slope=0.2)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = torch.nn.functional.leaky_relu(self.conv6(x, z), negative_slope=0.2)
        x = torch.nn.functional.leaky_relu(self.conv7(x, z), negative_slope=0.2)
        return x.squeeze(0)
```

**Parameters:**
*   **Activation:** LeakyReLU with negative slope 0.2 [S1].
*   **Output Dimension:** 128 [S1].
*   **Output Resolution:** $32 \times 32$ [S1]. This hyperparameter controls the spatial region size represented by each local latent code [S1].
*   **Intermediate Channels:** 256 [S1].
*   **Final Channels:** 32 [S1].

**Edge Cases:**
*   **Input Dimension:** The source specifies the output is 128 but does not explicitly state the input dimension $D$ for the mapping network, only that it accepts $z$ [S1]. [G] Assumes $D$ is determined by the preceding encoder or generator stage.

## Subtopics

### Global Generator
A variant that maps a single global latent code $z$ to a 2D grid of local latent codes $W$, representing the spatial layout of the scene [S1]. It is chosen when spatial variation of the latent code is required, unlike the standard mapping network which outputs a single vector [S1].

## Operating characteristics
*   **Complexity:** The mapping network is $O(1)$ with respect to spatial resolution, as it processes a fixed-size vector. The Global Generator is $O(H \times W)$ where $H, W$ are the output grid dimensions [G].
*   **Performance:** The mapping network is computationally lightweight. The Global Generator has significantly higher computational cost due to convolutional operations and upsampling [S1].

## Background
Global conditioning and the mapping network architecture originate from StyleGAN [S1][S2, unofficial]. The mapping network maps a global latent code to an intermediate non-linear latent space [S1]. The Global Generator variant adapts this concept to radiance fields, allowing for spatially varying latent codes [S1].

## Sources
[S1] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
