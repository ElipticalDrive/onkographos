# End-to-End Reconstruction Model Architecture

Also called: Simultaneous Reconstruction and Denoising Model, End-to-end differentiable architecture, Sinogram-Based Tomography Reconstruction, g(r) model

## Overview
The End-to-End Reconstruction Model Architecture is a deep learning method for tomographic reconstruction that directly maps a noisy sinogram into a denoised 3D volume, combining reconstruction and denoising in a single differentiable pass [S1, unofficial]. It addresses the ill-conditioning of the Radon transform, which typically amplifies noise and artifacts in filtered back-projection (FBP), by learning to mitigate these errors jointly [S1, unofficial]. Unlike [Deep Image Prior Reconstruction](1221-deep-image-prior-reconstruction.md) which optimizes weights implicitly per instance, or [R2-Gaussian](6090-r2-gaussian.md) which uses explicit Gaussian processes, this architecture uses two explicit U-Net networks connected by a differentiable Radon back-projection operator to learn a fixed mapping from sensor readings to volume [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Noisy sinogram $r$ (sensor readings).
*   **Output:** Reconstructed volume $x$ (denoised image).

**Data Structures:**
The model consists of two U-Net instances, $g_1$ and $g_2$, connected by the Radon back-projection operator $A^T$ [S1, unofficial].
*   $g_1$: Processes the sinogram $r$ and outputs a multi-channel sinogram [S1, unofficial].
*   $A^T$: The transpose of the discrete Radon transform $A$, performing back-projection [S1, unofficial].
*   $g_2$: Receives the back-projected images and outputs the final reconstruction [S1, unofficial].

**Formulas:**
The core mapping is defined as [S1, unofficial]:
$$ g(r) = g_2 (A^T g_1 (r)) $$
Where:
*   $g(r)$ is the reconstructed volume.
*   $r$ is the noisy input sinogram.
*   $g_1$ is the first U-Net.
*   $A^T$ is the Radon back-projection operator.
*   $g_2$ is the second U-Net.

**Parameters:**
*   **U-Net Sizes:** The architecture supports various scales: XXS, XS, S, S-64, M, L, XL, XXL. The difference between S and S-64 is the number of channels [S1, unofficial].
*   **Residual Block Channels:** Channels are doubled every two strided convolutions [S1, unofficial].
    *   First block of XXS, XS, S uses 32 channels.
    *   First block of S-64, M, L, XL, XXL uses 64 channels [S1, unofficial].
*   **Residual Blocks per U-Net Block:** The number depends on the resolution and model size (see Table C in [S1, unofficial]).
*   **Channels for Radon Backprojection:**
    *   Smallest model (XXS $g_1$, S-64 $g_2$) uses 16 channels.
    *   Other end-to-end models use 32 channels [S1, unofficial].

**Numbered Steps:**
1.  **Preprocessing:** The input sinogram $r$ passes through an "Embedding Conv 2D" layer [S1, unofficial].
2.  **First Network ($g_1$):** The output of the embedding layer enters a U-Net Block [S1, unofficial]. The U-Net consists of down-sampling and up-sampling blocks [S1, unofficial].
    *   *Down-sampling Block:* A strided convolution followed by a sequence of residual blocks [S1, unofficial].
    *   *Up-sampling Block:* Takes the output of the previous block, doubles resolution via bilinear up-sampling, and concatenates it with the skip connection from the corresponding down-sampling block [S1, unofficial]. The concatenated channels are weighted using channel attention, shrunk via a $1 \times 1$ convolution, and processed by a sequence of residual blocks [S1, unofficial].
    *   *Multi-input Handling:* For blocks with multiple inputs (e.g., skip connections), up-sample each input to the largest resolution using bilinear up-sampling, then concatenate all inputs on the channel dimension [S1, unofficial].
    *   The final convolution of $g_1$ reduces the number of channels before the back-projection step [S1, unofficial].
3.  **Back-Projection:** The multi-channel output of $g_1$ is transformed into images using Radon back-projection ($A^T$) [S1, unofficial]. Each channel of the output is transformed into an image [S1, unofficial].
4.  **Positional Embedding:** The first layer of $g_2$ concatenates the input (shape $(ch, 256, 256)$) with a 4-dimensional positional embedding (shape $(4, 256, 256)$) to encode pixel coordinates [S1, unofficial]. This is processed by a "Pos Features Conv 2D" layer [S1, unofficial].
5.  **Second Network ($g_2$):** The concatenated input passes through a sequence of U-Net Blocks (structured identically to $g_1$) to produce the final reconstruction [S1, unofficial].
6.  **Training:** The model is trained end-to-end by jointly optimizing $g_1$ and $g_2$ to minimize an image reconstruction loss, leveraging the differentiability of $A^T$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, is_downsample=True, num_res_blocks=1):
        super().__init__()
        self.is_downsample = is_downsample
        if is_downsample:
            self.down_conv = nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1)
            self.res_blocks = nn.Sequential(*[ResidualBlock(out_ch, out_ch) for _ in range(num_res_blocks)])
        else:
            self.up_conv = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
            self.attention = ChannelAttention(out_ch * 2)
            self.fuse_conv = nn.Conv2d(out_ch * 2, out_ch, 1)
            self.res_blocks = nn.Sequential(*[ResidualBlock(out_ch, out_ch) for _ in range(num_res_blocks)])

    def forward(self, x, skip=None):
        if self.is_downsample:
            x = self.down_conv(x)
            x = self.res_blocks(x)
            return x
        else:
            x = self.up_conv(x)
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
                x = self.attention(x)
                x = self.fuse_conv(x)
            x = self.res_blocks(x)
            return x

class RadonBackProjection(nn.Module):
    """
    Differentiable Radon back-projection operator A^T.
    Maps each channel of the multi-channel sinogram to a 2D image.
    Note: The exact differentiable kernel implementation is not provided in the source [S1, unofficial].
    A standard differentiable back-projection routine should be implemented here.
    """
    def __init__(self, num_channels, img_size=256):
        super().__init__()
        self.num_channels = num_channels
        self.img_size = img_size

    def forward(self, sinogram):
        # sinogram shape: (batch, num_channels, H_sinogram, W_sinogram)
        # Output shape: (batch, num_channels, img_size, img_size)
        # [G] Standard differentiable back-projection logic iterates over angles and distributes values.
        return back_project_radon(sinogram)

def back_project_radon(sinogram):
    # [G] Stub for differentiable Radon back-projection.
    # Maps sinogram channels to 2D images. Must preserve gradients.
    pass

class EndToEndReconstructionModel(nn.Module):
    def __init__(self, g1_config, g2_config, num_bp_channels=32):
        super().__init__()
        self.g1_embedding = nn.Conv2d(1, 32, 3, padding=1)
        self.g1_unet = UNetNet(g1_config)
        self.bp = RadonBackProjection(num_bp_channels)
        self.pos_features_conv = nn.Conv2d(num_bp_channels + 4, 32, 3, padding=1)
        self.g2_unet = UNetNet(g2_config)

    def forward(self, r):
        x = self.g1_embedding(r)
        x = self.g1_unet(x)
        images = self.bp(x)
        batch_size, ch, h, w = images.shape
        x_coords = torch.arange(w).float().to(images.device) / w
        y_coords = torch.arange(h).float().to(images.device) / h
        xx, yy = torch.meshgrid(x_coords, y_coords, indexing='ij')
        pos_embed = torch.stack([xx, yy, xx**2, yy**2], dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1)
        pos_images = torch.cat([images, pos_embed], dim=1)
        pos_images = self.pos_features_conv(pos_images)
        reconstruction = self.g2_unet(pos_images)
        return reconstruction

class UNetNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        # [G] Placeholder for full U-Net architecture with multiple down/up blocks.
        # The exact block sequence and channel dimensions depend on the config (XXS, XS, etc.) from [S1, unofficial].
        pass

    def forward(self, x):
        return x
```

## Subtopics

### Reconstruction Unet training
This variant refers to the training procedure where the U-Net components ($g_1$ and $g_2$) are trained jointly [S1, unofficial]. The key aspect is the end-to-end optimization, where gradients flow from the image reconstruction loss through the differentiable Radon back-projection operator $A^T$ into $g_1$ [S1, unofficial]. This allows the model to learn both denoising and reconstruction jointly, mitigating reconstruction errors caused by the ill-conditioning of the Radon transform [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** The complexity is dominated by the U-Net forward passes and the Radon back-projection [S1, unofficial]. The number of parameters is lower than iterative methods that require many steps [S1, unofficial].
*   **Measured Performance:** The architecture produces more accurate reconstructions than existing approaches (like standard FBP or separate reconstruction/denoising pipelines) while using fewer parameters and less time [S1, unofficial].
*   **Strengths:** Combines reconstruction and denoising, mitigating noise amplification from the ill-conditioned Radon transform [S1, unofficial]. The multi-channel output of $g_1$ allows richer information flow [S1, unofficial].
*   **Limitations:** Requires training data [S1, unofficial]. The differentiability of the Radon back-projection is a key requirement for end-to-end training, which constrains the choice of back-projection algorithms [S1, unofficial].
*   **When to use:** When a fast, differentiable end-to-end solution for noisy tomography is needed, and training data is available [S1, unofficial].
*   **When not to use:** When interpretability of the reconstruction steps is required, or when the noise model is highly non-standard and not captured by the training data [S1, unofficial].

## Background
The method was proposed by Matteo Ronchetti and Davide Bacciu from the University of Pisa in the paper "Generative Tomography Reconstruction" (arXiv:2010.14933v2, 25 Nov 2020) [S1, unofficial]. It is inspired by filtered back-projection (FBP) but replaces the fixed linear filtration with a trainable neural network $g_1$, and adds a second network $g_2$ for denoising [S1, unofficial]. The work is part of a broader trend in differentiable tomography, leveraging the differentiability of the Radon transform to enable gradient-based optimization of deep learning models for inverse problems [S1, unofficial].

## Sources
[S1] Generative Tomography Reconstruction, https://core.ac.uk/works/91148923, fetched 2026-10-31 (unofficial)
