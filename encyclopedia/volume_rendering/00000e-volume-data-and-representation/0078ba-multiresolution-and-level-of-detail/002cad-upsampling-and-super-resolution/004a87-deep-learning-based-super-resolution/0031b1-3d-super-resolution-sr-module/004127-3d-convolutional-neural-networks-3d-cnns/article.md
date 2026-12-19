# 3D Convolutional Neural Networks (3D CNNs)
Also called: 3D CNN

## Overview
3D CNNs extend the 2D sliding window operation to volumetric grids, stacking downsampling and upsampling stages to extract and reconstruct spatial features [S1, unofficial]. They are the dominant architectures for volume Super-Resolution (SR) and segmentation because their local receptive fields naturally match the spatial locality of volumetric features [S1, unofficial]. This method serves as the core reconstruction engine in the 3D Super-Resolution (SR) Module, rebuilding high-resolution volumes from Implicit Neural Representation (INR) outputs while providing intrinsic denoising and reducing reconstruction artefacts [Parent].

## How it works
**Inputs and Outputs:**
*   **Input:** A low-resolution (LR) volumetric grid or feature tensor; implementations may process 2D slices from volumetric datasets [S2, unofficial].
*   **Output:** A high-resolution (HR) volumetric grid or reconstructed image with increased spatial dimensions [S2, unofficial].

**Data Structures:**
The network consists of stacked layers. Key structural components include:
1.  **Convolutional Layers:** 3D kernels sliding over the input volume [S1, unofficial].
2.  **Dense Blocks:** Groups of convolutional layers where each layer receives the concatenated feature maps of all preceding layers in the block [S2, unofficial].
3.  **Bottleneck Layers:** Layers that reduce the number of feature maps to create a compact representation [S2, unofficial].
4.  **Deconvolution/Upsampling Layers:** Layers that increase spatial resolution (e.g., from 128×128 to 512×512) [S2, unofficial].
5.  **Residual Blocks:** Blocks containing convolutional layers with skip connections that add the input to the output [S3, unofficial].
6.  **Pixel Shuffle:** A sub-pixel convolution operation that rearranges elements in the depth dimension to increase spatial resolution [S3, unofficial].

**Numbered Steps (General 3D CNN SR Pipeline):**
1.  **Feature Extraction:** Apply initial convolutions to the input LR data to extract low-level features [S2, unofficial].
2.  **Deep Feature Learning:** Pass features through a series of blocks (e.g., Dense Blocks or Residual Blocks) to learn high-level volumetric features [S2, unofficial][S3, unofficial]. In Dense Blocks, each convolutional layer produces a fixed number of feature maps (e.g., 16), and the block accumulates them (e.g., 8 layers × 16 maps = 128 maps per block) [S2, unofficial].
3.  **Dimensionality Reduction (Optional):** Apply a bottleneck layer to decrease the number of feature maps, creating a compact model [S2, unofficial].
4.  **Upsampling:** Apply deconvolution or pixel shuffle operations to upscale the resolution from LR to HR dimensions [S2, unofficial][S3, unofficial].
5.  **Reconstruction:** Apply final convolutional layers to reduce output channels to the desired number (e.g., single channel for grayscale) [S2, unofficial].
6.  **Residual Learning (Optional):** In residual networks (e.g., EDSR), add the output of the head convolution to the output of the body/tail to preserve low-frequency information [S3, unofficial].

**Formulas:**
*   **3D Convolution:** For an input volume $I$ and kernel $K$, the output $O$ at position $(i,j,k)$ is:
    $$ O_{i,j,k} = \sum_{m,n,p} I_{i+m, j+n, k+p} \cdot K_{m,n,p} + b $$
    Where $m,n,p$ are kernel dimensions and $b$ is the bias [G].
*   **Pixel Shuffle 3D:** Rearranges a tensor of shape $(N, C \cdot r^3, H, W, D)$ to $(N, C, rH, rW, rD)$, where $r$ is the scale factor, via tensor reshaping and permutation [S3, unofficial].

**Parameters:**
*   **Kernel Size:** Typically 3×3×3 for standard convolutions [S2, unofficial][S3, unofficial].
*   **Input/Output Resolution:** Specific implementations use LR input of 128×128 and HR output of 512×512 [S2, unofficial].
*   **Feature Maps:** Dense blocks may produce 16 feature maps per layer, accumulating to 128 per block [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** 3D convolutions are memory-intensive due to the cubic growth of the receptive field. [G] Implementers should monitor GPU memory and consider gradient checkpointing or smaller batch sizes if out-of-memory errors occur.
*   **Boundary Conditions:** Padding must be handled carefully to maintain spatial dimensions or define the output size explicitly [S3, unofficial].
*   **Degenerate Input:** If the input volume has zero variance or is empty, feature extraction may fail or produce NaNs. [G] Add a small epsilon or check for empty inputs before processing.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def pixel_shuffle_3d(x, scale):
    """Rearranges elements in a tensor of shape (N, C * scale^3, H, W, D) to (N, C, scale*H, scale*W, scale*D)."""
    N, C, H, W, D = x.shape
    assert C % (scale ** 3) == 0
    C_new = C // (scale ** 3)
    x = x.view(N, C_new, scale, scale, scale, H, W, D)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
    return x.view(N, C_new, scale * H, scale * W, scale * D)

class ResBlock3D(nn.Module):
    """A single 3D residual block."""
    def __init__(self, n_feats):
        super(ResBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(n_feats, n_feats, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(n_feats, n_feats, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return out + identity

class EDSR3D(nn.Module):
    """3D Enhanced Deep Super-Resolution Network."""
    def __init__(self, n_colors=1, n_feats=64, n_resblocks=16, scale=4):
        super(EDSR3D, self).__init__()
        self.scale = scale
        self.head = nn.Conv3d(n_colors, n_feats, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock3D(n_feats) for _ in range(n_resblocks)],
            nn.Conv3d(n_feats, n_feats, kernel_size=3, padding=1)
        )
        self.tail_conv = nn.Conv3d(n_feats, scale**3, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        head_out = self.head(x)
        body_out = self.body(head_out)
        body_out += head_out
        tail_out = self.tail_conv(body_out)
        return pixel_shuffle_3d(tail_out, self.scale)

class DenseBlock3D(nn.Module):
    """A dense block for 3D SR."""
    def __init__(self, n_layers=8, n_maps=16):
        super(DenseBlock3D, self).__init__()
        self.convs = nn.ModuleList([
            nn.Conv3d(n_maps * (i + 1), n_maps, kernel_size=3, padding=1)
            for i in range(n_layers)
        ])

    def forward(self, x):
        features = [x]
        for conv in self.convs:
            x = torch.cat(features, dim=1)
            x = conv(x)
            features.append(x)
        return torch.cat(features, dim=1)

class SRDenseNet3D(nn.Module):
    """SRDenseNet-All architecture for 3D/2D SR."""
    def __init__(self, in_channels=1, out_channels=1):
        super(SRDenseNet3D, self).__init__()
        self.low_level = nn.Conv3d(in_channels, 64, kernel_size=3, padding=1)
        self.high_level = nn.Sequential(
            *[DenseBlock3D(n_layers=8, n_maps=16) for _ in range(8)]
        )
        # Bottleneck reduces feature maps to a compact model [S2, unofficial]
        self.bottleneck = nn.Conv3d(128, 64, kernel_size=1)
        self.reconstruction = nn.Conv3d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.low_level(x)
        x = self.high_level(x)
        x = self.bottleneck(x)
        x = pixel_shuffle_3d(x, 4) # Deconvolution/upsampling stage [S2, unofficial]
        return self.reconstruction(x)
```

## Subtopics

### [U-Net](10523-u-net.md)
The U-Net variant is a convolutional neural network architecture used for volume super-resolution and segmentation. It sets itself apart from standard encoder-decoder CNNs by adding skip connections between corresponding encoder and decoder stages.

### [Voxel Super-Resolution Decoder](11760-voxel-super-resolution-decoder.md)
A decoder architecture that upsamples low-resolution voxel grids to higher resolutions for super-resolution tasks. It replaces standard convolution decoders with a specific sequence of 3D convolutions and upsampling operations.

### SRDenseNet
A deep network used as a super-resolution module to reconstruct high-resolution (HR) images from low-resolution (LR) inputs, selected for its generalization ability on medical images [S2, unofficial]. The SRDenseNet-All variant consists of four stages: low-level features, high-level features (eight dense blocks, each with eight convolution layers producing 16 feature maps, totaling 128 feature maps per block), a bottleneck layer, deconvolution layers (upsampling from 128×128 to 512×512), and a reconstruction layer with a 3×3 kernel [S2, unofficial]. Input resolution is typically 128×128, and output is 512×512 [S2, unofficial].

### 3D Enhanced Deep Super-Resolution (EDSR)
A 3D residual network for image super-resolution, consisting of a head convolution, multiple residual blocks, and a tail module with convolution and pixel shuffle for upsampling [S3, unofficial]. The head applies `conv(n_colors, n_feats, 3)` [S3, unofficial]. The body passes through `n_resblocks` `ResBlock` instances followed by a final `conv(n_feats, n_feats, 3)` [S3, unofficial]. A residual connection adds the head output to the body output [S3, unofficial]. The tail applies `conv(n_feats, scale^3, 3, stride=1, padding=1)` followed by `PixelShuffle3D(scale)` [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Standard 3D convolution complexity is $O(N \cdot K^3 \cdot H \cdot W \cdot D)$ per layer, where $N$ is the number of filters, $K$ is the kernel size, and $H,W,D$ are spatial dimensions.
*   **Memory Complexity:** Not given in the sources. [G] High. 3D convolutions require storing intermediate feature maps for the entire volume. Dense connections further increase memory usage due to feature concatenation [G].
*   **Measured Performance:** Not given in the sources. [G] SRDenseNet is noted for good generalization on medical images [S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Local receptive fields match volumetric spatial locality [S1, unofficial]. Effective for SR and segmentation [S1, unofficial]. Good generalization on medical data [S2, unofficial].
*   **Limitations:** Computationally expensive. Requires large datasets for training. May oversmooth if optimized with MSE (though GANs can mitigate this [S1, unofficial]).
*   **When to Use:** Not given in the sources. [G] Use when volumetric spatial locality is important and high-resolution reconstruction from low-resolution inputs is required.
*   **When Not to Use:** Not given in the sources. [G] Avoid when computational resources are severely limited or when the input data lacks spatial coherence.

## Background
3D CNNs extend the 2D sliding window operation to volumetric grids [S1, unofficial]. They are framed by the volumetric tasks they address rather than as generic definitions [S1, unofficial]. For comprehensive treatment of these architectures, see Goodfellow et al. [S1, unofficial]. 3D CNNs and U-Net are the dominant architectures for volume SR and segmentation [S1, unofficial]. Generative Adversarial Networks (GANs) are often used alongside CNNs to produce perceptually realistic outputs, as MSE-optimized outputs tend toward oversmoothing [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] Bournemouth University Research Online [BURO] - A Novel Implicit Neural Representation for Volume Data., https://eprints.bournemouth.ac.uk/38355/, fetched 2026-10-29 (unofficial)
[S3] asheibanifard/EndtoEndCompression, https://github.com/asheibanifard/EndtoEndCompression, fetched 2026-10-27 (unofficial)
