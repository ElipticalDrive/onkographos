# U-Net
Also called: U-Net Architecture, U-Net variant
## Overview
The U-Net variant is a convolutional neural network architecture used for volume super-resolution and segmentation [S1, unofficial]. It sets itself apart from standard encoder-decoder CNNs by adding skip connections between corresponding encoder and decoder stages [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A multi-view 2D projection tensor reshaped to $[B, M, C, W, H]$ or a 3D volumetric tensor, where $B$ is batch size, $M$ is number of views, $C$ is channels, and $W, H$ are spatial dimensions [S3, unofficial].
*   **Output:** Reconstructed volume, segmentation map, or feature maps (`feats` and `feats_ds`) [S3, unofficial].

**Data Structures:**
The network follows a symmetric encoder-decoder structure with skip connections between corresponding stages [S1, unofficial]. The encoder path applies convolutional blocks followed by downsampling operations, reducing spatial resolution while increasing channel depth [S3, unofficial]. The decoder path applies upsampling operations followed by convolutional blocks to increase spatial resolution, fusing upsampled features with corresponding encoder features via skip connections [S3, unofficial].

**Numbered Steps:**
1.  **Reshape:** Reshape input $[B, M, C, W, H]$ to $[B \times M, C, W, H]$ [S3, unofficial].
2.  **Initial Convolution:** Apply an initial convolutional block (`DoubleConv`) to the input tensor [S3, unofficial].
3.  **Encoding:** For each downsampling stage, apply convolutional blocks and downsample the feature map, storing each encoder feature map for skip connections [S3, unofficial].
4.  **Bottleneck Storage:** Store the deepest feature map as `ds_x` for later output [S3, unofficial].
5.  **Decoding:** For each upsampling stage, upsample the current feature map, concatenate it with the corresponding stored encoder feature map, and apply convolutional blocks [S3, unofficial].
6.  **Output:** Apply a final $1 \times 1$ convolution to map channels to the desired output size, followed by batch normalization and LeakyReLU, then reshape output back to $[B, M, C', W', H']$ [S3, unofficial].

**Formulas:**
Let $E_i$ be the feature map at encoder level $i$, and $D_i$ be the feature map at decoder level $i$. The skip connection operation is defined as:
$$ D_i = \text{Conv}(\text{ReLU}(\text{BatchNorm}(\text{Concat}(\text{Upsample}(D_{i+1}), E_i)))) $$
where $\text{Concat}$ denotes channel-wise concatenation [G].

**Parameters:**
*   **Channel Progression:** Channels typically double at each downsampling step (e.g., 64 $\to$ 128 $\to$ 256 $\to$ 512 $\to$ 1024) [S3, unofficial].
*   **Downsampled Channel Size ($ds\_ch$):** Fixed at 1024 in the referenced implementation [S3, unofficial].
*   **Number of Levels:** Not given in the sources. [G]
*   **Kernel Size:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** Not given in the sources. [G]
*   **Memory Usage:** Not given in the sources. [G]
*   **Precision:** Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conv2d(x, in_ch, out_ch, kernel_size=3, padding=1):
    return standard_convolution(x, in_ch, out_ch, kernel_size, padding)

def batch_norm(x, num_features):
    return standard_batch_normalization(x, num_features)

def relu(x):
    return standard_relu(x)

def double_conv(x, in_ch, out_ch):
    mid_ch = out_ch
    x = relu(batch_norm(conv2d(x, in_ch, mid_ch)))
    x = relu(batch_norm(conv2d(x, mid_ch, out_ch)))
    return x

def down_conv(x, in_ch, out_ch):
    x = double_conv(x, in_ch, out_ch)
    x = standard_max_pool(x, kernel_size=2, stride=2)
    return x

def up_conv(x, skip_x, in_ch, out_ch):
    x = standard_upsample(x, scale_factor=2)
    x = standard_concat(x, skip_x, dim=1)
    x = double_conv(x, in_ch + out_ch, out_ch)
    return x

def outc(x, out_ch):
    x = conv2d(x, 64, out_ch, kernel_size=1)
    x = batch_norm(x, out_ch)
    x = standard_leaky_relu(x)
    return x

class MultiViewUNetEncoder:
    def __init__(self, in_ch, out_ch, ds_ch=1024):
        self.inc = lambda x: double_conv(x, in_ch, 64)
        self.down = [down_conv(64, 128), down_conv(128, 256), down_conv(256, 512), down_conv(512, 1024)]
        self.up = [up_conv(1024, 512), up_conv(512, 256), up_conv(256, 128), up_conv(128, 64)]
        self.outc_fn = lambda x: outc(x, out_ch)

    def forward(self, x):
        b, m = x.shape[:2]
        x = x.reshape(b * m, *x.shape[2:])
        x1 = self.inc(x)
        xs = [x1]
        for conv in self.down:
            xs.append(conv(xs[-1]))
        ds_x = xs[-1]
        for i, conv in enumerate(self.up):
            x = conv(x, xs[-(2 + i)])
        y = self.outc_fn(x)
        return {'feats': y.reshape(b, m, *y.shape[1:]), 'feats_ds': ds_x.reshape(b, m, *ds_x.shape[1:])}
```
## Subtopics

### [Multi-Plane Network](15520-multi-plane-network.md)
The Multi-Plane Network (MPN) is a 3D U-Net variant that processes neural point features through a sequence of 3D convolutions, pooling, and transposed convolutions with skip connections. It outputs two feature maps: one with 3 channels and one with 1 channel. It is chosen when processing neural point features in a volumetric context. Link: [Multi-Plane Network](15520-multi-plane-network.md).

### VC-Net
VC-Net is a network for microvascular segmentation in cerebrovascular micro-MRI that combines 3D U-Net on raw volumes with 2D U-Net on Maximum Intensity Projections (MIPs), fusing them via a volume-composition module [S1, unofficial]. It processes raw volume with 3D U-Net, processes MIPs with 2D U-Net, and fuses streams by projecting 2D contextual predictions back into 3D space using a volume-composition module [S1, unofficial]. On three cerebrovascular segmentation tasks, it achieved Dice scores of 82.98% (major arteries), 76.46% (major veins), and 74.40% (microvasculature) [S1, unofficial]. It is chosen for segmenting narrow vessels in noisy, sparse 3D volumes [S1, unofficial].

### Reconstruction Unet
Reconstruction Unet trains a U-Net neural network $G_\mu(\cdot)$ to perform volume reconstruction from projections, serving as the differentiable forward model in the uncalibrated imaging framework [S2, unofficial]. It minimizes mean-squared error loss between network output and ground truth using the Adam optimizer, iterating for exactly 100 epochs, where one epoch equals one full pass through the training dataset [S2, unofficial]. It is chosen for differentiable volume reconstruction from projections [S2, unofficial].

### Multi-view U-Net Encoder
The Multi-view U-Net Encoder is a U-Net architecture that processes multi-view 2D projections to extract hierarchical features [S3, unofficial]. It reshapes input $[B, M, C, W, H]$ to $[B \times M, C, W, H]$, passes through DoubleConv, downsamples via DownConv blocks (64->128->256->512->1024), upsamples via UpConv blocks (1024->512->256->128->64) with skip connections, and outputs features via outc, reshaping back to $[B, M, C', W', H']$ and returning feats and feats_ds [S3, unofficial]. Parameters include in_ch (input channels), out_ch (output channels), and ds_ch (downsampled channel size, fixed at 1024) [S3, unofficial]. Input layout is $[B, M, C, W, H]$, output layout is 'feats' $[B, M, out_ch, W', H']$ and 'feats_ds' $[B, M, 1024, W'', H'']$ [S3, unofficial]. It is chosen for extracting hierarchical features from multi-view 2D projections [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** VC-Net achieved Dice scores of 82.98% (major arteries), 76.46% (major veins), and 74.40% (microvasculature) on cerebrovascular segmentation tasks [S1, unofficial].
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Local receptive fields naturally match the spatial locality of volumetric features [S1, unofficial].
*   **Limitations:** Not given in the sources. [G]
*   **When to Use:** Volume super-resolution and segmentation tasks [S1, unofficial].
*   **When Not to Use:** Not given in the sources. [G]
## Background
The U-Net variant is a dominant architecture for volume super-resolution and segmentation in scientific visualization and medical imaging [S1, unofficial]. It extends the 2D U-Net to 3D volumes by leveraging 3D convolutions to capture volumetric context [S1, unofficial]. The original introduction date and author are not given in the sources. [G]
## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
[S3] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
