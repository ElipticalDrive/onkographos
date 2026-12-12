# ResUNet Image Encoder

Also called: ResUNet Encoder

## Overview
The ResUNet Image Encoder is an asymmetric Residual U-Net architecture used as an image encoder $E_I$ to extract robust per-pixel feature maps from observed RGB images [S1]. It solves the problem of ambiguity in pixel features by providing a large perceptual field, ensuring that features extracted from different viewpoints or directions remain consistent for the same physical pixel [S1]. It differs from standard CNN-based extraction by explicitly combining downsampling with feature preservation via skip connections and residual learning [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An original image $I_{4\times} \in \mathbb{R}^{4H \times 4W \times 3}$ [S1].
*   **Outputs:** A feature map $F_{p'} \in \mathbb{R}^{H \times W \times n}$ and a downsampled image $I \in \mathbb{R}^{H \times W \times 3}$, which is coordinate-aligned with the feature map [S1].

**Data Structures:**
The base encoder outputs a single feature map at resolution $H \times W$ [S1]. In the attention-aware variant, the module outputs three feature scales $F_{i,k}$ for $k=1,2,3$: $F_{i,k=1} \in \mathbb{R}^{H/4 \times W/4 \times 32}$, $F_{i,k=2} \in \mathbb{R}^{H/2 \times W/2 \times 8}$, and $F_{i,k=3} \in \mathbb{R}^{H \times W \times 16}$ [S2].

**Algorithm Steps:**
1.  **Input Processing:** The input image $I_{4\times}$ is fed into the encoder network [S1].
2.  **Encoder Subsampling:** Output features from each layer are subsampled using a $3 \times 3$ convolutional layer with a stride of 2 [S2]. This reduces spatial resolution while increasing channel depth [S1, S2].
3.  **Feature Extraction with Dilated Convolutions:** Dilated convolutional layers with $3 \times 3$ kernels are employed to expand the receptive field of the input features [S2]. To address information correlation issues associated with dilated convolutions, feature maps are passed through a residual network structure with different dilation rates [S2].
4.  **Decoder Construction:** The decoder is composed of a convolutional layer with a $3 \times 3$ kernel and a deconvolutional layer with a stride of 2 [S2]. Skip connections combine high-resolution encoder features with upsampled decoder features [S2].
5.  **Output Generation:** The network produces the final feature map $F_{p'}$ [S1]. Simultaneously, the encoder downsamples the original image $I_{4\times}$ by a factor of four to produce the aligned image $I \in \mathbb{R}^{H \times W \times 3}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ResUNetImageEncoder(I_4x, n, c1=32, c2=64, c3=128):
    """
    Input: I_4x of shape (4H, 4W, 3)
    Output: F_p_prime of shape (H, W, n), I_downsampled of shape (H, W, 3)
    """
    # Step 1: Encoder Downsampling (3 subsampling steps to go from 4Hx4W to H/2xH/2)
    x = Conv2D(I_4x, kernel_size=3, stride=2, out_channels=c1)
    x1 = DilatedResidualBlock(x, dilation_rate=1)
    x1 = DilatedResidualBlock(x1, dilation_rate=2)
    
    x = Conv2D(x1, kernel_size=3, stride=2, out_channels=c2)
    x2 = DilatedResidualBlock(x, dilation_rate=1)
    x2 = DilatedResidualBlock(x2, dilation_rate=2)
    
    x = Conv2D(x2, kernel_size=3, stride=2, out_channels=c3)
    x3 = DilatedResidualBlock(x, dilation_rate=1)
    x3 = DilatedResidualBlock(x3, dilation_rate=2)
    
    # Step 2: Decoder Upsampling (2 upsampling steps to go from H/2xH/2 to HxW)
    x_dec = Deconv2D(x3, kernel_size=3, stride=2, out_channels=c2)
    x_dec = Add(x_dec, x2) # Skip connection
    
    x_dec = Deconv2D(x_dec, kernel_size=3, stride=2, out_channels=c1)
    x_dec = Add(x_dec, x1) # Skip connection
    
    # Final convolutional layer [S2]
    F_p_prime = Conv2D(x_dec, kernel_size=3, stride=1, out_channels=n)
    
    # Step 3: Generate aligned downsampled image [S1]
    I_downsampled = Conv2D(I_4x, kernel_size=3, stride=4, out_channels=3)
    
    return F_p_prime, I_downsampled

def Conv2D(x, kernel_size, stride, out_channels):
    # Standard 2D convolution with given kernel size, stride, and output channels
    # Uses padding to maintain spatial dimensions where stride=1, or halves them where stride=2
    return torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), weight=..., bias=...).permute(0, 2, 3, 1)

def Deconv2D(x, kernel_size, stride, out_channels):
    # Standard transposed 2D convolution (deconvolution) with given kernel size, stride, and output channels
    return torch.nn.functional.conv_transpose2d(x.permute(0, 3, 1, 2), weight=..., bias=...).permute(0, 2, 3, 1)

def Add(x, y):
    # Element-wise addition for skip connections
    return x + y

def DilatedResidualBlock(x, dilation_rate):
    # Applies dilated convolution with given rate, then adds input x to output (residual connection)
    conv_out = Conv2D(x, kernel_size=3, stride=1, out_channels=x.shape[-1])
    # Apply dilation to the convolution operation
    return Add(conv_out, x)
```

**Parameters:**
*   **Kernel Size:** $3 \times 3$ for convolutions and deconvolutions [S2].
*   **Stride:** 2 for subsampling and upsampling layers [S2].
*   **Dilation Rates:** Multiple rates (e.g., 1, 2) are used in residual blocks to expand receptive fields [S2].
*   **Channel Dimensions:** Vary by stage; e.g., $32, 8, 16$ for specific output scales in the attention-aware variant [S2].

**Edge Cases and Pitfalls:**
*   **Permutation Equivariance:** Standard convolutions lack positional information. The module addresses this by incorporating relative positional embeddings into keys, partitioning the relative distance vector along row and column dimensions [S2].
*   **Dilated Convolution Artifacts:** Using dilated convolutions can cause information correlation issues. The architecture mitigates this by passing feature maps through a residual network structure with different dilation rates [S2].

## Subtopics

### Attention-Aware Feature Extraction Module
A variant module resembling a 2D U-Net with encoder-decoder structure and skip connections, designed to enhance multi-level feature-capturing capabilities by combining dilated convolutions with attention mechanisms [S2]. It addresses permutation equivariance by incorporating relative positional embeddings into keys, where the relative distance vector is partitioned along dimensions (half for row, half for column) [S2]. It also uses a learned diagonal matrix to weight attention features, computed as $Y = \text{diag}(s_1, \dots, s_n) \times x_{att} + x$ [S2]. The module outputs three feature scales at resolutions $H/4 \times W/4$, $H/2 \times W/2$, and $H \times W$ with channel depths 32, 8, and 16 respectively [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Performance:** The architecture provides a large perceptual field, which helps avoid ambiguity of pixel features [S1]. It is effective in generating consistent feature maps for pose estimation and multi-view stereo [S1, S2].
*   **Strengths:** Large perceptual field; handles multi-scale features via U-Net structure; robust to ambiguity via residual and dilated convolutions [S1, S2].
*   **Limitations:** Computational cost of dilated convolutions and attention mechanisms is not quantified [S2].
*   **When to use:** When extracting per-pixel features from images for neural rendering or pose estimation where spatial consistency across views is required [S1, S2].
*   **When not to use:** When computational resources are extremely limited and the large perceptual field is unnecessary [G].

## Background
The ResUNet Image Encoder was introduced in the context of Partial-Invertible Neural Radiance Fields (PI-NeRF) for pose estimation [S1]. It was proposed to extract features from observed images to facilitate the calculation of ray endpoints and feature consistency between forward and reverse paths [S1]. The attention-aware variant was later proposed for multi-view stereo networks to improve matching confidence in challenging regions [S2].

## Sources
[S1] PI-NeRF: A Partial-Invertible Neural Radiance Fields for Pose Estimation, https://doi.org/10.1145/3581783.3612590, fetched 2026-11-08
[S2] Multi-View Stereo Network Based on Attention Mechanism and Neural Volume Rendering, https://doi.org/10.3390/electronics12224603, fetched 2026-10-26
