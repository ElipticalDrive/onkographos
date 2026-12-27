# MELON Encoder Architecture
Also called: MELON Encoder
## Overview
The MELON Encoder is a convolutional neural network that maps 2D input images to camera pose parameters (azimuth, elevation, and optionally roll and translation) for unposed image-based volume rendering [S1]. It estimates initial camera poses from uncalibrated images to enable self-calibrating NeRF training [S1]. It uses a fixed-depth stack of convolutional blocks with group normalization and SiLU activations, with optimal input resolutions typically ranging from $32 \times 32$ to $128 \times 128$ [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A 2D image of resolution $L \times L \times 3$ [S1].
*   **Outputs:**
    *   Azimuth $\theta$ and elevation $\phi$ (mapped from three output dimensions using spherical coordinates) [S1].
    *   Camera roll $\alpha$ (optional, predicted only for real datasets) [S1].
    *   Translation $T_i$ (optional, three output dimensions predicting the location of the origin in the camera reference frame) [S1].

**Data Structures:**
The encoder is a feedforward network processing tensors through convolutional, normalization, activation, pooling, and fully connected layers [S1]. No explicit persistent data structures are defined beyond the standard tensor flow of the convolutional layers [S1]. The internal feature maps have dimensions determined by the input resolution $L$, depth $d$, and feature count $F$ [S1].

**Parameters:**
*   $L$: Encoder input resolution. Typical values range from $32 \times 32$ to $128 \times 128$, chosen per-scene in primary experiments [S1].
*   $F$: Number of features. Optimal value observed at 32 [S1].
*   $d$: Encoder depth. Optimal value observed at 4 layers [S1].

**Algorithm:**
The encoder architecture consists of a series of convolutional layers, group normalization, activation functions, and pooling, followed by fully connected layers [S1].

1.  **Input Processing:** The input image $I$ of size $L \times L \times 3$ is fed into the network [S1].
2.  **Convolutional Blocks:** The network applies $d$ convolutional blocks sequentially [S1]. Each block applies a 2D convolution, group normalization, SiLU activation, and 2×2 max-pooling [S1]. For 1D experiments, the encoder uses five 1D convolution layers of size 5 interlaced with SiLU, max-pooling, and group normalization [S1].
3.  **Feature Extraction:** The network extracts features with depth $d$ and feature count $F$ [S1].
4.  **Fully Connected Layers:** The extracted features are flattened and passed through fully connected (FC) layers [S1].
5.  **Pose Prediction:**
    *   Three output dimensions are mapped to azimuth $\theta$ and elevation $\phi$ using spherical coordinates [S1].
    *   If enabled, additional outputs predict roll $\alpha$ and translation $T_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def melon_encoder(image, L, d, F, predict_roll=False, predict_translation=False):
    # image: tensor of shape (L, L, 3)
    x = image
    for _ in range(d):
        # Kernel size and stride not specified in sources [G]
        x = conv2d(x, out_channels=F, kernel_size=3, stride=1, padding=1)
        x = group_norm(x, groups=4)
        x = silu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)
    x = flatten(x)
    x = linear(x, out_features=32)
    x = silu(x)
    x = linear(x, out_features=32)
    x = silu(x)
    x = linear(x, out_features=F)
    # Map three outputs to spherical coordinates
    theta = x[0]
    phi = x[1]
    alpha = linear(x, out_features=1) if predict_roll else None
    Ti = linear(x, out_features=3) if predict_translation else None
    return theta, phi, alpha, Ti

# Standard neural network operations [G]
def conv2d(x, out_channels, kernel_size=3, stride=1, padding=1):
    # Applies 2D convolution with given parameters
    return x
def group_norm(x, groups):
    # Applies group normalization across channels
    return x
def silu(x):
    # Sigmoid Linear Unit activation
    return x
def max_pool2d(x, kernel_size=2, stride=2):
    # Applies 2D max pooling, reduces spatial dimensions by stride
    return x
def flatten(x):
    # Flattens spatial and channel dimensions into a 1D vector
    return x
def linear(x, out_features):
    # Applies fully connected linear transformation
    return x
```

**Edge Cases and Pitfalls:**
*   **Resolution Sensitivity:** Performance varies with input resolution $L$ [S1]. Optimal values are dataset-dependent, typically between $32 \times 32$ and $128 \times 128$ [S1]. Using a fixed resolution across all scenes may degrade performance [S1].
*   **Convergence Speed:** Poses tend to converge quickly, often within the first 1000 steps [S1].
*   **Disallowed Directions:** In the context of view direction specification, the direction [Center, Center, Center] is disallowed, leaving 26 possible initial directions [S1].
## Subtopics

### [Hybrid Convolutional-Transformer Encoder](13320-hybrid-convolutional-transformer-encoder.md)
The Hybrid Convolutional-Transformer Encoder processes low-resolution features $F_{low}$ derived from a DeepLabV3 decoder to produce low-resolution canonical features $F$. It distinguishes itself from sibling encoders by integrating SegFormer’s patch embedding and self-attention mechanisms with DeepLabV3’s multi-scale feature extraction, specifically designed to feed the Final Triplane Encoder. Choose it when multi-scale semantic context and attention are required for canonical feature generation.

### [Modified DeepLabV3 Encoder](13321-modified-deeplabv3-encoder.md)
The Modified DeepLabV3 Encoder extracts low-resolution canonical features ($F_{low}$) from a single input image by modifying the standard DeepLabV3 architecture to accept explicit pixel coordinates and removing batch normalization. It uses a standard encoder-decoder structure with a ResNet34 backbone. Choose it when explicit pixel coordinate conditioning and semantic segmentation backbones are needed.

### [Single-Image 3D Reconstruction Encoder](21531-single-image-3d-reconstruction-encoder.md)
The Single-Image 3D Reconstruction Encoder is a convolutional neural network that processes a single input image to produce a latent vector for 3D reconstruction using standard 2D convolutions. It serves as the feature extraction backbone for subsequent decoding into 3D geometry. Unlike sibling encoders such as the Hybrid Convolutional-Transformer Encoder [13320-hybrid-convolutional-encoder.md] or the Modified DeepLabV3 Encoder [13321-modified-deeplabv3-encoder.md], this method relies exclusively on standard 2D convolutions without attention mechanisms or semantic segmentation backbones. Choose it for lightweight, purely convolutional latent generation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The encoder is part of the MELON framework, which achieves competitive results in pose estimation and novel view synthesis on datasets like NeRF Synthetic (Lego, Hotdog, Chair, Drums, Mic, Ship) [S1]. For example, on the "Lego" scene, MELON achieves a PSNR of 31.56 and SSIM of 0.8493 [S1].
*   **Scaling:** Performance is sensitive to input resolution $L$ [S1]. Sweeping $L$ from $16 \times 16$ to $256 \times 256$ shows that optimal resolution is dataset-dependent [S1].
*   **Strengths:** Simple architecture, fast convergence of poses, effective for unposed image NeRF [S1].
*   **Limitations:** Requires per-scene tuning of input resolution $L$ for optimal performance [S1]. Roll and translation are optional and not always predicted [S1].
## Background
The MELON Encoder was introduced in the paper "MELON: NeRF with Unposed Images in SO(3)" [S1]. The architecture uses a fixed-depth stack of convolutional blocks with group normalization and SiLU activations, optimized for pose regression [S1].
## Sources
[S1] MELON: NeRF with Unposed Images in SO(3), https://doi.org/10.1109/3dv62453.2024.00084, fetched 2026-10-30
