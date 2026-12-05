# Neural Reconstruction Network
Also called: Feature Pyramid Consolidation Network, U-Net Decoder for Volume Rendering

## Overview
The Neural Reconstruction Network is a compact neural network that consolidates a feature image pyramid of $n$ layers into a single full-resolution image, resembling a U-Net decoder [S1]. It builds on [Multi Resolution Alpha Blending](12118-multi-resolution-alpha-blending.md) by processing the renderer's multi-resolution output [G]. Unlike established hole-filling networks, the network is significantly smaller and more efficient because the underlying renderer autonomously fills gaps and generates smooth output via trilinear splatting, allowing the network to focus on high-quality texture reconstruction and minimal outlier removal [S1].

## How it works
**Inputs and Outputs:**
- Input: A feature image pyramid comprising $n$ layers, where each layer corresponds to a different resolution level of the rasterized scene [S1].
- Output: A single full-resolution RGB image [S1, S2].

**Data Structures:**
- The input is a list of $n$ feature maps. The exact channel dimensions are not specified, but the internal feature size is fixed at 32 [S1].
- The output is a full-resolution RGB image [S1, S2].

**Steps:**
1. Initialize the network with a U-Net decoder-like architecture [S1].
2. For each layer $l$ in the pyramid from coarsest to finest, excluding the final layer:
   a. Apply a bilinear upsampling operation to the current feature map to match the resolution of the next finer layer [S1].
   b. Merge the upsampled output with the subsequent finer level's features via concatenation [S1].
   c. Process the merged features through a single gated convolution block [S1].
3. For the final layer:
   a. Process the features through a single gated convolution block without subsequent upsampling [S1].
4. Output the resulting full-resolution image [S1].

**Gated Convolution Block Details:**
- Each layer incorporates a single gated convolution [YLY* 19] [S1].
- The block includes a self-bypass connection (residual connection) [S1].
- The feature size (number of channels) is 32 [S1].

**Parameters:**
- Feature size: 32 [S1].
- Number of pyramid layers: $n$ (variable, determined by the renderer's multi-resolution setup) [S1].

**Edge Cases and Pitfalls:**
- Precision issues in bilinear upsampling should be managed using standard floating-point operations [G].
- The network expects the renderer to provide a pyramid with adequate coverage; the renderer is designed to fill gaps autonomously via trilinear splatting, reducing the network's burden to minimal hole-filling and outlier removal [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neural_reconstruction_network(pyramid_layers):
    """Consolidates a feature image pyramid into a single full-resolution image."""
    n = len(pyramid_layers)
    current = pyramid_layers[0]
    for i in range(n - 1):
        current = bilinear_upsample(current, pyramid_layers[i+1].shape)
        current = concatenate(current, pyramid_layers[i+1])
        current = gated_conv_block(current)
    return gated_conv_block(current)

def gated_conv_block(features):
    """Applies a single gated convolution with a self-bypass connection."""
    F = 32
    conv_out = conv2d(features, out_channels=2 * F, kernel_size=3, padding=1)
    linear_part, gate_part = split_channels(conv_out)
    gated = linear_part * sigmoid(gate_part)
    return gated + features

def conv2d(input_tensor, out_channels, kernel_size, padding):
    # Standard 2D convolution with zero-padding
    return input_tensor

def bilinear_upsample(tensor, target_shape):
    # Standard bilinear interpolation
    return tensor

def concatenate(a, b):
    # Standard concatenation along channel dimension
    return a

def split_channels(tensor):
    mid = tensor.shape[-1] // 2
    return tensor[..., :mid], tensor[..., mid:]

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))
```

## Subtopics

### U-Net Synthesizer with Gated Convolutions
A variant that explicitly integrates adversarial training [S2]. It processes the pyramid of rasterized raw images to generate a full-resolution RGB image in one pass, fusing coarse and fine details to cover bleeding surfaces [S2]. Unlike the basic NRN, it renders views at down-sampled resolutions in addition to the highest resolution to pair with a multi-scale discriminator, enabling joint adversarial-rasterization training for better generalization and artifact reduction [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1]. The network is described as significantly smaller and more efficient than hole-filling networks [S1].
- **Memory Complexity:** Not given in the sources [S1]. The restrained number of features (32) and convolutional operations suggests low memory usage [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Strengths:** Efficient due to small size; leverages the renderer's ability to fill gaps autonomously; focuses on high-quality texture reconstruction [S1]. The adversarial variant handles bleeding surfaces and generates realistic outputs even with insufficient point cloud information [S2].
- **Limitations:** Relies on the quality of the input pyramid; if the renderer produces poor coverage, the network may struggle [S1].
- **When to use:** When real-time or efficient rendering is required, and the underlying splatting renderer provides good initial coverage [S1]. Use the adversarial variant when high visual fidelity and generalization to unseen inputs are critical [S2].
- **When not to use:** When the renderer fails to produce a coherent pyramid or when computational resources are extremely limited and even the small network is too heavy [G].

## Background
The network architecture was introduced in the TRIPS paper (Trilinear Point Splatting for Real-Time Radiance Field Rendering) [S1]. It was designed to replace traditional hole-filling networks with a more efficient decoder-like architecture, capitalizing on the smooth output generated by trilinear point splatting [S1]. The U-Net Synthesizer variant was later proposed in CE-NPBG (Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes) to address bleeding surfaces and improve realism through adversarial training [S2].

## Sources
[S1] TRIPS: Trilinear Point Splatting for Real‐Time Radiance Field Rendering, https://doi.org/10.1111/cgf.15012, fetched 2026-10-27
[S2] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29
