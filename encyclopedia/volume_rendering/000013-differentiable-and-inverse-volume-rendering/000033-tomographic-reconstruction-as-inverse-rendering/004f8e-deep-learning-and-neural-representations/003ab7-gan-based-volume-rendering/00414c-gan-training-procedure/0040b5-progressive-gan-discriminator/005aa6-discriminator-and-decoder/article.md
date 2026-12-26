# Discriminator and Decoder
## Overview
The Discriminator and Decoder are adversarial training components for differentiable volume rendering within Progressive GAN frameworks [S1]. The Discriminator evaluates rendered RGB-D samples against real data using residual blocks and a minibatch standard deviation layer [S1]. The Decoder reconstructs high-resolution feature maps from low-resolution discriminator features via transposed convolutions [S1].

## How it works

### Inputs and Outputs
*   **Discriminator Input:** RGB-D image (RGB channels plus a depth channel, when depth is included) [S1].
*   **Discriminator Output:** Single scalar representing real vs. fake classification [S1].
*   **Decoder Input:** Low-resolution feature maps (spatial resolution $4 \times 4$) extracted from the discriminator before the minibatch standard deviation layer [S1].
*   **Decoder Output:** Upsampled feature maps at original resolution ($4 \times 64 \times 64$) [S1].

### Data Structures and Architecture
The discriminator follows a StyleGAN2-inspired architecture [S1].
1.  **Input Normalization:** Depth channel is normalized to $[0, 1]$ [S1].
2.  **Initial Convolution:** $3 \times 3$ convolution [S1].
3.  **Residual Blocks:** Series of residual blocks [S1].
4.  **Minibatch Standard Deviation:** Aggregates statistics across the batch dimension [S1].
5.  **Final Convolution:** $3 \times 3$ convolution [S1].
6.  **Flatten & Linear:** Flattened features passed through two linear layers [S1].
7.  **Output:** Single scalar [S1].

**Residual Block Structure [S1]:**
*   Input feature map.
*   $3 \times 3$ Convolution.
*   LeakyReLU ($\alpha=0.2$).
*   $3 \times 3$ Convolution.
*   LeakyReLU ($\alpha=0.2$).
*   Skip connection addition (with $1 \times 1$ convolution if channel dimensions change) [S1].
*   LeakyReLU ($\alpha=0.2$).

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conv2d(x, kernel_size, stride, padding, weight, bias=None):
    # Standard 2D convolution with given kernel and stride
    out = torch.nn.functional.conv2d(x, weight, bias, stride=stride, padding=padding)
    return out

def leaky_relu(x, alpha=0.2):
    return torch.nn.functional.leaky_relu(x, negative_slope=alpha)

def flatten(x):
    return x.view(x.size(0), -1)

def linear(x, out_features, weight, bias=None):
    return torch.nn.functional.linear(x, weight, bias)

def conv_transpose2d(x, kernel_size, stride, padding, weight, bias=None):
    # Transposed convolution for upsampling
    out = torch.nn.functional.conv_transpose2d(x, weight, bias, stride=stride, padding=padding)
    return out

def discriminator(input_rgb_d):
    # Normalize depth channel to [0, 1]
    rgb = input_rgb_d[:, :3, :, :]
    depth = input_rgb_d[:, 3:, :, :]
    depth_min = depth.min(dim=2, keepdim=True)[0].min(dim=3, keepdim=True)[0]
    depth_max = depth.max(dim=2, keepdim=True)[0].max(dim=3, keepdim=True)[0]
    depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    x = torch.cat([rgb, depth], dim=1)
    
    # Initial 3x3 convolution
    x = conv2d(x, kernel_size=3, stride=1, padding=1, weight=init_conv_weight())
    x = leaky_relu(x, alpha=0.2)
    
    # Residual blocks
    x = residual_block(x)
    x = residual_block(x)
    x = residual_block(x)
    x = residual_block(x)
    
    # Minibatch standard deviation
    x = minibatch_stddev(x, group_size=4)
    
    # Final 3x3 convolution
    x = conv2d(x, kernel_size=3, stride=1, padding=1, weight=init_conv_weight())
    x = leaky_relu(x, alpha=0.2)
    
    # Flatten and two linear layers
    x = flatten(x)
    x = linear(x, out_features=1024, weight=init_linear_weight())
    x = leaky_relu(x, alpha=0.2)
    x = linear(x, out_features=1, weight=init_linear_weight())
    return x

def residual_block(x):
    identity = x
    out = conv2d(x, kernel_size=3, stride=1, padding=1, weight=init_conv_weight())
    out = leaky_relu(out, alpha=0.2)
    out = conv2d(out, kernel_size=3, stride=1, padding=1, weight=init_conv_weight())
    out = leaky_relu(out, alpha=0.2)
    # Skip connection with 1x1 conv if channels differ
    if identity.shape[1] != out.shape[1]:
        identity = conv2d(identity, kernel_size=1, stride=1, padding=0, weight=init_conv_weight())
    out = out + identity
    out = leaky_relu(out, alpha=0.2)
    return out

def minibatch_stddev(x, group_size=4):
    N, C, H, W = x.shape
    G = min(group_size, N)
    x = x.view(G, N // G, C, H, W)
    std = x.std(dim=0)
    mean = std.mean(dim=[2, 3], keepdim=True)
    mean = mean.view(G, N // G, 1, 1, 1)
    out = torch.cat([x, mean], dim=2)
    out = out.view(N, -1, H, W)
    return out

def decoder(input_features):
    # Input: 4x4 feature maps
    x = input_features
    # Successive transposed convolutions with stride 2 and bilinear filtering [S1]
    x = conv_transpose2d(x, kernel_size=4, stride=2, padding=1, weight=init_transposed_weight())
    x = leaky_relu(x, alpha=0.2)
    x = conv_transpose2d(x, kernel_size=4, stride=2, padding=1, weight=init_transposed_weight())
    x = leaky_relu(x, alpha=0.2)
    x = conv_transpose2d(x, kernel_size=4, stride=2, padding=1, weight=init_transposed_weight())
    x = leaky_relu(x, alpha=0.2)
    x = conv_transpose2d(x, kernel_size=4, stride=2, padding=1, weight=init_transposed_weight())
    x = leaky_relu(x, alpha=0.2)
    # Final 3x3 convolution and activation
    x = conv2d(x, kernel_size=3, stride=1, padding=1, weight=init_conv_weight())
    x = torch.sigmoid(x)
    return x
```

### Parameters and Typical Values
*   **Batch Size:** 8 real samples, 4 rendered fake samples, and 4 additional fake samples from history when training the discriminator [S2].
*   **LeakyReLU Slope:** 0.2 [S1, S2].
*   **L2 Regularization:** Applied to discriminator weights $\Theta_D$ [S2].
*   **Padding:** Mirrored padding is used instead of zero padding to avoid issues described in [31] [S2].

### Edge Cases and Pitfalls
*   **Resolution Mismatch:** If the radiance field network is sampled at a lower resolution than the final output, generated depth maps will have lower resolution than real examples [S1]. To prevent the discriminator from exploiting this detail difference, downsample all real depth maps to match the generated depth map resolution, then upsample both back to full resolution [S1].

## Subtopics

### Relativistic GAN Discriminator Loss
The relativistic GAN formulation allows different resolutions and batch sizes for real and fake samples [S2]. The 'average' formulation is theoretically flexible, but the least-squares variant gives empirically better results in this context [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Stabilizes training of GAN-based volume rendering. The residual architecture and minibatch standard deviation help capture fine details [S1].
*   **Limitations:** Requires careful handling of resolution mismatches between real and generated data [S1]. The relativistic loss variant requires tuning between 'average' and least-squares formulations [S2].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The discriminator architecture is based on StyleGAN2 [S1]. The decoder architecture is detailed in unconstrained scene generation [S1]. Training procedures including the history buffer and relativistic loss are detailed in global transport for fluid reconstruction [S2].
*   **History:** Developed to address the instability of GAN training in 3D volume rendering.
*   **Usage:** Used in differentiable volume rendering pipelines, particularly in GAN-based approaches for scene generation and fluid reconstruction [S1, S2].

## Sources
[S1] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
[S2] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
