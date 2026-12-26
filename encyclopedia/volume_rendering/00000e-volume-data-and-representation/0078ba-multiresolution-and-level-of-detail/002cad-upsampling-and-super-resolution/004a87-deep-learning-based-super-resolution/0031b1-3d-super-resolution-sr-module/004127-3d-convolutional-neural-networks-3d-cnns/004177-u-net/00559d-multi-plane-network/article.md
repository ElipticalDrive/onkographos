# Multi-Plane Network

Also called: Network Architecture for Multi-Plane Output, U-Net with Transposed Convolutions

## Overview
The Multi-Plane Network (MPN) is a 3D U-Net variant that processes neural point features through a sequence of 3D convolutions, pooling, and transposed convolutions with skip connections [S1]. It outputs two feature maps: one with 3 channels and one with 1 channel [S1]. It builds on [U-Net](10523-u-net.md).

## How it works
### Inputs and Outputs
Input: neural point features with 11 channels [S1].
Output: two $1\times1\times1$ convolution results applied to the final decoder features: one with 3 channels using Leaky ReLU, and one with 1 channel using Softmax [S1].

### Data Structures
The architecture consists of an encoder path, a bottleneck, and a decoder path with skip connections [S1]. The layer specifications are [S1]:
1. **conv0**: $1\times1\times1$ kernel, stride $1\times1\times1$, dilation $1$, in 11, out 16, lrelu [S1].
2. **conv1**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 16, out 32, lrelu [S1].
3. **maxpool1**: $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 32, out 32, lrelu [S1].
4. **conv2**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 32, out 32, lrelu [S1].
5. **maxpool2**: $2\times1\times1$ kernel, stride $2\times1\times1$, dilation $1$, in 32, out 32, lrelu [S1].
6. **conv3**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 32, out 64, lrelu [S1].
7. **maxpool3**: $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 64, out 64, lrelu [S1].
8. **conv4**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 64, out 64, lrelu [S1].
9. **maxpool4**: $2\times1\times1$ kernel, stride $2\times1\times1$, dilation $1$, in 64, out 64, lrelu [S1].
10. **conv5**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 64, out 128, lrelu [S1].
11. **maxpool5**: $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 128, out 128, lrelu [S1].
12. **conv6**: $1\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 128, out 128, lrelu [S1].
13. **up1**: Transposed convolution, $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 128, out 64, lrelu [S1].
14. **conv7**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 128, out 64, lrelu [S1].
15. **up2**: Transposed convolution, $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 64, out 64, lrelu [S1].
16. **conv8**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 128, out 64, lrelu [S1].
17. **up3**: Transposed convolution, $2\times1\times1$ kernel, stride $2\times1\times1$, dilation $1$, in 64, out 64, lrelu [S1].
18. **conv9**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 128, out 32, lrelu [S1].
19. **up4**: Transposed convolution, $2\times2\times2$ kernel, stride $2\times2\times2$, dilation $1$, in 32, out 32, lrelu [S1].
20. **conv10**: $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 64, out 32, lrelu [S1].
21. **up5**: Transposed convolution, $3\times3\times3$ kernel, stride $1\times1\times1$, dilation $1$, in 32, out 32, lrelu [S1].
22. **conv11**: $1\times1\times1$ kernel, stride $1\times1\times1$, dilation $1$, in 32, out 3, lrelu [S1].
23. **conv11**: $1\times1\times1$ kernel, stride $1\times1\times1$, dilation $1$, in 32, out 1, softmax [S1].

Skip connections concatenate the decoder output with the corresponding encoder output before each decoder convolution: `up1` output concatenates with `conv5` output, `up2` with `conv4`, `up3` with `conv3`, `up4` with `conv2`, and `up5` with `conv1` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MultiPlaneNetwork(features):
    # Standard operations defined for self-containment
    def conv3d(x, in_ch, out_ch, kernel, stride, padding=0):
        # 3D convolution: output spatial dims = floor((input - kernel + 2*padding)/stride) + 1
        return x.conv3d(kernel, stride, padding, in_ch, out_ch)
    def maxpool3d(x, kernel, stride, padding=0):
        # 3D max pooling: output spatial dims = floor((input - kernel + 2*padding)/stride) + 1
        return x.maxpool(kernel, stride, padding)
    def transpose_conv3d(x, out_ch, kernel, stride, padding=0):
        # 3D transposed convolution: output spatial dims = (input - 1)*stride - 2*padding + kernel
        return x.transposed_conv(kernel, stride, padding, out_ch)
    def concatenate(a, b, dim=1):
        # Channel-wise concatenation
        return np.concatenate([a, b], axis=dim)
    def lrelu(x, negative_slope=0.2):
        return np.where(x > 0, x, negative_slope * x)
    def softmax(x, dim=1):
        exp_x = np.exp(x - np.max(x, axis=dim, keepdims=True))
        return exp_x / np.sum(exp_x, axis=dim, keepdims=True)

    # Encoder
    f0 = lrelu(conv3d(features, 11, 16, 1, 1))
    f1 = lrelu(conv3d(f0, 16, 32, 3, 1))
    f2 = lrelu(maxpool3d(f1, 2, 2))
    f3 = lrelu(conv3d(f2, 32, 32, 3, 1))
    f4 = lrelu(maxpool3d(f3, (2,1,1), (2,1,1)))
    f5 = lrelu(conv3d(f4, 32, 64, 3, 1))
    f6 = lrelu(maxpool3d(f5, 2, 2))
    f7 = lrelu(conv3d(f6, 64, 64, 3, 1))
    f8 = lrelu(maxpool3d(f7, (2,1,1), (2,1,1)))
    f9 = lrelu(conv3d(f8, 64, 128, 3, 1))
    f10 = lrelu(maxpool3d(f9, 2, 2))
    f11 = lrelu(conv3d(f10, 128, 128, (1,3,3), 1))

    # Decoder with Skip Connections
    u1 = transpose_conv3d(f11, 64, 2, 2)
    d1 = lrelu(conv3d(concatenate(u1, f9), 128, 64, 3, 1)) # Note: evidence specifies in 128 despite skip concatenation [G]
    u2 = transpose_conv3d(d1, 64, 2, 2)
    d2 = lrelu(conv3d(concatenate(u2, f7), 128, 64, 3, 1))
    u3 = transpose_conv3d(d2, 64, (2,1,1), (2,1,1))
    d3 = lrelu(conv3d(concatenate(u3, f5), 128, 32, 3, 1))
    u4 = transpose_conv3d(d3, 32, 2, 2)
    d4 = lrelu(conv3d(concatenate(u4, f3), 64, 32, 3, 1))
    u5 = transpose_conv3d(d4, 32, 3, 1)
    d5 = lrelu(conv3d(concatenate(u5, f1), 64, 32, 3, 1)) # Note: evidence specifies in 32 for final conv [G]

    # Final Outputs
    rgb = lrelu(conv3d(d5, 32, 3, 1, 1))
    density = softmax(conv3d(d5, 32, 1, 1, 1), dim=1)

    return rgb, density
```

### Parameters and Edge Cases
- **Activation**: Leaky ReLU is used for all layers except the final density output, which uses Softmax [S1].
- **Padding**: Not given in the sources.
- **Skip Connections**: The decoder concatenates the upsampled feature map with the corresponding encoder feature map before each decoder convolution [S1].
- **Degenerate Input**: Not given in the sources.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: The method is evaluated on ScanNet and Matterport3D datasets [S1].
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **Scaling**: Not given in the sources.

## Background
The Multi-Plane Network was introduced in [S1] [S1]. It is a 3D U-Net variant that processes neural point features [S1]. It builds on [U-Net](10523-u-net.md).

## Sources
[S1] Neural Point Cloud Rendering via Multi-Plane Projection, https://doi.org/10.1109/cvpr42600.2020.00785, fetched 2026-10-30
