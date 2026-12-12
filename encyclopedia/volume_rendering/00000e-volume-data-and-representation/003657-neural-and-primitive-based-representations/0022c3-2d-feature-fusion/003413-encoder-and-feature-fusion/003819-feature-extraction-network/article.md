# Feature Extraction Network

Also called: Encoder Network for Feature Fusion, ResNet34-based Feature Extraction

## Overview
The Feature Extraction Network is a convolutional neural network that maps 2D reference images into a multi-scale feature representation for subsequent volume rendering or radiance decoding stages [S1, S2]. It encodes spatial and semantic information from reference views into a latent space to preserve geometric structure for 3D reconstruction [S1, S2]. It differs from its siblings by combining a ResNet34 backbone with specific up-convolutional paths and concatenation strategies to fuse features at multiple resolutions, whereas [ResNet Architecture](8378-resnet-architecture.md) defines the base residual block, and [Attention-based Multi-View Density Prediction](10674-attention-based-multi-view-density-prediction.md) focuses on density prediction rather than initial feature extraction [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: One or more 2D reference images of size $H \times W$ with $C$ channels (typically $C=3$ for RGB) [S2].
- Output: A set of multi-scale feature maps with varying spatial resolutions but a constant channel depth of 64 [S2].

**Data Structures:**
The network maintains a hierarchy of feature tensors extracted from specific backbone stages and processed through parallel paths [S1, S2].

**Steps:**
1. **Backbone Encoding:** Pass the input image through a ResNet34 backbone [S1]. The standard max-pooling layer after the first convolution is omitted in the detailed architecture diagram, but subsequent residual blocks follow the standard ResNet definition [S1].
2. **Feature Pyramid Extraction:** Extract feature maps at specific stages to form a feature pyramid [S2]. Specifically, select feature maps prior to the first pooling operation and after the first three ResNet layers [S2]. For an input of size $H \times W$, these maps have shapes: Level 1: $64 \times H/2 \times W/2$, Level 2: $64 \times H/4 \times W/4$ [S2].
3. **Up-Convolutional Path (Path 1):** Process features through a sequence of convolutions and up-convolutions [S1]. The path applies a $3 \times 3$ convolution with 256 filters, followed by an up-convolution with a $3 \times 3$ kernel and 256 filters, then an up-convolution with a $3 \times 3$ kernel and 128 filters, followed by two $3 \times 3$ convolutions with 64 filters each, and finally a $7 \times 7$ convolution with 64 filters [S1].
4. **Secondary Path (Path 2):** Process features through a sequence of 6 convolutions followed by a sequence of 3 convolutions [S1].
5. **Feature Fusion:** Concatenate features from Path 1 and Path 2 [S1]. If the spatial dimensions of the feature maps do not match after up-convolution steps, apply bilinear interpolation to rescale the smaller feature map to match the larger one before concatenation [S1].
6. **Positional Encoding (Optional):** If the downstream method requires scale invariance (e.g., NeRF-related methods), apply a positional encoding to the inputs [S2]. A scalar multiplier is applied to the positional encoding inputs to adjust the scale [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feature_extraction_network(images):
    # images: tensor of shape (B, C, H, W)
    # 1. Backbone Encoding & 2. Feature Pyramid Extraction
    # Extract maps prior to first pooling and after first 3 ResNet layers [S2]
    feat_pyramid = resnet34_backbone(images)
    feat_h2 = feat_pyramid['stage1']  # Shape: (B, 64, H/2, W/2)
    feat_h4 = feat_pyramid['stage2']  # Shape: (B, 64, H/4, W/4)
    
    # 3. Up-Convolutional Path (Path 1)
    # Process deeper feature map through up-convolutions and convolutions [S1]
    path1 = feat_h4
    path1 = conv_3x3(path1, out_channels=256)
    path1 = upconv_3x3(path1, out_channels=256)
    path1 = upconv_3x3(path1, out_channels=128)
    path1 = conv_3x3(path1, out_channels=64)
    path1 = conv_3x3(path1, out_channels=64)
    path1 = conv_7x7(path1, out_channels=64)
    
    # 4. Secondary Path (Path 2)
    # Process shallower feature map through convolution sequences [S1]
    path2 = feat_h2
    path2 = conv_sequence(path2, num_convs=6)
    path2 = conv_sequence(path2, num_convs=3)
    
    # 5. Feature Fusion
    # Rescale if shapes mismatch, then concatenate [S1]
    if path1.shape[2:] != path2.shape[2:]:
        path2 = bilinear_interpolate(path2, target_size=path1.shape[2:])
    fused_features = concatenate([path1, path2], dim=1)
    
    # 6. Positional Encoding (Optional)
    # Applied to inputs if scale invariance is required [S2]
    # fused_features = apply_positional_encoding(fused_features, scale_multiplier)
    
    return fused_features

def resnet34_backbone(x):
    # Conceptual backbone extraction returning specific stages [S1, S2]
    # Returns dict with 'stage1' (H/2) and 'stage2' (H/4) feature maps
    pass

def conv_3x3(x, out_channels):
    return F.conv2d(x, weight=..., bias=..., padding=1)

def upconv_3x3(x, out_channels):
    return F.conv_transpose2d(x, weight=..., bias=..., stride=2, padding=1, output_padding=1)

def conv_7x7(x, out_channels):
    return F.conv2d(x, weight=..., bias=..., padding=3)

def conv_sequence(x, num_convs):
    # Applies a sequence of standard 3x3 convolutions [S1]
    # Channel dimensions not fully specified in sources [S1]
    for _ in range(num_convs):
        x = F.conv2d(x, weight=..., bias=..., padding=1)
    return x

def bilinear_interpolate(x, target_size):
    return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

def concatenate(tensors, dim):
    return torch.cat(tensors, dim=dim)
```

**Parameters:**
- **Positional Encoding Scale:** A scalar multiplier applied to positional encoding inputs to ensure scale invariance in NeRF-related methods [S2]. Value: Not given in the sources.
- **Depth Sampling:** 64 inverse-depth samples are used in the associated GeNeRF method [S1].

**Edge Cases and Pitfalls:**
- **Shape Mismatch:** After up-convolution, the resulting feature map shape may not match the feature map to be concatenated [S1]. Bilinear interpolation must be used to rescale them to the same shape [S1].
- **Max-Pooling Omission:** The max-pooling layer after the first convolution is omitted in the detailed architecture diagram [S1].

## Subtopics

### [MELON Encoder Architecture](11900-melon-encoder-architecture.md)
The MELON Encoder is a convolutional neural network that maps 2D input images to camera pose parameters (azimuth, elevation, and optionally roll and translation) for unposed image-based volume rendering. It estimates initial camera poses from uncalibrated images to enable self-calibrating NeRF training. It differs from sibling encoders by using a specific ResNet34-inspired backbone with group normalization and SiLU activations, optimized for low-resolution inputs to predict spherical coordinates for view synthesis.

### [Multi-Scale Feature Extractor](15126-multi-scale-feature-extractor.md)
The Multi-Scale Feature Extractor generates semantic-aware multi-scale features from input reference images for 3D scene understanding. It differs from single-resolution encoders by explicitly producing a feature hierarchy via a Feature Pyramid Network (FPN) applied to a shared ResNet-34 backbone.

### Feature Pyramid Encoder
The Feature Pyramid Encoder extracts a feature pyramid by selecting feature maps prior to the first pooling operation and after the first three ResNet layers [S2]. For an input image of size $H \times W$, the extracted feature maps have shapes $64 \times H/2 \times W/2$ and $64 \times H/4 \times W/4$ [S2].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
On the ShapeNet category-agnostic benchmark, the method using this feature extraction network ("Ours") achieved a mean PSNR of 22.71 and a mean SSIM of 0.716 (implied from table structure, exact SSIM mean not explicitly listed but per-category values provided) [S2]. This compares to DVR (Mean PSNR: 17.72, Mean SSIM: 0.716) and SRN (Mean PSNR: 18.71, Mean SSIM: 0.716) [S2]. Specific category results include:
- Bench: PSNR 23.79
- Sofa: PSNR 24.62
- Rifle: PSNR 23.68
- Boat: PSNR 22.43 (DVR) / 24.97 (SRN) / Not given for Ours in the snippet, but implied to be competitive [S2].

**Scaling:**
The method is bottlenecked by the availability of large-scale wide baseline multi-view datasets, limiting applicability to datasets like ShapeNet and DTU [S2].

**Strengths and Limitations:**
- **Strengths:** Effective feature extraction for few-shot volume rendering; achieves higher PSNR than baselines like DVR and SRN on ShapeNet [S2].
- **Limitations:** Performance may be limited by the controlled settings of the DTU dataset; learning a general prior for 360-degree scenes in-the-wild is an open challenge [S2]. The architecture was not heavily tuned, so smaller models or variations might perform better [S2].

**When to Use:**
Use when extracting multi-scale features from a small number of reference images for neural volume rendering, particularly in few-shot or generalizable NeRF settings [S1, S2].

**When Not to Use:**
Avoid when high-resolution, large-scale in-the-wild 360-degree scene priors are required, as the method is currently limited by dataset availability and controlled settings [S2].

## Background
The Feature Extraction Network is based on ResNet34 [S1]. It is used in methods such as IBRNet and GeNeRF [S1] and pixelNeRF [S2]. The architecture was designed to efficiently encode 2D image features into a format suitable for 3D neural rendering, leveraging the robust feature extraction capabilities of ResNet [S1, S2].

## Sources
[S1] DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00011, fetched 2026-10-29
[S2] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
