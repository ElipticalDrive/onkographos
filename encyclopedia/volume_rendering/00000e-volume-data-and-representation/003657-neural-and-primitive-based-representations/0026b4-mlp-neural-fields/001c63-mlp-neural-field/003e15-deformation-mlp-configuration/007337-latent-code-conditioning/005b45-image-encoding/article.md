# Image Encoding

Also called: Image Encoder

## Overview
Image Encoding is a method for conditioning a neural field decoder by extracting a global latent vector from a single input appearance image [S1, S2]. It solves the problem of transferring 2D texture or color information to a 3D representation without explicit 3D supervision or UV mapping [S1, S2]. Unlike sibling methods that may predict weights or use shared branches, Image Encoding typically employs a pre-trained convolutional network to map the input image to a fixed-dimensional latent code, which is then concatenated with spatial coordinates at the decoder's input [S1, S2]. This approach captures overall color distribution but may fail to correctly assign specific textures to individual 3D parts [S1].

## How it works
**Inputs and Outputs:**
- Input: An RGB appearance image $A$ (typically $H \times W \times 3$) [S1, S2].
- Output: A latent code vector $z \in \mathbb{R}^D$ [S1, S2].

**Data Structures:**
- Latent Code $z$: A fixed-dimensional vector [S1, S2]. The dimension $D$ is a hyperparameter. For general volumetric data, $D=512$ is common [S1]. For shape/color disentanglement, $D=32$ is used [S1].

**Method Steps:**
1. **Image Preprocessing:** Normalize the input image $A$ to the range expected by the encoder (e.g., ImageNet statistics if using a pre-trained ResNet) [S2].
2. **Feature Extraction:** Pass $A$ through the Image Encoder network. The encoder is typically a pre-trained ResNet-18 architecture [S2].
3. **Latent Code Generation:** Extract the final feature representation. In the standard ResNet-18 configuration, this involves global average pooling followed by a linear projection to dimension $D$ [S2].
4. **Conditioning:** Append $z$ to the input spatial coordinates $x$ (and optionally viewing direction $d$) before feeding them into the neural field decoder $f_\theta$ [S1]. For mesh-based or shape-conditioned variants, the latent code conditions the texture field alongside a shape embedding $s$ [S2]. The decoder predicts volumetric properties (e.g., density, color) based on the concatenated input [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_encoding(image: Array, encoder: Module, decoder: Module, points: Array) -> Array:
    """
    Encodes an image into a latent code and conditions the decoder for a set of 3D points.
    
    Args:
        image: Input RGB image tensor of shape (H, W, 3).
        encoder: Pre-trained ResNet-18 encoder module.
        decoder: Neural field decoder (MLP) module.
        points: 3D spatial coordinates tensor of shape (N, 3).
        
    Returns:
        Decoded properties (e.g., color) for each point.
    """
    # Normalize image if required by encoder (e.g., ImageNet statistics)
    # [G] Standard normalization subtracts channel means and divides by channel standard deviations
    normalized_image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    # Extract latent code z via encoder forward pass
    # ResNet-18 typically ends with GlobalAvgPool and a Linear layer
    z = encoder(normalized_image)
    
    # Condition the decoder
    # Broadcast z to match the number of query points N
    N = points.shape[0]
    z_broadcast = repeat(z, (N, 1))
    
    # Concatenate spatial coordinates with latent code
    decoder_input = concatenate(points, z_broadcast, axis=-1)
    
    # Decode properties (e.g., color)
    output = decoder(decoder_input)
    
    return output
```

**Parameters:**
- Encoder Architecture: ResNet-18 [S2].
- Pre-training: ImageNet [S2].
- Latent Dimension $D$: Hyperparameter. For general volumetric data, $D=512$ [S1]. For shape/color disentanglement, $D=32$ [S1].

**Edge Cases and Pitfalls:**
- **Part-level Accuracy:** The method captures overall color but fails to assign it correctly to individual 3D parts [S1].
- **Resolution:** Performance is sensitive to voxel resolution; higher resolutions may require more detailed latent codes [S1].

## Subtopics

### SegFormer B5 Encoder
An encoder architecture using the SegFormer B5 backbone to predict a latent code $w$, a canonical map, and a segmentation mask from a single input RGB image [S3]. It is used for bootstrapping latent codes and pose estimation [S3].
- **Input:** 128x128, 3-channel RGB image [S3].
- **Architecture:**
    1. SegFormer B5 backbone (pre-trained on ImageNet) [S3].
    2. Intermediate feature map: 32x32, 512 channels [S3].
    3. Up Bilinear 4x upsampling [S3].
    4. Conv2D 3x3, 512 channels, ReLU activation [S3].
    5. Conv2D 3x3, 512 channels, ReLU activation [S3].
    6. Two heads:
        - Latent Code Regressor: Linear layer, 512 channels, Leaky ReLU (a=0.2) activation [S3].
        - Canonical Map: Conv2D 3x3, 3 channels output [S3].
        - Segmentation Mask: Conv2D 3x3, 1 channel output, Sigmoid activation [S3].
- **Pitfall:** The latent code regressor uses Leaky ReLU in the final layer to mimic GAN mapping network behavior [S3].
- **Loss Functions:**
    - Latent Loss: $L_{latent} = \|\hat{w} - w\|_2$ [S3].
    - Mask Loss: $L_{mask} = \frac{1}{WH} \sum_{i=1}^H \sum_{j=1}^W |\hat{m}_{i,j} - m_{i,j}|$ [S3].
    - Map Loss: $L_{map} = \frac{1}{WH} \sum_{i=1}^H \sum_{j=1}^W \|\hat{p}_{i,j} - p_{i,j}\|$ [S3].
    - Total Loss: $L_{total} = L_{latent} + L_{mask} + L_{map}$ [S3].

## Operating characteristics
- **Time Complexity:** Determined by the encoder and decoder forward passes. ResNet-18 is lightweight, while SegFormer B5 is heavier due to transformer components [S2, S3].
- **Memory Complexity:** Requires storing the latent code $z$ (or $w$) and the encoder weights [S2, S3].
- **Performance:** Image Encoding achieves better perceptual quality than single-to-multiview methods but is inferior to NVR+ in capturing fine textures and shadows [S1]. It captures overall color but fails to assign it correctly to individual parts [S1].
- **Strengths:** Simple to implement; leverages pre-trained models; no need for UV mapping [S2].
- **Limitations:** Global code may not capture local geometric variations in texture; may produce blurry results for fine details [S1].

## Background
Image Encoding was introduced in the context of Neural Voxel Rendering (NVR) and Texture Fields [S1, S2]. It builds on the idea of using latent codes to condition neural fields, similar to Conditional Radiance Fields [Conditional Radiance Field](15965-conditional-radiance-field.md). The method was proposed to handle appearance transfer from 2D images to 3D representations without explicit 3D texture supervision [S1, S2]. Variants like the SegFormer B5 encoder were later developed for more complex tasks like pose estimation and canonical map prediction [S3].

## Sources
[S1] Neural Voxel Renderer: Learning an Accurate and Controllable Rendering Tool, https://doi.org/10.1109/cvpr42600.2020.00546, fetched 2026-10-26
[S2] Texture Fields: Learning Texture Representations in Function Space, https://doi.org/10.1109/iccv.2019.00463, fetched 2026-10-26
[S3] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
