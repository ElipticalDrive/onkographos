# Adaptive Instance Normalization (AdaIN)


## Overview
Adaptive Instance Normalization (AdaIN) is a feature modulation technique that aligns the statistical moments (mean and variance) of a content feature map with those of a style feature map, enabling arbitrary style transfer without iterative optimization [S2]. It differs from its parent, [Color Transfer](13520-color-transfer.md), which operates on final pixel colors, by operating on intermediate neural network feature representations to preserve structural content while applying stylistic color distributions [S2]. It differs from [Neural Style Transfer (NST)](14833-neural-style-transfer-nst.md) by decoupling the style application from the content structure extraction, allowing the style to be applied to any content input via simple statistical alignment rather than loss-based optimization [S1, S2].

## How it works
**Inputs and Outputs:**
- Input $x$: A feature tensor representing the content input [S2].
- Input $y$: A feature tensor representing the style input [S2].
- Output: A feature tensor $\hat{x}$ with the spatial structure of $x$ but the statistical distribution of $y$ [S2].

**Data Structures:**
- Feature tensors are typically 4D: $(N, C, H, W)$ for images or 5D: $(N, C, D, H, W)$ for volumes, where $N$ is batch size, $C$ is channels, and spatial dimensions follow [G].
- Statistics $\mu$ and $\sigma$ are computed per channel across spatial (and depth) dimensions [G].

**Formulas:**
The core AdaIN operation is defined as [S2]:
$$ \text{AdaIN}(x, y) = \frac{\sigma(y)}{\sigma(x)} (x - \mu(x)) + \mu(y) $$
Where:
- $\mu(x)$ is the mean of $x$ computed across spatial dimensions for each channel [G].
- $\sigma(x)$ is the standard deviation of $x$ computed across spatial dimensions for each channel [G].
- $\mu(y)$ and $\sigma(y)$ are the mean and standard deviation of $y$ computed similarly [G].

For comparison, standard Instance Normalization (IN) is defined as [S1]:
$$ \text{IN}(x) = \gamma \frac{x - \mu_x}{\sigma_x} + \beta $$
Where $\gamma$ and $\beta$ are learned scale and shift parameters [S1]. AdaIN replaces the IN layers in the decoder with style-driven modulation, using the TF descriptor or style input to determine the modulation parameters [S1, S2].

**Steps:**
1. Compute the mean $\mu(x)$ and standard deviation $\sigma(x)$ of the content feature tensor $x$ along the spatial dimensions (and depth, if volumetric) for each channel [G].
2. Compute the mean $\mu(y)$ and standard deviation $\sigma(y)$ of the style feature tensor $y$ along the same dimensions for each channel [G].
3. Normalize $x$ by subtracting $\mu(x)$ and dividing by $\sigma(x)$ [G].
4. Scale the normalized $x$ by $\sigma(y)$ [G].
5. Shift the result by adding $\mu(y)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mean_std(tensor):
    # Compute mean and std across spatial dimensions (H, W) and depth (D) if present
    spatial_dims = [2, 3, 4] if len(tensor.shape) == 5 else [2, 3]
    mean = tensor.mean(dim=spatial_dims, keepdim=True)
    var = tensor.var(dim=spatial_dims, keepdim=True, unbiased=False)
    std = (var + 1e-9).sqrt()
    return mean, std

def adain(content_features, style_features):
    mu_x, sigma_x = compute_mean_std(content_features)
    mu_y, sigma_y = compute_mean_std(style_features)
    normalized_x = (content_features - mu_x) / sigma_x
    output = sigma_y * normalized_x + mu_y
    return output
```

**Parameters:**
- $x$: Content input feature map [S2].
- $y$: Style input feature map [S2].
- Epsilon ($\epsilon$): A small constant (e.g., $10^{-9}$) added to the variance before square root to prevent division by zero [G].

**Edge Cases and Pitfalls:**
- **Zero Variance:** If a channel in the content or style feature map has zero variance (constant value), division by zero occurs. A small epsilon must be added to the variance term [G].
- **Batch Dependency:** Standard AdaIN computes statistics over the spatial dimensions of the input tensor. In volumetric rendering, if the input is a batch of sampled points, the statistics are local to that batch, which can lead to inconsistency across different views or blocks [S3].

## Subtopics

### [Neural Style Transfer (NST)](14833-neural-style-transfer-nst.md)
Neural Style Transfer (NST) is a technique that applies the visual characteristics of an artistic style to a content image while preserving the original content structure. It differs from its parent, Adaptive Instance Normalization (AdaIN), which aligns feature map statistics for arbitrary style transfer, by relying on CNN-based feature extraction to guide the stylization process.

### FPRF
FPRF is a method for photorealistic style transformation that stylizes 3D scenes without optimization, using a radiance field for geometry/content and a style dictionary module with style attention [S2]. It utilizes AdaIN to stylize 3D scenes without optimization, enabling rapid style manipulation [S2]. It outperforms previous 3D photorealistic appearance editing methods by achieving transformation with multiple style references in less training time [S2].

### Linear Style Transfer (LST)
Linear Style Transfer (LST) is a method that improves efficiency over AdaIN by learning linear transformations directly to the feature maps, realizing fast and scalable style transfer across multiple styles [S2].

### Volume-adaptive Instance Normalization
Volume-adaptive Instance Normalization is a normalization technique that uses the learned mean and variance of the whole volume during inference to eliminate dependency on holistic statistics of the sampled point batch, improving stylization quality and maintaining multi-view consistency [S3]. Vanilla IN produces severe block-shape artifacts because the transformation of each batch is conditioned on the holistic statistics of itself, leading to inconsistent stylization per block [S3]. Discarding IN entirely compromises stylization quality, failing to capture the correct color tone of the reference style, because IN removes the original style information of the content image which facilitates the transfer of the reference style [S3].

### AdaIN Transformer
The AdaIN Transformer variant uses a mapping network to modify latent code $z$ into style code $w$ [S4]. It conditions the synthesis process using AdaIN, where modulation and scaling parameters are derived from style code $w$ [S4]. It replaces layer norm in attention and MLP layers with AdaIN [S4]. It uses general self-attention without positional encoding for coarser levels and local attention for finer levels to reduce computational demand [S4]. It expands features after the coarsest level using subpixel operation with skip connection and repeat Gaussians [S4]. It uses layerscale, a learnable vector initialized to zero, multiplying the output of residual blocks to stabilize early training, and an adaptive version conditioned by latent code $z$ on every attention and MLP layer [S4]. It conditions the color layer with camera direction to model view-dependent characteristics and employs a background generator with reduced capacity, resulting in Gaussians within a sphere of radius 3, while foreground resides in $[-1, 1]$ cube [S4].

## Operating characteristics
**Time and Memory Complexity:**
- AdaIN is computationally inexpensive, requiring only mean and variance calculations and element-wise operations, making it $O(N \cdot C \cdot H \cdot W)$ [S2].
- It is significantly faster than iterative optimization-based style transfer methods [S2].

**Measured Performance:**
- In 3D style transfer, AdaIN-based methods like FPRF achieve photorealistic results with multiple style references in less training time compared to previous methods [S2].
- In generative models (e.g., GSGAN), AdaIN allows for efficient conditioning of the generator, stabilizing training through layerscale mechanisms [S4].

**Scaling:**
- AdaIN scales well with resolution as the operation is independent of spatial dimensions [S2].
- In volumetric rendering, standard AdaIN may not scale well across large volumes due to batch-dependent statistics, necessitating volume-adaptive variants [S3].

**Strengths and Limitations:**
- **Strengths:** Fast, arbitrary style transfer, easy to integrate into neural networks, preserves content structure [S2].
- **Limitations:** Can produce block artifacts in volumetric rendering if applied per-batch without global statistics [S3]. Requires corresponding style features for effective transfer [S2].

**When to Use:**
- Use when fast, arbitrary style transfer is needed without iterative optimization [S2].
- Use in neural network decoders to inject style information [S1].
- Use in 3D generation models to condition feature maps with style codes [S4].

**When Not to Use:**
- Do not use when strict multi-view consistency is required in volumetric rendering without volume-adaptive modifications [S3].

## Background
Adaptive Instance Normalization (AdaIN) was introduced as a method to achieve arbitrary style transfer by aligning the mean and variance of feature maps extracted from content images with those of style images [S2]. It builds upon Instance Normalization (IN), which normalizes tensors to zero mean and unit variance [S1]. AdaIN was initially proposed for 2D image style transfer [S2] and has since been adapted for various applications, including volumetric rendering and 3D Gaussian Splatting [S1, S3, S4]. The technique allows for the decoupling of content and style, enabling the application of any style to any content input efficiently [S2].

## Sources
[S1] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] StyleRF: Zero-Shot 3D Style Transfer of Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00806, fetched 2026-10-26
[S4] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
