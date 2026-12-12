# Color Transfer

Also called: Reference Image Color Transfer, Style Transfer (Color)

## Overview
Color Transfer is a technique applied to improve the color match between final volume renderings and an input style image [S1]. It operates on the final pixel colors rather than intermediate neural network feature representations, distinguishing it from methods like Adaptive Instance Normalization (AdaIN) which align statistical moments of feature maps [G].

## How it works
The specific mathematical formulation and implementation details for the general Color Transfer method are not fully specified in the provided sources beyond its high-level goal [S1]. The method generally involves mapping the color space statistics of a reference image to a target rendering [G].

1. **Input**: A target volume rendering $T$ and a reference style image $R$ [G].
2. **Color Space**: Not given in the sources [G]. Common choices in related methods include RGB, Lab, or YCbCr [G].
3. **Statistical Analysis**: Compute the mean vector and covariance matrix for both $R$ and $T$ [G].
4. **Transformation**: Apply a linear transformation to the target pixels to match the reference statistics [G].
5. **Output**: The transformed image with the color palette of $R$ but the structure of $T$ [G].

**Parameters**: Color space and regularization values are not given in the sources [G].
**Edge cases and pitfalls**: Singular covariance matrices and luminance leakage are potential issues in statistical color transfer methods, typically handled via regularization or perceptual color spaces [G]. Out-of-gamut colors may require clipping [G].

## Subtopics

### [Adaptive Instance Normalization (AdaIN)](14826-adaptive-instance-normalization-adain.md)
Adaptive Instance Normalization (AdaIN) is a feature modulation technique that aligns the statistical moments (mean and variance) of a content feature map with those of a style feature map, enabling arbitrary style transfer without iterative optimization. It differs from its parent, [Reference Image Guided Colorization](13231-reference-image-guided-colorization.md), which operates on final pixel colors, by operating on intermediate neural network feature representations to preserve structural content while applying stylistic color distributions. It differs from [Neural Style Transfer (NST)](14833-neural-style-transfer-nst.md) by decoupling the style application from the content structure extraction, allowing the style to be applied to any content input via simple statistical alignment rather than loss-based optimization.

### PhotoWCT
PhotoWCT is a method that employs whitening and coloring transforms (WCT) to align the feature statistics of the content and style images, aiming to generate consistent and visually coherent results [S2]. It operates in the feature space of a neural network, using whitening to remove style information from the content features and coloring to inject the style features, effectively maintaining scene structure while transferring artistic styles [S2].

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are not given in the sources [G].

## Background
Color Transfer is used within the Artistic Radiance Fields (ARF) framework to improve the color match between final renderings and input style images [S1]. In this context, it complements feature-based content losses and is applied alongside deferred back-propagation, which addresses the memory and resolution constraints of volumetric radiance field rendering [S1]. It is part of a broader family of Reference Image Guided Colorization techniques [G].

## Sources
[S1] ARF: Artistic Radiance Fields, https://core.ac.uk/works/391332776, fetched 2026-10-30
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
