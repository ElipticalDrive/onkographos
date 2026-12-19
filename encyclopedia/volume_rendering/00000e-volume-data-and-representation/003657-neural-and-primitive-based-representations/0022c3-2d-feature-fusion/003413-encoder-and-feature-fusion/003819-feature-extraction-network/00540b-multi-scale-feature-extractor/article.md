# Multi-Scale Feature Extractor

Also called: ResNet-34 with FPN

## Overview
The Multi-Scale Feature Extractor generates semantic-aware multi-scale features from input reference images for 3D scene understanding [S1]. It differs from single-resolution encoders by explicitly producing a feature hierarchy via a Feature Pyramid Network (FPN) applied to a shared ResNet-34 backbone [S1].

## How it works
**Inputs and Outputs:**
- Input: A set of reference images $\{I_i\}$, where $i$ indexes the image [S1].
- Output: Multi-scale semantic features $\boldsymbol{F}^{sem}_i$ for each image $I_i$ [S1].

**Data Structures:**
- $\boldsymbol{I}_i$: Input image tensor [S1].
- $\boldsymbol{F}^{sem}_i$: List of multi-scale feature maps. The exact channel dimensions and spatial resolutions are not given in the sources [G].

**Steps:**
1. **Shared Encoding:** For each reference image $I_i$, pass the image through a shared ResNet-34 encoder [S1].
2. **Feature Pyramid Construction:** Pass the output of the ResNet-34 through a Feature Pyramid Network (FPN) module to produce the multi-scale semantic features $\boldsymbol{F}^{sem}_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_scale_feature_extractor(images: List[Tensor]) -> List[List[Tensor]]:
    """Extracts multi-scale semantic features for reference images."""
    all_features = []
    for img in images:
        # Step 1: Shared ResNet-34 encoding
        # Extracts hierarchical feature maps at stages C2, C3, C4, C5
        c2, c3, c4, c5 = resnet34(img)
        
        # Step 2: FPN module to produce multi-scale features F^{sem}_i
        # Standard FPN top-down pathway with lateral connections [G]
        p5 = conv1x1(c5)
        p4 = conv1x1(c4) + upsample(p5)
        p3 = conv1x1(c3) + upsample(p4)
        p2 = conv1x1(c2) + upsample(p3)
        
        # Apply 3x3 convolutions to each level
        f2 = conv3x3(p2)
        f3 = conv3x3(p3)
        f4 = conv3x3(p4)
        f5 = conv3x3(p5)
        
        all_features.append([f2, f3, f4, f5])
    return all_features
```

**Parameters:**
- ResNet-34: Standard ResNet-34 architecture [S1].
- FPN: Feature Pyramid Network module [S1].

**Edge Cases and Pitfalls:**
- The source does not specify how the multi-scale features $\boldsymbol{F}^{sem}_i$ are structured (e.g., channel counts, resolutions) [G].
- The source does not specify if the ResNet-34 weights are pre-trained or trained from scratch [G].

## Subtopics

### [Multi-Scale Tri-Plane Architecture](17489-multi-scale-tri-plane-architecture.md)
The Multi-Scale Tri-Plane Architecture (MSA) is a neural representation method that uses learnable feature planes at multiple resolutions to encode scene geometry and appearance, serving as an alternative to Self-Attention Convolution (SAC) for handling multi-frequency information. It differs from single-resolution tri-plane methods by explicitly constructing a hierarchy of planes to mimic frequency bands, allowing the network to capture details across different scales through feature concatenation.

## Operating characteristics
Not given in the sources.

## Background
The Multi-Scale Feature Extractor is part of the GP-NeRF framework, which aims to generalize NeRF for context-aware 3D scene understanding [S1]. It was introduced in the paper "GP-NeRF: Generalized Perception NeRF for Context-Aware 3D Scene Understanding" [S1]. It builds on the [Feature Extraction Network](8151-feature-extraction-network.md), which uses ResNet-34 with specific convolutional and up-convolutional layers for feature fusion.

## Sources
[S1] GP-NeRF: Generalized Perception NeRF for Context-Aware 3D Scene Understanding, https://doi.org/10.1109/cvpr52733.2024.02051, fetched 2026-10-26
