# Feature-Based and Local Classification
## Overview
Feature-Based and Local Classification methods determine the optical properties of volume rendering samples by evaluating classification functions that utilize derived data features—such as gradients, curvature, color ratios, or statistical distributions—rather than relying solely on raw scalar intensity values . This approach solves the problem of distinguishing structures that share similar density or intensity but differ in shape, texture, or flow dynamics [G]. Unlike standard scalar transfer functions, these methods incorporate spatial context or derivative information to modulate optical properties [G].

## Shared principles
Builds on [Classification and transfer functions](38-classification-and-transfer-functions.md), which defines the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ to produce optical properties [G]. The classification function maps a feature vector $\mathbf{f}(\mathbf{x})$—derived from the raw data $V(\mathbf{x})$ and its neighborhood—to color and opacity [G]. The feature vector may include scalar values, gradients, color components, or statistical measures .

## Subtopics

### [Boundary-Enhanced Opacity](795-boundary-enhanced-opacity.md)
Modulates opacity based on local gradient magnitude to emphasize material boundaries and suppress homogeneous interiors. It is view-independent, unlike [Silhouette Enhancement](796-silhouette-enhancement.md), and targets edge emphasis rather than isovalue proximity like [Isovalue Contour Surface Classification](1328-isovalue-contour-surface-classification.md).

### [Data Feature-Based Classification](5934-data-feature-based-classification.md)
Uses derived features like 'range weight' and 'local variance' to capture domain knowledge. It distinguishes itself from global histogram-based methods by incorporating local neighborhood information into the classification decision.

### [Boundary-structure-aware transfer function](6333-boundary-structure-aware-transfer-function.md)
Combines boundary-based and structure-based advantages by using the standard deviation of ambient occlusion to quantify intensity variations across the domain. It enables the separation of materials with similar average intensities but distinct structural contexts, addressing the limitation where standard ambient occlusion fails to distinguish objects with identical intensities but different global structures.

### [Feature-Based Transfer Functions](13183-feature-based-transfer-functions.md)
A general category evaluating local geometric, textural, or physical properties [G]. It builds on [Feature-Based and Local Classification](14297-feature-based-and-local-classification.md) [G].

### [Visual Volume-Grounded Transformer (VVGT)](20019-visual-volume-grounded-transformer-vvgt.md)
A feed-forward framework that distills dense volumetric scalar fields into sparse, high-fidelity 3D Gaussian representations. It distinguishes itself by explicitly grounding 3D geometric primitives in multi-view 2D visual features via an Epipolar Cross-Attention mechanism, rather than relying solely on local scalar derivatives or fixed transfer functions.

## Background
The concept of using derived features for classification in volume rendering emerged as a response to the limitations of 1D transfer functions, which often fail to separate complex structures with overlapping intensity ranges [G]. Early work focused on gradient-based methods to enhance boundaries [G]. Subsequent developments introduced more complex local statistics and structural context, such as ambient occlusion variance [G]. More recently, deep learning approaches like VVGT have integrated multi-view visual features into the classification process .

## Sources
