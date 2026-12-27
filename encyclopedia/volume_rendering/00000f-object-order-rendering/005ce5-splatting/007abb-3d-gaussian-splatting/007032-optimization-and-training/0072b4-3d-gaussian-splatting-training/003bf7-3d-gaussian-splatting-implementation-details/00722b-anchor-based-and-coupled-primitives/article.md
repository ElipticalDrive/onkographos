# Anchor-based and Coupled Primitives
## Overview
This family replaces standard pixel-aligned or dense point-cloud initialization in 3D Gaussian Splatting with a compact set of anchors that predict or define final Gaussian primitives [Anchor3DGS](21327-anchor3dgs.md)[Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md). By decoupling the Gaussian count from input resolution and view count, these methods reduce memory footprint and enable feed-forward or sparse-view reconstruction [Anchor3DGS](21327-anchor3dgs.md)[Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md). They distinguish themselves from standard 3DGS by introducing hierarchical or statistical dependencies between a small anchor set and a larger primitive set, improving sparse-view generalization and reducing parameter counts [G].
## Shared principles
All methods rely on a fixed budget of $N$ anchors, distinct from the final $M$ primitives ($M \gg N$ or derived from $N$) [G]. The pipeline follows three core steps:
1. **Anchor Initialization:** Anchors are initialized from a sparse point cloud, a geometry backbone prediction, or a fixed grid, avoiding direct per-pixel or dense point allocation [Anchor3DGS](21327-anchor3dgs.md)[SOGS](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md).
2. **Prediction/Decoupling:** A network or statistical model maps anchor features to Gaussian attributes (position, scale, rotation, color, opacity). Mechanisms include predicting residual offsets for coupled primitives [Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md), using second-order statistics (covariance) to augment features [SOGS](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md), or applying cross-anchor attention/occlusion-aware aggregation to refine features [Anchor3DGS](21327-anchor3dgs.md).
3. **Rendering:** The final primitives are rendered via differentiable rasterization. Pipelines typically apply a visibility filter to prune invisible anchors before primitive prediction [Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_covariance_augmentation(anchor_features: np.ndarray, M: int) -> np.ndarray:
    """Augment anchor features using top M eigenvectors of the feature covariance matrix."""
    N, D = anchor_features.shape
    mean_f = np.mean(anchor_features, axis=0)
    centered_f = anchor_features - mean_f
    Sigma = (centered_f.T @ centered_f) / (N - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
    top_M_indices = np.argsort(eigenvalues)[::-1][:M]
    P = eigenvectors[:, top_M_indices]
    projected = anchor_features @ P
    return np.concatenate([anchor_features, projected], axis=1)

def render_gaussians(means_2d: np.ndarray, opacities: np.ndarray, colors: np.ndarray, depths: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Alpha-blend projected 2D Gaussians sorted by depth."""
    sorted_indices = np.argsort(depths)[::-1]
    rendered_color = background.copy()
    accumulated_alpha = 0.0
    for idx in sorted_indices:
        alpha = opacities[idx]
        c = colors[idx]
        rendered_color += c * alpha * (1.0 - accumulated_alpha)
        accumulated_alpha += alpha * (1.0 - accumulated_alpha)
    return np.clip(rendered_color, 0.0, 1.0)
```
## Subtopics

### [SOGS (Second-Order Anchor for Advanced 3D Gaussian Splatting)](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md)
Introduces second-order statistics to augment anchor features, reducing model size while maintaining high-fidelity texture and geometry prediction. Choose when high fidelity is required with reduced feature dimensions [SOGS](13171-sogs-second-order-anchor-for-advanced-3d-gaussian-splatting.md).

### [Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md)
Decomposes primitives into base anchors and derived coupled primitives with residual features, enabling efficient compression and rendering via a custom rasterizer. Choose when memory efficiency and compression are primary goals [Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md).

### [Anchor3DGS](21327-anchor3dgs.md)
A pose-free, feed-forward framework that replaces pixel-aligned paradigms with a compact anchor-based representation, allocating capacity based on scene content rather than data volume. Choose for sparse-view novel view synthesis where pose estimation is unreliable or unavailable [Anchor3DGS](21327-anchor3dgs.md).

## Background
The concept of anchor-based representations in neural rendering originated from the need to scale Gaussian Splatting to large scenes and sparse views [G]. Standard 3DGS scales linearly with scene complexity and view count, leading to memory issues [G]. Anchor-based methods, such as [Anchor3DGS](21327-anchor3dgs.md), were developed to decouple representation size from input resolution. Coupled primitives extend this by introducing hierarchical dependencies to further compress the representation [Coupled Gaussian Primitives Rendering](20018-coupled-gaussian-primitives-rendering.md). These methods are primarily used in novel view synthesis, particularly in scenarios with limited input views or constrained computational resources [G].

