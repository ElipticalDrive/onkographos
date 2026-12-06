# Latent Space Representation
## Overview
Latent Space Representation methods predict 3D Gaussian parameters via a neural network conditioned on input views, bypassing the per-scene optimization loop required by standard 3D Gaussian Splatting [G]. Unlike sibling methods that may rely on dense view-aligned primitives or direct pixel-wise regression, this family focuses on compressing scene information into a structured latent space (tokens or feature maps) to ensure global consistency and efficiency [G]. It sets itself apart by decoupling the feature extraction from the explicit geometry generation, allowing for a fixed budget of Gaussians regardless of input view count [G].
## Shared principles
Builds on [Feed-forward Generalizable Reconstruction](16746-feed-forward-generalizable-reconstruction.md) [G]. The family shares the core mechanism of predicting 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network $f_\theta$ conditioned on input views, bypassing the per-scene optimization loop [G]. Key mathematical components common to the family:
* **Gaussian Parameterization:** $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}^3$, rotation $q \in \mathbb{R}^4$ (quaternion), opacity $\alpha \in [0,1]$, and color $c$ [G].
* **Rendering Equation:** The color $C(p)$ at pixel $p$ is computed via alpha blending:
$$ C(p) = \sum_{i \in N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the set of Gaussians sorted by depth along the ray [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def latent_space_pipeline(images, poses, intrinsics, network):
    # 1. Feature Extraction: Encode input images into feature maps
    features = network.encode_images(images)
    # 2. Cross-View Aggregation: Fuse features from multiple views
    fused_features = network.aggregate_cross_view(features, poses)
    # 3. Parameter Prediction: Decode the fused features into Gaussian attributes
    gaussians = network.decode_gaussians(fused_features)
    # 4. Rendering: Differentiable splatting of the predicted Gaussians
    rendered_views = []
    for i in range(len(images)):
        # Project 3D Gaussians to 2D image plane
        projected = project_to_2d(gaussians, poses[i], intrinsics[i])
        # Sort Gaussians by depth along the ray
        sorted_gaussians = sort_by_depth(projected, poses[i])
        # Accumulate color via alpha blending
        color = torch.zeros_like(images[i])
        running_alpha = torch.ones(len(images[i]), device=images[i].device)
        for j, g in enumerate(sorted_gaussians):
            contrib = g.color * g.opacity * running_alpha
            color += contrib
            running_alpha *= (1 - g.opacity)
        rendered_views.append(color)
    return rendered_views, gaussians

# Not given in the sources for the family level. Standard 3DGS projection step [G].
def project_to_2d(gaussians, pose, K):
    return gaussians

# Not given in the sources for the family level. Standard 3DGS depth sorting step [G].
def sort_by_depth(projected, pose):
    return projected
```

## Subtopics

### [GlobalSplat](16571-globalsplat.md)
Uses a fixed set of global latent tokens to predict a fixed number of Gaussians, ensuring view-invariant budget and global consistency. Choose for large-context settings requiring ultra-low memory [G].

### [CodecSplat](18143-codecsplat.md)
Compresses the intermediate 2D Gaussian-generation feature map into a bitstream. Choose when storage efficiency and compression of irregular primitives are primary concerns [G].

### [latentSplat](18652-latentsplat.md)
Models uncertainty by storing distributions of spherical harmonic coefficients. Choose for high-ambiguity regions and view extrapolation where a single low-variance solution is insufficient [G].

## Background
Originating from the need to scale 3D Gaussian Splatting to generalizable, feed-forward reconstruction, this approach addresses the computational bottleneck of per-scene optimization [G]. It builds on [Feed-forward Generalizable Reconstruction](16746-feed-forward-generalizable-reconstruction.md) by introducing structured latent representations (tokens or compressed features) to manage the complexity of 3D geometry prediction from 2D inputs [G].
## Sources
Not given in the sources.
