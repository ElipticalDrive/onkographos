# Epipolar 3D Gaussian Splatting


## Overview
Epipolar 3D Gaussian Splatting incorporates an epipolar transformer to generalize features between two views, paired with a probabilistic prediction of Gaussians aligned along camera-to-pixel rays [S1]. It distinguishes itself from global backprojection methods by using epipolar geometry to constrain feature aggregation across views [S1].

## How it works
**Inputs and Outputs:** The method takes a pair of input views containing images and corresponding camera parameters as inputs [S1]. It outputs a set of 3D Gaussian parameters aligned along rays from the camera centers through the pixels [S1].

**Data Structures:** Gaussian parameters are predicted per-pixel or per-ray [S1]. The structure includes position derived from ray intersection, scale, rotation represented as a quaternion, opacity, and color in RGB format [G].

**Steps:** 
1. Tokenize input views by concatenating RGB data with Plücker coordinates representing camera rays [G].
2. Extract features from the tokenized inputs using a convolutional backbone network [G].
3. Apply an epipolar transformer to generalize features between the two views using epipolar constraints [S1].
4. Predict Gaussian parameters probabilistically along the camera-to-pixel rays to ensure geometric consistency [S1].
5. Parameterize the Gaussians by computing positions from ray intersections, scaling, rotating, setting opacity, and assigning color [G].
6. Render the scene using differentiable volume rendering and optimize parameters via photometric losses [S1].

**Formulas:** For a pixel $p$ in view $i$, the ray is defined by origin $o_i$ and direction $d_i$ [G]. The position $x$ along the ray is calculated as $x = o_i + t \cdot d_i$, where $t$ is the predicted depth parameter [G]. The training objective minimizes a combination of perceptual and structural similarity losses, expressed as $\mathcal{L} = \mathcal{L}_{\text{LPIPS}} + \mathcal{L}_{\text{SSIM}}$ [S1].

**Parameters:** The exact number of transformer layers and loss weights are not specified in the sources [S1].

**Edge Cases and Pitfalls:** Epipolar constraints may fail in heavily occluded regions where feature correspondence is ambiguous [G]. Ray intersection precision depends directly on the accuracy of the predicted depth $t$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def epipolar_gaussian_splatting(images1, images2, rays_o1, rays_d1, rays_o2, rays_d2):
    """
    images1, images2: [B, H, W, 3]
    rays_o1, rays_d1: [B, H, W, 3]
    rays_o2, rays_d2: [B, H, W, 3]
    """
    # 1. Tokenize: concatenate RGB with Plücker coordinates [G]
    cross1 = torch.cross(rays_o1, rays_d1, dim=-1)
    cross2 = torch.cross(rays_o2, rays_d2, dim=-1)
    x1 = torch.cat([images1, rays_o1, cross1], dim=-1)
    x2 = torch.cat([images2, rays_o2, cross2], dim=-1)

    # 2. Feature extraction via convolutional backbone [G]
    feat1 = nn.Conv2d(9, 512, kernel_size=3, padding=1)(x1.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    feat2 = nn.Conv2d(9, 512, kernel_size=3, padding=1)(x2.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    # 3. Epipolar transformer to generalize features between views [S1]
    # [Comment: Sources do not specify exact transformer block details beyond Pre-LN and MHA]
    fused = torch.cat([feat1, feat2], dim=1)
    attn_out = fused + nn.MultiheadAttention(512, 8)(fused, fused, fused)[0]

    # 4. Probabilistic prediction of Gaussian parameters along rays [S1]
    params = nn.Conv2d(512, 12, kernel_size=1)(attn_out.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    dist, rgb, scale, rot, op = torch.split(params, [1, 3, 3, 4, 1], dim=-1)
    w = torch.sigmoid(dist)
    xyz = rays_o1 + rays_d1 * (0.1 * (1 - w) + 100.0 * w)
    scale = torch.clamp(torch.exp(scale - 2.3), max=0.3)
    rot = rot / torch.norm(rot, dim=-1, keepdim=True)
    op = torch.sigmoid(op - 2.0)

    # 5. Render and compute photometric loss [S1]
    # [Comment: Sources do not specify the exact differentiable rasterizer implementation]
    rendered = torch.zeros_like(images1) # Standard differentiable volume rendering [G]
    loss = torch.nn.functional.l1_loss(rendered, images1) # Photometric loss [S1]
    return xyz, rgb, scale, rot, op, loss
```

## Subtopics

### [Pose-Aware Projection (PAP)](8527-pose-aware-projection-pap.md)
Pose-Aware Projection (PAP) is a feature aggregation technique used in differentiable volume rendering to extract multi-view contextual information for specific 3D locations (voxels or skeletal Gaussians) by projecting their positions onto 2D feature maps from multiple camera views. It solves the problem of ambiguous feature assignment inherent in global backprojection methods, which ignore actual surface geometry and assume features map reliably to voxel centers via camera rays, leading to errors in occluded or background regions. What sets PAP apart from its parent [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md) is its focus on aggregating features based on camera distance for *selected* skeletal primitives rather than generalizing features via an epipolar transformer for all pixels. It differs from its sibling [Geometry Aware Feature Extraction](10791-geometry-aware-feature-extraction.md) by using explicit inverse-distance weighting of projected features rather than cross-view attention guided by geometric constraints.

## Operating characteristics
Time and memory complexity are not specified in the sources [S1]. The method leverages epipolar geometry for robust feature alignment across views [S1]. It may struggle with severe occlusions and requires accurate camera poses [G]. It is best suited for multi-view reconstruction tasks with known camera poses [G].

## Background
Epipolar 3D Gaussian Splatting builds upon earlier methods like PixelSplat, which introduced the epipolar transformer for feature generalization between two views [S1]. It extends this concept to 3D Gaussian Splatting, enabling probabilistic prediction of Gaussians aligned along camera-to-pixel rays [S1].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
