# Transformer-based Reconstruction
Also called: Feed-forward 3D Gaussian Splatting, Large Reconstruction Models for Gaussians

## Overview
Transformer-based Reconstruction refers to a family of feed-forward neural networks that map 2D image inputs directly to 3D Gaussian Splatting (3DGS) primitives or intermediate 3D representations in a single forward pass, eliminating iterative per-scene optimization . It differs from iterative methods by sub-second inference speed and from implicit NeRF-based Large Reconstruction Models (LRMs) by explicitly outputting Gaussian primitives to avoid fixed-resolution bottlenecks .

## Shared principles
All methods in this family share a common architectural pattern for mapping 2D views to 3D Gaussians [G].

1. **Ray Generation and Plücker Coordinates**: For each pixel in the input views, camera rays are generated from intrinsic and extrinsic parameters . These rays are encoded as Plücker coordinates, defined by the ray origin $o$ and the cross product of the origin and direction $d$ ($P = [o, o \times d]$) .
2. **Tokenization (Patchify)**: Input images are concatenated with Plücker coordinates channel-wise . The resulting feature map is divided into non-overlapping patches (typically $8 \times 8$) and flattened into tokens . No explicit positional embeddings are used, as Plücker coordinates provide spatial distinction .
3. **Transformer Encoding**: Tokens are processed through a sequence of transformer blocks (typically 24 layers, 1024 hidden dimension, 16 attention heads) with Pre-Layer Normalization, Multi-Head Self-Attention, and an MLP (hidden dim 4096) .
4. **Decoding (Unpatchify)**: The transformer output is reshaped and decoded back to spatial resolution using a transposed convolution or linear layer, producing 12 channels per pixel .
5. **Parameterization**: The 12 channels are split into distance (1), RGB (3), scale (3), rotation (4), and opacity (1) . These are parameterized using specific activation functions to ensure valid ranges:
   * **Distance to XYZ**: $xyz = o + d \cdot (near \cdot (1 - w) + far \cdot w)$, where $w = \sigma(t)$ .
   * **Scale**: $\mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\}$ .
   * **Rotation**: $\mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2}$ .
   * **Opacity**: $\mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0)$ .

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def transformer_reconstruction(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> dict:
    """
    Feed-forward reconstruction workflow for 3DGS.
    images: [B, N, H, W, 3]
    rays_o: [B, N, H, W, 3]
    rays_d: [B, N, H, W, 3]
    """
    # 1. Tokenize: concatenate RGB with Plücker coordinates (origin, cross(origin, dir))
    cross = torch.cross(rays_o, rays_d, dim=-1)
    x = torch.cat([images, rays_o, cross], dim=-1)  # [B, N, H, W, 9]

    # 2. Patchify: conv kernel=8, stride=8 -> [B, N, H/8, W/8, 1024]
    B, N, H, W, _ = x.shape
    x = F.conv2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 9, H, W),
                 weight=torch.nn.Parameter(torch.randn(1024, 9, 8, 8)), bias=None, stride=8)
    x = x.reshape(B, N, 1024, H // 8, W // 8)
    x = x.permute(0, 1, 3, 4, 2)

    # 3. Flatten spatial and view dims -> [B, N*H/8*W/8, 1024]
    H8, W8 = x.shape[2], x.shape[3]
    x = x.reshape(B, -1, 1024)

    # 4. Transformer encoding (24 Pre-LN blocks, MHA 16 heads, MLP 4096) 
    mha = torch.nn.MultiheadAttention(1024, 16)
    mlp1 = torch.nn.Linear(1024, 4096)
    mlp2 = torch.nn.Linear(4096, 1024)
    for _ in range(24):
        x_norm = F.layer_norm(x, x.shape[-1:])
        attn_out, _ = mha(x_norm, x_norm, x_norm)
        x = x + attn_out
        x_mlp = F.layer_norm(x, x.shape[-1:])
        x = x + mlp2(F.gelu(mlp1(x_mlp)))

    # 5. Reshape back -> [B, N, H/8, W/8, 1024]
    x = x.reshape(B, N, H8, W8, 1024)

    # 6. Unpatchify: transposed conv kernel=8, stride=8 -> [B, N, H, W, 12]
    x = F.conv_transpose2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 1024, H8, W8),
                           weight=torch.nn.Parameter(torch.randn(12, 1024, 8, 8)), bias=None, stride=8)
    x = x.reshape(B, N, 12, H, W)
    x = x.permute(0, 1, 3, 4, 2)

    # 7. Split and parameterize Gaussian attributes
    dist, rgb, scale, rot, op = torch.split(x, [1, 3, 3, 4, 1], dim=-1)
    w = torch.sigmoid(dist)
    xyz = rays_o + rays_d * (near * (1 - w) + far * w)
    scale = torch.clamp(torch.exp(scale - 2.3), max=0.3)
    rot = rot / torch.norm(rot, dim=-1, keepdim=True)
    op = torch.sigmoid(op - 2.0)

    return {"xyz": xyz, "rgb": rgb, "scale": scale, "rotation": rot, "opacity": op}
```

## Subtopics

### [Flash3D](1481-flash3d.md)
Monocular feed-forward method estimating depth from a single image and predicting Gaussian parameters. Sets apart by relying on single-view depth priors instead of multi-view aggregation. Choose when only a single reference image is available.

### [GS-LRM](1483-gs-lrm.md)
Scalable feed-forward model predicting 3DGS primitives from 2–4 posed images in ~0.23s. Sets apart by explicitly outputting Gaussian primitives rather than NeRF/triplane features, handling scale variations better. Choose when high-fidelity multi-view synthesis is required with sub-second latency.

### [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md)
Foundational feed-forward network mapping images to a triplane neural representation. Sets apart by serving as the basis for Gaussian variants but outputting implicit features. Choose when training on large-scale datasets like Objaverse and rendering via a separate differentiable renderer is acceptable.

### [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md)
Uses an epipolar transformer to generalize features between two views. Sets apart by constraining feature aggregation via epipolar geometry rather than global backprojection. Choose when geometric consistency between exactly two views is critical.

### [3D Gaussian Splatting with Transformer-based Parameterization](6072-3d-gaussian-splatting-with-transformer-based-parameterizatio.md)
Foundational approach tokenizing image and camera data for transformer processing and Gaussian decoding. Sets apart as the architectural baseline for variants like VolSplat. Choose when a modular, extensible transformer pipeline for 2–4 input views is needed.

### [Reconstruction-based Generation](11811-reconstruction-based-generation.md)
Two-stage approach synthesizing multi-view images via diffusion before reconstructing 3D Gaussians. Sets apart by inheriting cross-view inconsistency issues but simplifying system engineering. Choose when text-to-3D or single-image-to-3D generation is required.

## Background
The family originates from the need to accelerate 3D reconstruction by removing iterative optimization . The Large Reconstruction Model (LRM) introduced feed-forward triplane prediction trained on Objaverse . GS-LRM extended this by predicting explicit 3DGS primitives, enabling differentiable rendering without resolution bottlenecks . Flash3D adapted this for monocular inputs using depth priors . Epipolar 3DGS introduced geometric constraints for two-view inputs . Reconstruction-based Generation combined diffusion synthesis with Gaussian reconstruction .

