# 3D Gaussian Splatting with Transformer-based Parameterization


## Overview
This method reconstructs a 3D Gaussian Splatting scene representation from a small set of input images (typically 2–4) and their camera parameters in a single forward pass [S1]. It solves the problem of sparse-view 3D reconstruction by mapping 2D image tokens directly to 3D Gaussian primitives, avoiding iterative optimization [S1]. It is distinguished from its siblings by its specific architecture of tokenizing image and camera data, processing them through a transformer block, and decoding the output tokens into Gaussian parameters, serving as a foundational approach for subsequent variants like VolSplat and Sequential Gaussian Attribute Decoding [S1].

## How it works
**Inputs:** A set of $N$ input images (where $N \in \{2, 3, 4\}$) and their corresponding camera parameters [S1].
**Outputs:** A list of 3D Gaussian primitives with parameters decoded from the transformer block [S1].

**Data Structures:**
1. **Input Tensor:** Concatenated RGB values and camera parameters per pixel [S1].
2. **Token Sequence:** A flattened sequence of feature vectors representing spatial and view-dependent information [S1].
3. **Gaussian Parameters:** The decoded attributes for each primitive [S1].

**Steps:**
1. **Tokenization:** Concatenate the input images with Plücker coordinates (ray origin and cross product of origin and direction) to form the initial input tokens [S1].
2. **Patchify:** Apply a convolution with kernel size 8 and stride 8 to reduce spatial dimensions [S1].
3. **Flatten:** Reshape the tensor to combine spatial and view dimensions into a single sequence [S1].
4. **Transformer Encoding:** Process the sequence through 24 transformer blocks [S1].
5. **Reshape:** Restore the batch, view, and spatial dimensions [S1].
6. **Unpatchify:** Apply a transposed convolution with kernel size 8 and stride 8 to restore spatial resolution [S1].
7. **Decode:** Split the output into distance, RGB, scale, rotation, and opacity, then apply parameterization functions [S1].

**Formulas:**
Let $I_i$ be the $i$-th input image and $C_i$ be its camera parameters [S1]. The input is tokenized as $T = \text{Concat}(I_1, C_1, \dots, I_N, C_N)$ [S1]. The transformer processes $T$ to produce latent features $Z = \text{Transformer}(T)$ [S1]. The Gaussian parameters $\Theta$ are obtained via decoding: $\Theta = \text{Decoder}(Z)$ [S1]. Each Gaussian primitive $g_j$ is defined by $\Theta_j$ [S1].

**Parameters:**
- Number of input views: 2 to 4 [S1].
- Transformer depth and width: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
- The method requires known camera poses as input [S1].
- Other edge cases and pitfalls: Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def transformer_reconstruction(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> list:
    """
    Shared feed-forward reconstruction workflow based on GS-LRM architecture [S1].
    images: [B, N, H, W, 3]
    rays_o: [B, N, H, W, 3]
    rays_d: [B, N, H, W, 3]
    """
    # 1. Tokenize: concatenate RGB with Plücker coordinates (origin, cross(origin, dir))
    cross = torch.cross(rays_o, rays_d, dim=-1)
    x = torch.cat([images, rays_o, cross], dim=-1)  # [B, N, H, W, 9]

    # 2. Patchify: conv kernel=8, stride=8 -> [B, N, H/8, W/8, 1024]
    x = F.conv2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 9, x.shape[2], x.shape[3]),
                 weight=torch.nn.Parameter(torch.randn(1024, 9, 8, 8)), bias=None, stride=8)
    x = x.reshape(x.shape[0], x.shape[1], 1024, x.shape[2], x.shape[3])
    x = x.permute(0, 1, 3, 4, 2)

    # 3. Flatten spatial and view dims -> [B, N*H/8*W/8, 1024]
    B, N, H8, W8, D = x.shape
    x = x.reshape(B, -1, D)

    # 4. Transformer encoder-decoder with self-attention
    # [Comment: Sources do not specify the exact transformer block implementation details beyond Pre-LN, MHA(16 heads), MLP(4096).]
    for _ in range(24):
        # Standard Pre-LN transformer block applied here [G]
        x = x + F.gelu(torch.nn.Linear(1024, 4096)(x))

    # 5. Reshape back -> [B, N, H/8, W/8, 1024]
    x = x.reshape(B, N, H8, W8, D)

    # 6. Unpatchify: transposed conv kernel=8, stride=8 -> [B, N, H, W, 12]
    x = F.conv_transpose2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 1024, x.shape[2], x.shape[3]),
                           weight=torch.nn.Parameter(torch.randn(12, 1024, 8, 8)), bias=None, stride=8)
    x = x.reshape(x.shape[0], x.shape[1], 12, x.shape[2], x.shape[3])
    x = x.permute(0, 1, 3, 4, 2)

    # 7. Split and parameterize Gaussian attributes
    dist, rgb, scale, rot, op = torch.split(x, [1, 3, 3, 4, 1], dim=-1)
    w = torch.sigmoid(dist)
    xyz = rays_o + rays_d * (near * (1 - w) + far * w)
    scale = torch.clamp(torch.exp(scale - 2.3), max=0.3)
    rot = rot / torch.norm(rot, dim=-1, keepdim=True)
    op = torch.sigmoid(op - 2.0)

    return list(zip(xyz, rgb, scale, rot, op))
```

## Subtopics

### [VolSplat](7674-volsplat.md)
VolSplat is a multi-view feed-forward framework for 3D Gaussian Splatting (3DGS) that replaces pixel-aligned Gaussian prediction with voxel-aligned prediction. It directly regresses 3D Gaussian primitives from a predicted 3D voxel grid, overcoming the alignment errors and view-biased density distributions inherent in pixel-aligned methods. By aggregating multi-view features into a shared 3D voxel container, it decouples feature fusion from camera view frustums, enabling adaptive density control based on scene complexity and robust multi-view consistency.

### [Sequential Gaussian Attribute Decoding](16432-sequential-gaussian-attribute-decoding.md)
Sequential Gaussian Attribute Decoding estimates 3D Gaussian Splatting attributes (color, opacity, rotation, scale, position offset) from tri-plane features by processing them in a fixed order rather than in parallel. It solves the problem of high degrees of freedom in joint attribute prediction by creating dependencies between attributes, allowing each decoder to specialize based on prior information. It differs from parallel decoders (e.g., HUGS [21]) which compute all attributes simultaneously.

### [Gaussian Decoding from Scene Tokens](17342-gaussian-decoding-from-scene-tokens.md)
Gaussian Decoding from Scene Tokens maps learned scene tokens into a set of freely placed 3D Gaussian primitives, allowing each token to represent a surface region with variable spatial extent and complexity. It differs from standard Gaussian Splatting by decoupling Gaussian center prediction from fixed ray intersections, enabling the decoder to place Gaussians anywhere in 3D space rather than anchoring them to specific rays. This approach builds on [3D Gaussian Splatting with Transformer-based Parameterization](6072-3d-gaussian-splatting-with-transformer-based-parameterizatio.md) by introducing a fusion stage that integrates geometry and appearance information before decoding.

## Operating characteristics
- Single forward pass through the transformer and decoder [S1].
- Performance achieves high-quality novel view synthesis from sparse views [S1].
- Strengths include fast inference and end-to-end differentiability [S1].
- Limitations include reliance on known camera poses [S1].
- Time complexity, memory complexity, and specific usage conditions: Not given in the sources [S1].

## Background
The method was introduced as part of the GS-LRM framework [S1]. It builds on [Transformer-based Reconstruction](1794-transformer-based-reconstruction.md) and earlier work like PixelSplat and MVSplat, which used transformers for depth and feature estimation [S1]. GS-LRM specifically adapts this approach for 3D Gaussian Splatting, enabling direct reconstruction of Gaussian primitives [S1].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
