# Flash3D

Also called: Flash3D

## Overview
Flash3D is a feed-forward network (FFN) method for monocular 3D Gaussian Splatting (3DGS) reconstruction [S1][S2, unofficial]. It generates a complete 3D scene representation from a single input image by estimating depth and directly predicting Gaussian parameters [S1][S2, unofficial]. It differs from sibling methods like GS-LRM, which typically utilize multi-view inputs (2–4 images) and transformer-based feature aggregation, by relying on a single-view depth estimation prior to infer scene geometry [S1][S2, unofficial].

## How it works
**Inputs:** A single RGB image $I$.
**Outputs:** A set of 3D Gaussians defined by position ($xyz$), scale ($scale$), rotation ($rot$), opacity ($op$), and color ($rgb$) [S1][S2, unofficial].

**Data Structures:**
The network outputs a tensor of shape $[B, N, H, W, 12]$, where $B$ is batch size, $N$ is number of views (1 for monocular), $H, W$ are spatial dimensions, and the last dimension contains 12 channels: 1 for depth, 3 for RGB, 3 for scale, 4 for rotation (quaternion), and 1 for opacity [G].

**Steps:**
1. **Tokenization:** Concatenate RGB with camera ray information (Plücker coordinates: origin and cross product of origin and direction) [S1][S2, unofficial].
2. **Patchify:** Apply a convolution with kernel size 8 and stride 8 to reduce spatial resolution and increase channel depth to 1024 [G].
3. **Transformer Encoder-Decoder:** Flatten spatial and view dimensions, process through 24 Pre-LN transformer blocks with multi-head attention (16 heads) and an MLP (hidden dim 4096) [G].
4. **Unpatchify:** Apply a transposed convolution with kernel size 8 and stride 8 to restore spatial resolution, outputting 12 channels [G].
5. **Split & Parameterize:** Split the tensor into depth, RGB, scale, rotation, and opacity. Apply activation functions to ensure valid ranges [S1][S2, unofficial].

**Formulas:**
* Depth to position: $xyz = rays\_o + rays\_d \cdot (near \cdot (1 - w) + far \cdot w)$, where $w = \sigma(dist)$ [S1][S2, unofficial].
* Scale: $scale = \text{clamp}(\exp(scale - 2.3), \max=0.3)$ [S1][S2, unofficial].
* Rotation: $rot = rot / \|rot\|$ [S1][S2, unofficial].
* Opacity: $op = \sigma(op - 2.0)$ [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def flash3d_reconstruction(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> list:
    """
    Feed-forward reconstruction workflow for monocular 3DGS.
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

    # 4. Transformer encoder-decoder with self-attention (24 Pre-LN blocks) [G]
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

    return list(zip(xyz, rgb, scale, rot, op))
```

**Pitfalls:**
* **Scale Ambiguity:** Self-supervised or zero-shot pre-trained monocular depth models may suffer from scale and drift errors, requiring additional estimation during training [S3]. Flash3D addresses this by using supervised depth priors [S3].

## Subtopics

### Monocular Depth Estimation (BTS)
An encoder-decoder network that infers dense depth from a single image, supervised to have correct scale [S3]. It is used as the depth prior in Flash3D to resolve the scale ambiguity inherent in monocular reconstruction [S3]. The process is defined as $D_{mono} = \varphi_d(\varphi_e(I))$ [S3]. Pitfall: Self-supervised variants require additional scale and drift estimation [S3].

## Operating characteristics
* Inference runs in a single forward pass [G].
* Quality depends heavily on the accuracy of the monocular depth estimator [S3].

## Background
Flash3D was introduced as part of the broader trend of training feed-forward networks to directly predict 3D Gaussian parameters, supervised by photometric losses such as LPIPS and SSIM [S1][S2, unofficial]. It specifically addresses the challenge of monocular 3DGS reconstruction by leveraging depth estimation [S1][S2, unofficial]. It is related to PixelSplat and MVSplat, which extend the concept to multi-view settings using epipolar transformers and cost volumes [S1][S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
