# Transformer-based Reconstruction

Also called: Feed-forward 3D Gaussian Splatting, Large Reconstruction Model (LRM) for Gaussians

## Overview
Transformer-based Reconstruction refers to a family of feed-forward neural network methods that map 2D image observations directly to 3D Gaussian Splatting (3DGS) primitives, eliminating the iterative per-scene optimization required by traditional 3DGS [G]. It differs from iterative splatting methods by using a transformer encoder-decoder architecture to predict Gaussian attributes (position, color, scale, rotation, opacity) in a single forward pass, enabling real-time reconstruction from sparse or single views [G].

## Shared principles
All methods in this family share a common data flow and parameterization strategy to convert 2D image features into valid 3D Gaussian primitives [G].

**Input Representation:**
The input consists of $N$ RGB images $I_i$ and their corresponding camera parameters (intrinsics and extrinsics) $\pi_i$ [G]. For each pixel $(u,v)$, ray origins $o$ and directions $d$ are computed from the camera parameters [G]. To provide spatial context without positional embeddings, the RGB image is concatenated with Plücker coordinates $P_i = [o, o \times d]$ [G]. The input tensor per view is:
$$ X_{in} = [I_i, P_i] \in \mathbb{R}^{H \times W \times 9} $$
Plücker coordinates naturally encode spatial and viewing information, allowing the model to generalize across different viewpoints [G].

**Patchification and Tokenization:**
Spatial dimensions are reduced by a factor of $p=8$ using a convolution with kernel size 8 and stride 8 (or an equivalent linear projection) [G]. This produces patch tokens $X_{patch} \in \mathbb{R}^{B, N, H/p, W/p, d}$ with token dimension $d=1024$ [G]. The batch, view, and spatial dimensions are flattened into a single sequence of length $L = N \cdot (H/p) \cdot (W/p)$ [G].

**Transformer Backbone:**
The sequence is processed by a Transformer encoder consisting of 24 layers, 16 attention heads, and an MLP with hidden dimension 4096 and GeLU activation [G]. The architecture typically uses Pre-Layer Normalization (Pre-LN) and excludes bias terms in Linear or LayerNorm layers to ensure stable training [G]. Self-attention aggregates context from all intra-view and inter-view pixels [G].

**Unpatchification and Decoding:**
Output tokens are upsampled back to full resolution using a transposed convolution with kernel size 8 and stride 8 (or equivalent linear projection), producing $X_{out} \in \mathbb{R}^{B, N, H, W, 12}$ [G]. The 12 channels are split into Gaussian attributes: 1 channel for distance/depth ($t$), 3 for RGB color, 3 for scale, 4 for rotation (quaternion), and 1 for opacity [G].

**Parameterization:**
Raw network outputs $\mathbf{G}$ are transformed to ensure valid physical ranges:
$$ w = \sigma(t) $$
$$ xyz = o + d \cdot (near \cdot (1 - w) + far \cdot w) $$
$$ \mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\} $$
$$ \mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2} $$
$$ \mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0) $$
where $\sigma$ is the sigmoid function, and $near$/$far$ are depth bounds [G]. The scale is clamped to a maximum of 0.3 to prevent degenerate, line-shaped Gaussians [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def transformer_reconstruction(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> dict:
    # 1. Tokenize: concatenate RGB with Plücker coordinates (origin, cross(origin, dir))
    cross = torch.cross(rays_o, rays_d, dim=-1)
    x = torch.cat([images, rays_o, cross], dim=-1)  # [B, N, H, W, 9]

    # 2. Patchify: conv kernel=8, stride=8 -> [B, N, H/8, W/8, 1024]
    B, N, H, W, _ = x.shape
    patchify_weight = torch.nn.Parameter(torch.randn(1024, 9, 8, 8))
    x = F.conv2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 9, H, W),
                 weight=patchify_weight, bias=None, stride=8)
    x = x.reshape(B, N, 1024, H // 8, W // 8)
    x = x.permute(0, 1, 3, 4, 2)

    # 3. Flatten spatial and view dims -> [B, N*H/8*W/8, 1024]
    H8, W8 = x.shape[2], x.shape[3]
    x = x.reshape(B, -1, 1024)

    # 4. Transformer encoding (24 Pre-LN blocks, MHA 16 heads, MLP 4096)
    # Note: LRM variants insert a Splatter layer every 3 blocks 
    mha = torch.nn.MultiheadAttention(1024, 16, batch_first=True)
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
    unpatchify_weight = torch.nn.Parameter(torch.randn(12, 1024, 8, 8))
    x = F.conv_transpose2d(x.permute(0, 1, 4, 2, 3).reshape(-1, 1024, H8, W8),
                           weight=unpatchify_weight, bias=None, stride=8)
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
A monocular feed-forward method that estimates depth from a single image using Plücker coordinates. It differs from multi-view siblings by relying solely on a single input, making it suitable for single-view reconstruction but prone to scale ambiguity.

### [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md)
A large-scale encoder-decoder architecture that predicts triplane or Gaussian representations from 2D image features. It uses a "Splatter" layer to lift 2D features into 3D space, handling complex scene geometry.

### [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md)
Incorporates an epipolar transformer to generalize features between two views using epipolar constraints. It solves geometric correspondence without iterative optimization, differing from global attention methods by focusing on pairwise view aggregation.

### [GS-LRM](6072-gs-lrm.md)
A feed-forward model that predicts high-quality 3DGS primitives directly from 2–4 sparse images in ~0.23 seconds. It scales with input resolution and uses self-attention to aggregate context, avoiding the fixed-resolution limits of triplane-based LRM variants.

### [Reconstruction-based Generation](11811-reconstruction-based-generation.md)
Decomposes synthesis into multi-view image generation (via diffusion) followed by 3D reconstruction. It leverages diffusion priors for consistency but inherits cross-view artifacts from the generator.

## Background
Transformer-based reconstruction emerged as a solution to the computational bottleneck of iterative 3D Gaussian Splatting optimization [G]. Traditional 3DGS requires per-scene gradient descent to optimize Gaussian parameters, which is slow and impractical for large-scale or real-time applications [G]. Feed-forward models like LRM and Flash3D adapt the success of transformer-based image-to-3D generation (e.g., for NeRFs or meshes) to the Gaussian Splatting representation [G]. The use of Plücker coordinates as spatial embeddings allows these models to generalize across different camera poses without explicit positional encodings [G].

## Sources
