# Epipolar 3D Gaussian Splatting


## Overview
Epipolar 3D Gaussian Splatting is a transformer-based reconstruction method that incorporates an epipolar transformer to generalize features between two views, paired with a probabilistic prediction of Gaussians aligned along camera-to-pixel rays [S1]. It solves the problem of establishing geometric correspondence between views for Gaussian parameter estimation without iterative optimization [G]. What sets it apart from its siblings [Flash3D](1481-flash3d.md) and [GS-LRM](6072-gs-lrm.md) is its specific use of epipolar constraints to aggregate features between pairs of views, rather than processing all views globally or using monocular feed-forward networks [S1].

## How it works
**Inputs and Outputs:**
* **Input:** $N$ images $I_i$ and their corresponding camera parameters [G]. For each pixel, ray origins $o$ and directions $d$ are computed [G].
* **Output:** A set of 3D Gaussian attributes (position, color, scale, rotation, opacity) aligned along the rays defined by the pixel coordinates in the input views [S1].

**Data Structures:**
* Input tensor per view concatenates RGB and Plücker coordinates: $X_{in} = [I_i, P_i] \in \mathbb{R}^{H \times W \times 9}$, where $P = [o, o \times d]$ [G]. No positional embeddings are used [G].
* Patched tokens reduce spatial dimensions by factor $p=8$: $X_{patch} \in \mathbb{R}^{B, N, H/p, W/p, d}$ with token dimension $d=1024$ [G].
* Output tensor produces 12 channels per pixel: $X_{out} \in \mathbb{R}^{B, N, H, W, 12}$ [G].

**Method Steps:**
1. **Tokenization:** Concatenate RGB image with Plücker coordinates $P=[o, o \times d]$ to form $X_{in}$ [G].
2. **Patchification:** Apply a convolution or linear projection with kernel/stride $p=8$ to downsample spatial dimensions, yielding $X_{patch}$ [G].
3. **Transformer Encoding:** Flatten tokens to sequence length $L = N \cdot (H/p) \cdot (W/p)$ and process through a Transformer encoder [G].
4. **Unpatchification:** Upsample tokens back to full resolution using a transposed convolution or linear projection to produce $X_{out}$ [G].
5. **Attribute Decoding:** Split $X_{out}$ into 12 channels: 1 distance/depth, 3 RGB color, 3 scale, 4 rotation (quaternion), 1 opacity [G].
6. **Parameterization:** Transform raw outputs to valid physical ranges using the formulas below [G].

**Formulas:**
Raw outputs $\mathbf{G}$ are mapped to final attributes [G]:
$$ w = \sigma(t) $$
$$ \mathrm{xyz} = o + d \cdot (near \cdot (1 - w) + far \cdot w) $$
$$ \mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\} $$
$$ \mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2} $$
$$ \mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0) $$
where $\sigma$ is the sigmoid function, and $near$/$far$ are depth bounds [G].

**Parameters:**
* Transformer: 24 layers, hidden dimension $d=1024$, 16 attention heads, MLP hidden dimension 4096 with GeLU activation, Pre-Layer Normalization, no bias terms [G].
* Loss Functions: LPIPS, SSIM [S1].
* Patch size: $p=8$ [G].

**Edge Cases and Pitfalls:**
* Precision: Clamping scale to a maximum of 0.3 prevents degenerate splats [G].
* Boundaries: Depth interpolation uses $near$/$far$ bounds to keep Gaussians within the valid viewing frustum [G].
* Degenerate input: Zero direction components or parallel rays are handled by standard Plücker coordinate computation, which remains well-defined [G].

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

### [Pose-Aware Projection (PAP)](8527-pose-aware-projection-pap.md)
Pose-Aware Projection (PAP) is a feature aggregation technique used in differentiable volume rendering to extract multi-view contextual information for specific 3D locations (voxels or skeletal Gaussians) by projecting their positions onto 2D feature maps from multiple camera views. It solves the problem of ambiguous feature assignment inherent in global backprojection methods, which ignore actual surface geometry and assume features map reliably to voxel centers via camera rays, leading to errors in occluded or background regions. What sets PAP apart from its parent [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md) is its focus on aggregating features based on camera distance for *selected* skeletal primitives rather than generalizing features via an epipolar transformer for all pixels. It differs from its sibling [Geometry Aware Feature Extraction](10791-geometry-aware-feature-extraction.md) by using explicit inverse-distance weighting of projected features rather than cross-view attention guided by geometric constraints.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
* **Strengths:** Effectively generalizes features between views using epipolar constraints [S1].
* **Limitations:** Not given in the sources.

**When to Use:**
Use when reconstructing 3D Gaussian scenes from multiple views, leveraging epipolar geometry for feature aggregation [S1].

## Background
**Origin:**
The method is associated with the PixelSplat approach, which incorporates an epipolar transformer for feature generalization between two views [S1].

**History and Development:**
Epipolar 3D Gaussian Splatting builds upon earlier work in multi-view stereo and Gaussian splatting [G]. It is distinct from MVSplat, which combines multi-view feature extraction through transformers and cost volumes processed by a U-Net [S1]. It also differs from GS-LRM, which tokenizes two to four images and processes them through a transformer block [S1].

**Where it is Used:**
Used in differentiable volume rendering for 3D Gaussian Splatting reconstruction from multiple views [S1].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
