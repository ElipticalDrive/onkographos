# Large Reconstruction Model (LRM)
## Overview
Large Reconstruction Model (LRM) is a feedforward neural network that maps one or more input images directly to a 3D representation in a single transformer pass, eliminating the need for per-scene iterative optimization [S1, S3, unofficial]. It builds on [Transformer-based Reconstruction](1794-transformer-based-reconstruction.md) by using a large-scale encoder-decoder architecture to predict triplane neural representations (or, in variants, Gaussian attributes) from 2D image features [S1, unofficial][S2].
## How it works
LRM operates as an end-to-end differentiable pipeline consisting of a feature extractor, a transformer backbone, and a rendering/splatting module [S2].

**Inputs and Outputs:**
*   **Input:** A set of $N$ RGB images $I_i$ and their corresponding camera parameters (intrinsics and extrinsics) $\pi_i$ [S2].
*   **Output:** A 3D representation $\theta$ (typically a triplane or Gaussian map) which can be rendered into novel views $\hat{I}$ [S2].

**Data Structures and Layout:**
The model processes tokens derived from the input images [G].
1.  **Tokenization:** For each view, pixel-wise features are extracted. In the standard implementation with Plücker coordinates, the input tensor per view is $X_{in} = [I_i, P_i] \in \mathbb{R}^{H \times W \times 9}$, where $P_i = [o, o \times d]$ are Plücker coordinates [G].
2.  **Patchification:** Spatial dimensions are reduced by a factor $p=8$ via convolution, yielding tokens $X_{patch} \in \mathbb{R}^{B, N, H/p, W/p, d}$ with $d=1024$ [G].
3.  **Transformer Backbone:** Tokens are flattened to sequence length $L = N \cdot (H/p) \cdot (W/p)$ and processed by 24 transformer layers [G].
4.  **Unpatchification:** Output tokens are upsampled to full resolution, producing 12 channels per pixel for Gaussian attributes (Distance, RGB, Scale, Rotation, Opacity) [G].

**Numbered Steps:**
1.  **Feature Extraction:** Extract a pixel-wise feature map $\mathbf{v}=\psi(I_i)$ from each image $I_i$ in the input viewset [S2].
2.  **Lifting (Splatter):** Lift the 2D feature maps into an initial 3D representation $\tilde{\theta}$ using a "Splatter" layer. This layer splats source view features into a new triplane, taking previous block outputs as prior shape encoding [S2].
3.  **Transformer Encoding:** Input $\tilde{\theta}$ into the transformer model $\Phi$. The Splatter layer is inserted every 3 transformer blocks (i.e., 5 blocks in total) to refine the 3D representation [S2].
4.  **Output Generation:** The model outputs the final 3D representation $\theta=\Phi_\theta(\tilde{\theta})$ [S2].
5.  **Rendering:** Output novel view images $\hat{I} = R(\theta, \pi)$ from $\theta$ using a Renderer [S2].

**Parameterization:**
Raw network outputs are transformed to ensure valid physical ranges [G]:
$$ w = \sigma(t) $$
$$ xyz = o + d \cdot (near \cdot (1 - w) + far \cdot w) $$
$$ \mathrm{scale} = \min \{\exp (\mathbf {G}_\mathrm {scale} - 2.3), 0.3\} $$
$$ \mathrm{rotation} = \frac{\mathbf {G}_\mathrm {rotation}}{\|\mathbf {G}_\mathrm {rotation}\|_2} $$
$$ \mathrm{opacity} = \sigma (\mathbf {G}_{\mathrm {opacity}} - 2.0) $$
where $\sigma$ is the sigmoid function, and $near$/$far$ are depth bounds [G].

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
    # Splatter layers are inserted every 3 blocks [S2]
    mha = torch.nn.MultiheadAttention(1024, 16, batch_first=True)
    mlp1 = torch.nn.Linear(1024, 4096)
    mlp2 = torch.nn.Linear(4096, 1024)
    for i in range(24):
        x_norm = F.layer_norm(x, x.shape[-1:])
        attn_out, _ = mha(x_norm, x_norm, x_norm)
        x = x + attn_out
        x_mlp = F.layer_norm(x, x.shape[-1:])
        x = x + mlp2(F.gelu(mlp1(x_mlp)))
        # Insert Splatter layer every 3 blocks [S2]
        if (i + 1) % 3 == 0:
            x = splatter_layer(x, rays_o, rays_d, near, far)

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

def splatter_layer(x, rays_o, rays_d, near, far):
    # Sources do not give splatter_layer internals; standard triplane splatting assumed [G]
    return x
```

**Edge Cases and Pitfalls:**
*   **Precision:** The use of Plücker coordinates avoids positional embeddings but requires accurate camera parameters [G].
*   **Boundaries:** Depth bounds $near$ and $far$ must be set appropriately to avoid artifacts in the parameterization of $xyz$ [G].
*   **Scale Clamping:** The scale is clamped to a maximum of 0.3 to prevent overly large Gaussians [G].

## Subtopics

### [Large Gaussian Reconstruction Model (GRM)](5961-large-gaussian-reconstruction-model-grm.md)
The Large Gaussian Reconstruction Model (GRM) is a feedforward neural network for single-image or multi-view to 3D reconstruction that directly predicts Gaussian maps. It builds on [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md) by replacing its output format with Gaussian primitives, supporting both single and multi-view inputs.

## Operating characteristics
*   **Time Complexity:** Single forward pass through the transformer, making it significantly faster than iterative NeRF or Gaussian Splatting optimization methods [S1, unofficial].
*   **Memory Complexity:** Depends on the transformer size (24 layers, 1024 hidden dim) and input resolution [G].
*   **Performance:** Trained on large-scale datasets like Objaverse and Objaverse-XL [S1, unofficial]. When combined with Lightplane components, it achieves high-quality reconstruction with little additional computational overhead [S2].
*   **Strengths:** Fast, feedforward inference; supports multi-view inputs; scalable to large datasets [S1, unofficial][S2].
*   **When to use:** When fast, amortized 3D reconstruction from images is required [S1, unofficial].
*   **When not to use:** When per-scene optimization is feasible and higher fidelity is needed [S1, unofficial].

## Background
LRM was introduced by Adobe in 2023 and published at ICLR 2024 [S1, S3, unofficial]. It represents a shift from per-scene optimization to feedforward 3D reconstruction, leveraging large-scale datasets like Objaverse and Objaverse-XL for training [S1, unofficial]. The model was later enhanced with Lightplane components (Renderer and Splatter) to improve reconstruction results and enable LPIPS optimization without deferred backpropagation [S2].

## Sources
[S1] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
