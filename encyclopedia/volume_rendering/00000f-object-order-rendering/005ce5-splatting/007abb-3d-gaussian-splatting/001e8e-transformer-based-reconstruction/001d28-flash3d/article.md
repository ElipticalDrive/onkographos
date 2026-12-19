# Flash3D

Also called: Flash3D
## Overview
Flash3D is a feed-forward network (FFN) method for monocular reconstruction that generates 3D Gaussian Splatting (3DGS) scenes by estimating depth from a single view [S1][S2, unofficial]. It differs from sibling methods like PixelSplat and MVSplat, which utilize epipolar transformers or multi-view cost volumes to generalize features across multiple views, by relying solely on a single image input [S1][S2, unofficial]. It builds on [Transformer-based Reconstruction](1794-transformer-based-reconstruction.md) [G].
## How it works
Flash3D employs a unified encoder-decoder architecture that maps 2D image features to 3D Gaussian attributes without iterative optimization [G].

**Inputs and Outputs:**
*   **Input:** A single RGB image $I$ of resolution $H \times W$ [G].
*   **Output:** A set of 3D Gaussians defined by position ($xyz$), color ($rgb$), scale, rotation (quaternion), and opacity [G].

**Data Structures and Layout:**
The input tensor is formed by concatenating the RGB image with Plücker coordinates derived from the camera ray [G]. For a pixel at $(u,v)$, the ray origin $o$ and direction $d$ are computed [G]. The Plücker coordinates are $P = [o, o \times d]$ [G]. The input tensor per view is:
$$ X_{in} = [I, P] \in \mathbb{R}^{H \times W \times 9} $$
No positional embeddings are used, as the Plücker coordinates naturally encode spatial and viewing information [G].

**Numbered Steps:**
1.  **Tokenization:** Concatenate the RGB image with the Plücker coordinates (origin and cross product of origin and direction) to form the input tensor $X_{in}$ [G].
2.  **Patchification:** Reduce spatial dimensions by a factor of $p=8$ using a convolution with kernel size 8 and stride 8 [G]. The output is $X_{patch} \in \mathbb{R}^{B, N, H/8, W/8, 1024}$, where $d=1024$ is the token dimension [G].
3.  **Transformer Encoding:** Flatten spatial and view dimensions into a sequence of length $L = N \cdot (H/8) \cdot (W/8)$ [G]. Process with a Transformer encoder consisting of 24 layers, 16 attention heads, and an MLP with hidden dimension 4096 and GeLU activation [G]. The architecture uses Pre-Layer Normalization (Pre-LN) and no bias terms in Linear or LayerNorm layers [G].
4.  **Unpatchification:** Upsample the output tokens back to full resolution using a transposed convolution with kernel size 8 and stride 8, producing $X_{out} \in \mathbb{R}^{B, N, H, W, 12}$ [G].
5.  **Decoding:** Split the 12 channels into Gaussian attributes: 1 channel for distance/depth ($t$), 3 for RGB color, 3 for scale, 4 for rotation (quaternion), and 1 for opacity [G].
6.  **Parameterization:** Transform raw outputs to valid physical ranges [G]:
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

def flash3d_reconstruction(images: torch.Tensor, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float) -> dict:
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

**Parameters and Typical Values:**
*   Patch size $p$: 8 [G]
*   Token dimension $d$: 1024 [G]
*   Transformer layers: 24 [G]
*   Attention heads: 16 [G]
*   MLP hidden dimension: 4096 [G]
*   Scale clamp max: 0.3 [G]
*   Opacity bias: -2.0 [G]
*   Scale bias: -2.3 [G]

**Edge Cases and Pitfalls:**
*   **Depth Bounds:** The parameterization relies on $near$ and $far$ bounds [G].
*   **Scale Ambiguity:** As a monocular method, it may struggle with scale ambiguity without proper supervision or priors [S3].
*   **Unbounded Scenes:** Standard NeRF parameterizations may fail on unbounded scenes; Flash3D's depth estimation approach aims to address this [S3].

## Subtopics

### Monocular Depth Estimation (BTS)
An encoder-decoder network that infers dense depth from a single image, supervised to have correct scale [S3]. The process is defined as $D_{mono} = \varphi_d(\varphi_e(I))$, where $\varphi_e$ is the encoder, $\varphi_d$ is the decoder, and $I$ is the input image [S3]. A key pitfall is that self-supervised or zero-shot pre-trained models require additional scale and drift estimation during training [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of pixels and transformer layers [G].
*   **Performance:** The feed-forward nature allows for fast inference compared to iterative optimization methods [G].
*   **Memory Complexity:** Dominated by the transformer backbone and intermediate feature maps [G].
*   **Strengths:** Fast inference due to feed-forward architecture; handles monocular input [G].
*   **Limitations:** Potential scale ambiguity in monocular settings; dependent on the quality of the depth estimation prior [G].
*   **When to use:** When single-view reconstruction is required and speed is critical [G].
*   **When not to use:** When multi-view consistency is crucial and multiple views are available [G].

## Background
Flash3D was proposed to address the challenge of directly predicting 3D Gaussian parameters using feed-forward networks (FFNs) [S1][S2, unofficial]. It is supervised by photometric losses such as LPIPS, SSIM, or similar metrics [S1][S2, unofficial]. The method is part of a broader trend of training FFNs to directly predict 3D Gaussian parameters, as shown in Figure 2 of the source [S1][S2, unofficial]. It is cited as reference [57] in [S1] and [58] in [S2, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
