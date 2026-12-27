# MiniPointNet3DGSNetwork


## Overview
MiniPointNet3DGSNetwork is a PointNet-based neural network architecture that reconstructs 3D Gaussian Splatting (3DGS) parameters from raw input splat data [S1, unofficial]. It operates by predicting additive deltas to existing Gaussian parameters via a per-point encoder, global max-pooling, and a decoder [S1, unofficial]. It distinguishes itself from its siblings by providing a lightweight, feed-forward reconstruction mechanism that maps a fixed-size tensor of splat attributes to refined splat attributes, enabling efficient scene representation without iterative per-scene optimization [S1, unofficial].

## How it works
**Inputs and Outputs:**
The network takes a batch of 3D Gaussian splat parameters as input and outputs reconstructed splat parameters [S1, unofficial]. The input is a tensor of shape $(N, 14)$, where $N$ is the number of splats [S1, unofficial]. The output is a tensor of the same shape $(N, 14)$, representing the reconstructed parameters [S1, unofficial].

**Data Structures:**
The splat parameter tensor has a fixed dimension of 14, defined as `SPLAT_DIM = 14` [S1, unofficial]. The layout is:
- Indices 0-2: Mean position $(x, y, z)$ (3 floats) [S1, unofficial]
- Indices 3-5: Spherical Harmonics coefficients for degree 0 ($SH_0$) (3 floats) [S1, unofficial]
- Indices 6-8: Scales $(s_x, s_y, s_z)$ (3 floats) [S1, unofficial]
- Indices 9-12: Quaternion rotation $(q_w, q_x, q_y, q_z)$ (4 floats) [S1, unofficial]
- Index 13: Opacity $\alpha$ (1 float) [S1, unofficial]

**Algorithm Steps:**
1. **Input Preparation:** Concatenate the raw 3D Gaussian splat parameters into a tensor of shape $(N, 14)$ [S1, unofficial]. Let this input be $F_{in}$.
2. **Per-Point Encoding:** Pass $F_{in}$ through a `point_encoder` Multi-Layer Perceptron (MLP) [S1, unofficial]. The encoder consists of linear layers with dimensions $14 \to 64 \to 256 \to 512 \to 1024$ [S1, unofficial]. Layer Normalization and ReLU activations are applied after each linear layer except the last [S1, unofficial]. This produces per-point features $F_{per}$ of shape $(N, 1024)$ [S1, unofficial].
3. **Global Aggregation:** Apply global max-pooling over the $N$ dimension of $F_{per}$ to obtain a global feature vector $F_{global}$ of shape $(1, 1024)$ [S1, unofficial].
4. **Feature Expansion:** Expand $F_{global}$ to match the batch size, resulting in $F_{global\_exp}$ of shape $(N, 1024)$ [S1, unofficial].
5. **Feature Concatenation:** Concatenate $F_{global\_exp}$ and the original input $F_{in}$ along the feature dimension [S1, unofficial]. The source notes state a dimension of 1018, but $1024 + 14 = 1038$ [S1, unofficial]. The implementation uses the mathematically correct dimension of 1038 [G].
6. **Decoding:** Pass the concatenated tensor through a `decoder` MLP [S1, unofficial]. The decoder consists of linear layers with dimensions $1038 \to 512 \to 256 \to 128 \to 14$ [S1, unofficial]. Layer Normalization and ReLU are applied after the first two linear layers, and ReLU is applied after the third linear layer [S1, unofficial]. The final layer produces deltas $\Delta$ of shape $(N, 14)$ [S1, unofficial].
7. **Reconstruction:** Add the predicted deltas to the input parameters with specific scaling and clamping rules for scales [S1, unofficial].

**Formulas:**
The reconstructed parameters $P_{out}$ are calculated as:
$$ P_{out} = P_{in} + \Delta $$
For scales specifically:
$$ S_{out} = S_{in} + 0.01 \cdot \text{clamp}(\Delta_{scales}, -1, 1) $$
Where $\Delta_{scales}$ corresponds to indices 6-8 of the delta tensor [S1, unofficial].

**Parameters:**
- Scale delta multiplier: 0.01 [S1, unofficial]
- Scale delta clamp range: $[-1, 1]$ [S1, unofficial]
- Encoder MLP: $14 \to 64 \to 256 \to 512 \to 1024$ (LayerNorm + ReLU after each linear layer except the last) [S1, unofficial]
- Decoder MLP: $1038 \to 512 \to 256 \to 128 \to 14$ (LayerNorm + ReLU after first two, ReLU after third) [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MiniPointNet3DGSNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 14 -> 64 -> 256 -> 512 -> 1024
        self.point_encoder = nn.Sequential(
            nn.Linear(14, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1024)
        )
        
        # Decoder: 1038 -> 512 -> 256 -> 128 -> 14
        # Note: Source notes list 1018, but 1024+14=1038. Corrected to 1038.
        self.decoder = nn.Sequential(
            nn.Linear(1038, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 14)
        )

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        # flat: (N, 14)
        # 1. Per-point encoding
        x = flat.unsqueeze(0)  # (1, N, 14)
        per_point_features = self.point_encoder(x)  # (1, N, 1024)
        
        # 2. Global max-pooling over N dimension
        global_feat = per_point_features.max(dim=1, keepdim=True)[0]  # (1, 1, 1024)
        
        # 3. Expand to match N
        N = flat.shape[0]
        global_feat_expanded = global_feat.squeeze(0).expand(N, -1)  # (N, 1024)
        
        # 4. Concatenate
        cat_features = torch.cat([global_feat_expanded, flat], dim=-1)  # (N, 1038)
        
        # 5. Decode
        delta = self.decoder(cat_features)  # (N, 14)
        
        # 6. Apply deltas with scaling/clamping for scales
        out = flat.clone()
        out[:, 6:9] = out[:, 6:9] + 0.01 * torch.clamp(delta[:, 6:9], -1, 1)
        
        # 7. Add remaining deltas directly (quaternions added without normalization)
        out[:, :6] = out[:, :6] + delta[:, :6]
        out[:, 9:13] = out[:, 9:13] + delta[:, 9:13]
        out[:, 13] = out[:, 13] + delta[:, 13]
        
        return out
```

**Edge Cases and Pitfalls:**
- Scale stability: Scales are modified using a small multiplier (0.01) and clamped deltas to prevent extreme scale changes during reconstruction [S1, unofficial].
- Quaternion normalization: Quaternions are updated additively ($q_{out} = q_{in} + \Delta_q$) without explicit normalization in this module, relying on downstream processing or training stability to maintain unit length [S1, unofficial].
- Input dimension: The network expects exactly 14 parameters per splat; deviations will cause shape mismatches [S1, unofficial].

## Subtopics

### [MiniPointNet2DGSNetwork](25376-minipointnet2dgsnetwork.md)
MiniPointNet2DGS is a PointNet-based neural network architecture designed to reconstruct 3D Gaussian splat parameters for 2D Gaussian Splatting (2DGS) from raw input features. It operates by predicting additive deltas to existing Gaussian parameters, allowing for incremental refinement or reconstruction of splat attributes. It distinguishes itself from its parent, MiniPointNet3DGSNetwork, by specifically targeting the 2DGS parameter set, which includes 2D scales instead of 3D scales, and by preserving a sentinel third scale column to maintain compatibility with the underlying 3D Gaussian rasterizer layout.

## Operating characteristics
- Time complexity is linear with respect to the number of splats $N$ for the encoding and decoding steps, as the MLPs are applied per-point and the global pooling is $O(N)$ [G].
- Memory complexity is $O(N)$ for storing per-point features and the input/output tensors, with a constant-size global feature [G].
- Measured performance on specific hardware, resolution, and scenes is not given in the sources [S1, unofficial].
- Strengths include a lightweight architecture suitable for fast reconstruction and a feed-forward nature that avoids iterative optimization [G].
- Limitations include reliance on the quality of the input splat parameters and the lack of internal quaternion normalization, which may require post-processing [S1, unofficial].
- It is used when fast reconstruction of 3DGS parameters from existing splats is needed and iterative optimization is too slow [G].
- It is not recommended when high-precision quaternion normalization is required within the network itself or when input splats are of poor quality [G].

## Background
The method is implemented in `src/radiance_field_project/models/minipointnet.py` within the `radiance-field-project` repository [S1, unofficial]. It is used for 3DGS reconstruction tasks, leveraging a PointNet-based approach to process and refine Gaussian splat parameters [S1, unofficial].

## Sources
[S1] nikolasrieger/radiance-field-project, https://github.com/nikolasrieger/radiance-field-project, fetched 2026-11-08 (unofficial)
