# MiniPointNet2DGSNetwork

Also called: MiniPointNet2DGS

## Overview
MiniPointNet2DGSNetwork is a PointNet-based neural network that reconstructs 3D Gaussian splat parameters for 2D Gaussian Splatting (2DGS) from raw input features by predicting additive deltas [S1, unofficial]. It adapts the [MiniPointNet3DGSNetwork](25373-minipointnet3dgsnetwork.md) architecture for 2DGS by using 2D scales and preserving a sentinel third scale column to maintain the $(N, 3)$ layout expected by the renderer [S1, unofficial].

## How it works

### Inputs and Outputs
* **Input**: A tensor of raw Gaussian parameters with shape $(B, N, \text{encoder\_in\_dim})$, where $B$ is the batch size, $N$ is the number of splats, and $\text{encoder\_in\_dim}$ is the input feature dimension [S1, unofficial]. The input consists of concatenated fields: `means` (3), `sh0` (3), `scales2d` (2), `quats` (4), and `opacities` (1) [S1, unofficial].
* **Output**: A tensor of predicted deltas with shape $(B, N, \text{splat\_dim})$, where $\text{splat\_dim} = 13$ [S1, unofficial]. The output deltas are added to the input parameters to produce the final reconstructed splat parameters [S1, unofficial].

### Data Structures and Layout
The network processes features per point with the following internal layout [S1, unofficial]:
1. **Input Tensor**: Shape $(B, N, \text{encoder\_in\_dim})$.
2. **Per-Point Features**: Output of the `point_encoder`, shape $(B, N, \text{hidden\_dim})$ [S1, unofficial].
3. **Global Feature Vector**: Output of global max-pooling over the point dimension (dim=1), shape $(B, \text{hidden\_dim})$, broadcasted to $(B, N, \text{hidden\_dim})$ for concatenation [S1, unofficial].
4. **Decoder Input**: Concatenation of the broadcasted global feature and the per-point features, resulting in shape $(B, N, \text{hidden\_dim} + \text{encoder\_in\_dim})$ [S1, unofficial].
5. **Output Deltas**: Shape $(B, N, 13)$ [S1, unofficial].

### Parameters
* `hidden_dim`: Dimension of hidden layers in the encoder and decoder. Default: 1024 [S1, unofficial].
* `splat_dim`: Dimension of the Gaussian splat parameters being predicted. Default: 13 (3 means + 3 sh0 + 2 scales2d + 4 quats + 1 opacity) [S1, unofficial].
* `encoder_in_dim`: Dimension of input features for the encoder. If `None`, it defaults to `splat_dim` [S1, unofficial].

### Algorithm Steps
1. **Flatten Input**: Concatenate input Gaussian parameters (`means`, `sh0`, `scales2d`, `quats`, `opacities`) into a flat tensor `flat` of shape $(B, N, \text{encoder\_in\_dim})$ [S1, unofficial].
2. **Point Encoding**: Pass `flat` through the `point_encoder` to obtain per-point features [S1, unofficial].
3. **Global Pooling**: Perform global max-pooling over the point dimension ($\max(\text{dim}=1)$) to generate a global feature vector per batch item, which is then broadcasted to match the number of points $N$ [S1, unofficial].
4. **Concatenation**: Concatenate the global feature vector with the original `flat` per-point features along the feature dimension [S1, unofficial].
5. **Decoding**: Pass the concatenated tensor through the `decoder` MLP to predict a delta vector of shape $(B, N, \text{splat\_dim})$ [S1, unofficial].
6. **Delta Application**: Update the Gaussian parameters by adding the predicted deltas to the input parameters according to specific rules for each attribute [S1, unofficial].

### Formulas
The output Gaussian parameters are computed as follows:

$$
\begin{aligned}
\text{means}_{\text{out}} &= \text{means} + \delta[:, :, 0:3] \\
\text{sh0}_{\text{out}} &= \text{sh0} + \delta[:, :, 3:6] \\
\text{scales2d}_{\text{out}} &= \text{scales2d} + 0.01 \cdot \text{clamp}(\delta[:, :, 6:8], -1, 1) \\
\text{quats}_{\text{out}} &= \text{quats} + \delta[:, :, 8:12] \\
\text{opacities}_{\text{out}} &= \text{opacities} + \delta[:, :, 12]
\end{aligned}
$$

Where $\delta$ is the predicted delta tensor of shape $(B, N, 13)$, and $\text{clamp}(x, -1, 1)$ limits the scale delta to the range $[-1, 1]$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MiniPointNet2DGSNetwork(nn.Module):
    def __init__(self, hidden_dim=1024, splat_dim=13, encoder_in_dim=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.splat_dim = splat_dim
        if encoder_in_dim is None:
            encoder_in_dim = splat_dim
        self.encoder_in_dim = encoder_in_dim
        
        h = hidden_dim
        enc_in = encoder_in_dim
        
        # Encoder: Linear -> LayerNorm -> ReLU sequence
        self.point_encoder = nn.Sequential(
            nn.Linear(enc_in, h // 16), nn.LayerNorm(h // 16), nn.ReLU(),
            nn.Linear(h // 16, h // 4), nn.LayerNorm(h // 4), nn.ReLU(),
            nn.Linear(h // 4, h // 2), nn.LayerNorm(h // 2), nn.ReLU(),
            nn.Linear(h // 2, h),
        )
        
        # Decoder: Linear -> LayerNorm -> ReLU sequence
        self.decoder = nn.Sequential(
            nn.Linear(h + enc_in, h // 2), nn.LayerNorm(h // 2), nn.ReLU(),
            nn.Linear(h // 2, h // 4), nn.LayerNorm(h // 4), nn.ReLU(),
            nn.Linear(h // 4, h // 8), nn.ReLU(),
            nn.Linear(h // 8, splat_dim),
        )
        
        # Initialize output layer to zeros to start with small deltas
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, N, encoder_in_dim) containing raw Gaussian parameters.
        Returns:
            Tensor of shape (B, N, splat_dim) containing predicted deltas.
        """
        B, N, _ = x.shape
        
        # 1. Point-wise encoding
        per_point_features = self.point_encoder(x)  # (B, N, hidden_dim)
        
        # 2. Global max-pooling over point dimension (dim=1)
        global_features = per_point_features.max(dim=1).values  # (B, hidden_dim)
        
        # 3. Broadcast global features to match N points
        global_features_broadcast = global_features.unsqueeze(1).expand(-1, N, -1)  # (B, N, hidden_dim)
        
        # 4. Concatenate global and per-point features
        combined_features = torch.cat([global_features_broadcast, x], dim=-1)  # (B, N, hidden_dim + encoder_in_dim)
        
        # 5. Decode to predict deltas
        deltas = self.decoder(combined_features)  # (B, N, splat_dim)
        
        return deltas

    def reconstruct_splats(self, splat_in):
        """
        Reconstructs splats by applying predicted deltas to input splats.
        Args:
            splat_in: Dict containing 'means', 'sh0', 'scales2d', 'quats', 'opacities'.
                      Assumes tensors of shape (N, d) or (B, N, d).
        Returns:
            Dict of reconstructed tensors.
        """
        means = splat_in['means']
        sh0 = splat_in['sh0']
        scales2d = splat_in['scales2d']
        quats = splat_in['quats']
        opacities = splat_in['opacities']
        
        # Ensure batch dimension exists
        if means.dim() == 2:
            means = means.unsqueeze(0)
            sh0 = sh0.unsqueeze(0)
            scales2d = scales2d.unsqueeze(0)
            quats = quats.unsqueeze(0)
            opacities = opacities.unsqueeze(0)
            
        # Flatten parameters into (B, N, 13)
        flat = torch.cat([means, sh0, scales2d, quats, opacities], dim=-1)
        
        # Predict deltas
        deltas = self.forward(flat)
        
        # Apply deltas
        means_out = means + deltas[:, :, 0:3]
        sh0_out = sh0 + deltas[:, :, 3:6]
        delta_scales2d = deltas[:, :, 6:8]
        clamped_scale_delta = torch.clamp(delta_scales2d, -1, 1)
        scales2d_out = scales2d + 0.01 * clamped_scale_delta
        quats_out = quats + deltas[:, :, 8:12]
        opacities_out = opacities + deltas[:, :, 12]
        
        # Preserve 3rd scale column as sentinel for renderer compatibility
        sentinel = torch.zeros_like(scales2d_out[:, :, 0:1])
        scales_3d = torch.cat([scales2d_out, sentinel], dim=-1)
        
        return {
            'means': means_out,
            'sh0': sh0_out,
            'scales': scales_3d,
            'quats': quats_out,
            'opacities': opacities_out
        }
```

### Edge Cases and Pitfalls
* **Scale Sentinel**: The 3rd scale column is preserved as a sentinel in the returned `GaussianSplats` object to maintain the $(N, 3)$ layout expected by the renderer, even though 2DGS rasterization ignores it [S1, unofficial].
* **Scale Clamping**: The scale deltas are clamped to $[-1, 1]$ and scaled by 0.01 to prevent extreme scale changes [S1, unofficial].
* **Initialization**: The output layer of the decoder is initialized to zeros to ensure the network starts by predicting near-zero deltas, promoting stability during training [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
MiniPointNet2DGSNetwork is part of the radiance-field-project by nikolasrieger [S1, unofficial]. It builds upon the [MiniPointNet3DGSNetwork](25373-minipointnet3dgsnetwork.md) architecture [Parent].

## Sources
[S1] nikolasrieger/radiance-field-project, https://github.com/nikolasrieger/radiance-field-project, fetched 2026-11-08 (unofficial)
