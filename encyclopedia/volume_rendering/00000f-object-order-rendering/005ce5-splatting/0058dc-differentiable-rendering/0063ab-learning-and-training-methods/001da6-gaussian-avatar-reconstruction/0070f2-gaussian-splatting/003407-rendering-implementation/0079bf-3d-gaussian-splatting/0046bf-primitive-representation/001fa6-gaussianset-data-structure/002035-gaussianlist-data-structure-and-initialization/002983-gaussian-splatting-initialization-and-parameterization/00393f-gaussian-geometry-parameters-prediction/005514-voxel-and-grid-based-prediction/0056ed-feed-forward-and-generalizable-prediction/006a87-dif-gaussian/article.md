# DIF-Gaussian
## Overview
DIF-Gaussian is a feed-forward neural network that reconstructs a 3D volume from multi-view 2D projections by predicting 3D Gaussian parameters at sampled points and decoding features via Gaussian interpolation [S1, unofficial]. It builds on [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by replacing standard point-wise decoding with a differentiable Gaussian splatting-based feature aggregation step, allowing for smoother feature interpolation in the latent space [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view 2D projections (images) and a set of 3D query points (typically on a regular grid) [S1, unofficial].
*   **Output:** Predicted volume values (e.g., density or CT attenuation) at the query points [S1, unofficial].

**Data Structures:**
The method maintains a dictionary `gs_params` containing the following fields with exact layouts (Batch size $B$, Number of Gaussians $K$, Feature channels $C$):
*   `feats`: Tensor of shape $[B, C, K]$. Interpolated features from the Gaussian splatting process [S1, unofficial].
*   `offsets`: Tensor of shape $[B, K, 3]$. Offset vectors for Gaussian centers relative to grid points [S1, unofficial].
*   `det`: Tensor of shape $[B, K]$. Determinant of the covariance matrix for each Gaussian [S1, unofficial].
*   `inv`: Tensor of shape $[B, K, 3, 3]$. Inverse of the covariance matrix for each Gaussian [S1, unofficial].

**Parameters:**
*   `gs_res`: Grid resolution for point spacing [S1, unofficial].
*   `p_dist_scaling`: Scaling factor for the point distance [S1, unofficial].
*   `o_scaling`: Offset scaling factor [S1, unofficial].
*   `s_scaling`: Scaling factor for Gaussian size [S1, unofficial].
*   `t`: Temperature/scale factor for Gaussian parameters. Computed as $t = 1. / \text{gs\_cfg}.t$ [S1, unofficial].
*   `s_mean`: Mean scale, computed as $\sqrt{p\_dist}$ [S1, unofficial].

**Numbered Steps:**

1.  **Feature Extraction:** Encode multi-view projections using a U-Net backbone to obtain view features [S1, unofficial].
2.  **Query View Features:** Project 3D query points onto the 2D image planes. Query the view features at these projected coordinates using max-pooling fusion to get $p\_feats$ [S1, unofficial].
3.  **Gaussian Parameter Prediction:** Pass the fused view features $p\_feats$ through `gs_feats_mlp` and `gs_params_mlp` to predict raw Gaussian attributes [S1, unofficial].
4.  **Parameter Decoding:** Decode the raw outputs into valid Gaussian parameters using the following formulas [S1, unofficial]:
    *   **Offsets:** Compute $p\_dist = \frac{1}{\text{gs\_res}} \times \text{p\_dist\_scaling}$ [S1, unofficial]. Compute $max\_dist = p\_dist \times 0.5 \times \text{o\_scaling}$ [S1, unofficial]. The offsets are calculated as:
        $$ \text{offsets} = (\text{sigmoid}(\text{raw\_offsets}) - 0.5) \times 2 \times max\_dist $$
    *   **Scaling:** Compute $s\_mean = \sqrt{p\_dist}$ [S1, unofficial]. The scaling factors $s$ are calculated as:
        $$ s = \text{sigmoid}(\text{raw\_s}) \times 2 \times \text{s\_scaling} \times s\_mean + (1 - \text{s\_scaling}) \times s\_mean $$
        This maps the sigmoid output $(0, 1)$ to the range $((1-k)d, (1+k)d)$ where $k = \text{s\_scaling}$ and $d = s\_mean$ [S1, unofficial].
    *   **Rotation:** The raw rotation outputs $r$ are interpreted as quaternions [S1, unofficial].
5.  **Covariance Construction:** Construct the covariance matrix $\Sigma$ for each Gaussian using the scaling $s$ and rotation $r$ [S1, unofficial]. The rotation matrix $R$ is built from the quaternion $r$ using standard conversion [G]. The covariance is $\Sigma = R \cdot \text{diag}(s) \cdot R^T$ [G]. Compute the determinant ($det$) and inverse ($inv$) of $\Sigma$ [S1, unofficial].
6.  **Gaussian Interpolation (Inference/Forward Pass):**
    *   Interpolate features at the query points using the predicted Gaussians (weights determined by the Gaussian PDF evaluated at query points). This yields `interp_feats` [S1, unofficial].
    *   Concatenate the interpolated features with the view features: $p\_feats_{final} = \text{concat}(p\_feats, \text{interp\_feats})$ [S1, unofficial].
    *   Pass $p\_feats_{final}$ through a `point_decoder` (a series of 1D convolutions with residual connections and LeakyReLU) to predict the final volume values [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def build_rotation(r):
    """Builds rotation matrix from quaternion [B, 4]. r[:, 0] is w."""
    r = r / torch.norm(r, dim=1, keepdim=True)
    w, x, y, z = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    R = torch.zeros((r.size(0), 3, 3), dtype=torch.float, device=r.device)
    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - w*z)
    R[:, 0, 2] = 2 * (x*z + w*y)
    R[:, 1, 0] = 2 * (x*y + w*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - w*x)
    R[:, 2, 0] = 2 * (x*z - w*y)
    R[:, 2, 1] = 2 * (y*z + w*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def build_covariance(s, r):
    """Builds covariance matrix from scaling [B, 3] and rotation [B, 4]."""
    R = build_rotation(r)
    s_diag = torch.diag_embed(s)
    return R @ s_diag @ R.transpose(1, 2)

def query_view_feats(view_feats, points_proj, fusion='max'):
    """Queries view features at projected points using max-pooling fusion [G]."""
    # view_feats: [B, V, C, H, W], points_proj: [B, V, N, 2] normalized [-1, 1]
    sampled = F.grid_sample(view_feats, points_proj, align_corners=False) # [B, V, C, N]
    sampled = sampled.permute(0, 3, 1, 2) # [B, N, V, C]
    if fusion == 'max':
        return sampled.max(dim=2).values.permute(0, 2, 1) # [B, C, N]
    return sampled.mean(dim=2).permute(0, 2, 1)

def query_gs(points, gs_params, feats):
    """Interpolates features using Gaussian weights [G]."""
    # points: [B, N, 3], gs_params: dict, feats: [B, C, K]
    offsets = gs_params['offsets'] # [B, K, 3]
    inv = gs_params['inv']         # [B, K, 3, 3]
    centers = points.unsqueeze(1) + offsets.unsqueeze(2) # [B, K, N, 3]
    diff = points.unsqueeze(1) - centers                 # [B, K, N, 3]
    diff_inv = diff @ inv                                # [B, K, N, 3]
    mahal = torch.sum(diff_inv * diff, dim=-1)           # [B, K, N]
    weights = torch.exp(-0.5 * mahal)                    # [B, K, N]
    feats_T = feats.transpose(1, 2)                      # [B, K, C]
    interp_feats = (weights @ feats_T).transpose(1, 2)   # [B, N, C]
    return interp_feats.permute(0, 2, 1)                 # [B, C, N]

class DIFGaussianNetwork(nn.Module):
    def __init__(self, gs_cfg, encoder, gs_params_mlp, gs_feats_mlp, point_decoder):
        super().__init__()
        self.encoder = encoder
        self.gs_params_mlp = gs_params_mlp
        self.gs_feats_mlp = gs_feats_mlp
        self.point_decoder = point_decoder
        self.gs_cfg = gs_cfg
        self.gs_res = gs_cfg.gs_res
        self.p_dist_scaling = gs_cfg.p_dist_scaling
        self.o_scaling = gs_cfg.o_scaling
        self.s_scaling = gs_cfg.s_scaling
        self.t = 1.0 / gs_cfg.t

    def forward(self, views, points, points_proj, feats):
        # 1. Encode multi-view projections
        encoder_output = self.encoder(views)
        view_feats = encoder_output['feats']

        # 2. Query view features at projected 3D points (max-pooling fusion)
        p_feats = query_view_feats(view_feats, points_proj, fusion='max')

        # 3. Predict raw Gaussian parameters
        raw_gs_params = self.gs_params_mlp(p_feats)
        raw_gs_params = raw_gs_params / self.t

        # 4. Decode parameters
        raw_offsets = raw_gs_params[:, :3, :].transpose(1, 2) # [B, K, 3]
        p_dist = 1 / self.gs_res * self.p_dist_scaling
        max_dist = p_dist * 0.5 * self.o_scaling
        offsets = (torch.sigmoid(raw_offsets) - 0.5) * 2 * max_dist

        raw_s = raw_gs_params[:, 3:6, :].transpose(1, 2) # [B, K, 3]
        s_mean = np.sqrt(p_dist)
        s = torch.sigmoid(raw_s) * 2 * self.s_scaling * s_mean + (1 - self.s_scaling) * s_mean

        raw_r = raw_gs_params[:, 6:, :].transpose(1, 2) # [B, K, 4]

        # 5. Compute covariance, det, inv
        b, k = s.shape[:2]
        s_flat = s.reshape(b * k, 3)
        r_flat = raw_r.reshape(b * k, 4)
        Cov = build_covariance(s_flat, r_flat)
        Cov = Cov.reshape(b, k, 3, 3)

        det = torch.linalg.det(Cov)
        inv = torch.linalg.inv(Cov)

        # 6. Gaussian Interpolation
        interp_feats = query_gs(points, {'offsets': offsets, 'det': det, 'inv': inv}, feats)

        # Concatenate and decode
        p_feats_final = torch.cat([p_feats, interp_feats], dim=1)
        volume_pred = self.point_decoder(p_feats_final)

        return volume_pred
```

**Edge Cases and Pitfalls:**
*   **U-Net Padding Mismatch:** When using skip connections in the U-Net encoder, upsampling may cause dimension mismatches. This is handled by padding the upsampled feature map with `F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])` to align with the skip connection features [S1, unofficial].

## Operating characteristics
*   Time and memory complexity: Not given in the sources. [S1, unofficial]
*   Measured performance: Not given in the sources. [S1, unofficial]
*   Scaling: Not given in the sources. [S1, unofficial]
*   Strengths and limitations: Not given in the sources. [S1, unofficial]
*   When to use and when not: Not given in the sources. [S1, unofficial]

## Background
DIF-Gaussian was introduced by the xmed-lab group [S1, unofficial]. It is implemented in the repository `xmed-lab/DIF-Gaussian` [S1, unofficial]. The method is applied to CBCT (Cone Beam Computed Tomography) volume reconstruction, leveraging the strengths of 3D Gaussian Splatting for feature aggregation in a feed-forward setting [S1, unofficial].

## Sources
[S1] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
