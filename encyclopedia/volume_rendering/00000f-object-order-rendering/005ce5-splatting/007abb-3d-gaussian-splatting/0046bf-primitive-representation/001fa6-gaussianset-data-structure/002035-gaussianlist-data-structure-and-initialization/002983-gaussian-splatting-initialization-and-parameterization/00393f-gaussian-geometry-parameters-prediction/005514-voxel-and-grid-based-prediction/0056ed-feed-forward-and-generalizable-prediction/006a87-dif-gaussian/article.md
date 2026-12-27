# DIF-Gaussian


## Overview
DIF-Gaussian is a feed-forward neural network method that reconstructs a 3D volume from multi-view 2D projections by predicting 3D Gaussian parameters at sampled points and decoding features via Gaussian interpolation [S1, unofficial]. It builds on [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by explicitly modeling the spatial distribution of features using a learned Gaussian field, allowing for differentiable interpolation of view features into 3D space, which is then used to predict volume values [S1, unofficial].

## How it works
**Inputs:** Multi-view 2D projections and camera parameters for each view [S1, unofficial].
**Outputs:** A 3D volume (scalar field or feature volume) defined on a grid or set of query points [S1, unofficial].

**Data Structures:**
The method maintains a dictionary `gs_params` containing the following fields for a batch of size $B$ and $K$ Gaussian primitives:
*   `feats`: Tensor of shape $[B, C, K]$, representing the interpolated features.
*   `offsets`: Tensor of shape $[B, K, 3]$, representing the offset of each Gaussian from its grid position.
*   `det`: Tensor of shape $[B, K]$, the determinant of the covariance matrix.
*   `inv`: Tensor of shape $[B, K, 3, 3]$, the inverse of the covariance matrix.

**Parameters:**
*   $t$: Temperature/scale factor, computed as $t = 1. / \text{gs\_cfg}.t$ [S1, unofficial].
*   $\text{gs\_res}$: Grid resolution for point spacing [S1, unofficial].
*   $p\_dist\_scaling$: Scaling factor for point distance [S1, unofficial].
*   $o\_scaling$: Offset scaling factor [S1, unofficial].
*   $s\_scaling$: Scaling factor for Gaussian size [S1, unofficial].
*   $p\_dist$: Point distance, computed as $p\_dist = \frac{1}{\text{gs\_res}} \times p\_dist\_scaling$ [S1, unofficial].

**Steps:**
1. Encode multi-view projections using a U-Net backbone to obtain feature maps [S1, unofficial]. Handle U-Net upsampling padding mismatches by padding with `diffX // 2` and `diffY // 2` to align skip connections [S1, unofficial].
2. Project 3D query points to 2D image coordinates and query view features at these projected points using max-pooling fusion to obtain $p\_feats$ [S1, unofficial].
3. Pass fused features through `gs_params_mlp` to get raw parameters, then divide by temperature $t$: $\text{gs\_params} = \frac{\text{gs\_params\_mlp}(p\_feats)}{t}$ [S1, unofficial].
4. Extract raw parameters: offsets $\text{offsets}_{raw} = \text{gs\_params}[:, :3, :]^T \in \mathbb{R}^{B \times K \times 3}$, scales $s_{raw} = \text{gs\_params}[:, 3:6, :]^T \in \mathbb{R}^{B \times K \times 3}$, and rotations $r_{raw} = \text{gs\_params}[:, 6:, :]^T \in \mathbb{R}^{B \times K \times 4}$ [S1, unofficial].
5. Decode offsets using $\text{offsets} = (\sigma(\text{offsets}_{raw}) - 0.5) \times 2 \times p\_dist \times 0.5 \times o\_scaling$, where $\sigma$ is the sigmoid function [S1, unofficial].
6. Decode scales using $s = \sigma(s_{raw}) \times 2 \times s\_scaling \times \sqrt{p\_dist} + (1 - s\_scaling) \times \sqrt{p\_dist}$, mapping the sigmoid output $(0, 1)$ to $((1-s\_scaling)\sqrt{p\_dist}, (1+s\_scaling)\sqrt{p\_dist})$ [S1, unofficial].
7. Use $r_{raw}$ directly as quaternion components [S1, unofficial].
8. Build the covariance matrix $\Sigma$ from scale $s$ and rotation $r$, then compute $\det(\Sigma)$ and $\Sigma^{-1}$ [S1, unofficial].
9. Interpolate features at query points using Gaussian weights based on $\Sigma^{-1}$ and offsets, concatenate with $p\_feats$, and pass through a `point_decoder` to predict volume values [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def build_rotation(r):
    # r: [B, N, 4] or [B, 4]
    r = r / torch.norm(r, dim=-1, keepdim=True)
    w, x, y, z = r[..., 0], r[..., 1], r[..., 2], r[..., 3]
    b, n = r.shape[:2]
    R = torch.zeros(b, n, 3, 3, device=r.device, dtype=r.dtype)
    R[..., 0, 0] = 1 - 2 * (y**2 + z**2)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x**2 + z**2)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x**2 + y**2)
    return R

def build_covariance(s, r):
    b, n = s.shape[:2]
    s_flat = s.reshape(b * n, 3)
    r_flat = r.reshape(b * n, 4)
    R = build_rotation(r_flat)
    L = torch.zeros(b * n, 3, 3, device=s.device, dtype=s.dtype)
    L[:, 0, 0] = s_flat[:, 0]
    L[:, 1, 1] = s_flat[:, 1]
    L[:, 2, 2] = s_flat[:, 2]
    L = R @ L
    Cov = L @ L.transpose(1, 2)
    return Cov.reshape(b, n, 3, 3)

def query_view_feats(view_feats, points_proj, fusion='max'):
    # view_feats: [B, V, C, H, W], points_proj: [B, K, 2] in [-1, 1]
    # Standard grid sampling for multi-view max pooling [G]
    B, V, C, H, W = view_feats.shape
    K = points_proj.shape[1]
    points_proj = points_proj.unsqueeze(1).expand(-1, V, -1, -1)
    feats = F.grid_sample(view_feats, points_proj, align_corners=False)
    if fusion == 'max':
        feats = feats.max(dim=2).values
    return feats

def query_gs(points, points_gs, gs_params):
    # points: [B, K, 3], points_gs: [B, K, 3], gs_params: dict with 'inv', 'feats'
    # Gaussian interpolation: w_i = exp(-0.5 * (x - c_i)^T Sigma^-1 (x - c_i)) [G]
    diff = points - points_gs
    inv = gs_params['inv']
    quad = torch.sum((diff @ inv) * diff, dim=2)
    weights = torch.exp(-0.5 * quad)
    feats_raw = gs_params['feats']
    weights = weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8)
    interp_feats = torch.einsum('bk,bck->bc', weights, feats_raw)
    interp_feats = interp_feats.unsqueeze(-1).expand(-1, -1, points.shape[1])
    return interp_feats

class DIFGaussianModel(nn.Module):
    def __init__(self, gs_cfg, encoder, gs_params_mlp, point_decoder, gs_act):
        super().__init__()
        self.gs_cfg = gs_cfg
        self.encoder = encoder
        self.gs_params_mlp = gs_params_mlp
        self.point_decoder = point_decoder
        self.gs_act = gs_act

    def forward(self, data):
        encoder_output = self.encoder(data['images'])
        p_feats = query_view_feats(
            view_feats=encoder_output['feats'],
            points_proj=data['points_proj'],
            fusion='max'
        )
        gs_res = self.gs_cfg.gs_res
        p_dist_scaling = self.gs_cfg.p_dist_scaling
        o_scaling = self.gs_cfg.o_scaling
        s_scaling = self.gs_cfg.s_scaling
        t = 1. / self.gs_cfg.t
        p_dist = 1 / gs_res * p_dist_scaling
        gs_params_raw = self.gs_params_mlp(p_feats)
        gs_params = gs_params_raw / t
        max_dist = p_dist * 0.5 * o_scaling
        offsets = gs_params[:, :3, :].transpose(1, 2)
        offsets = (torch.sigmoid(offsets) - 0.5) * 2 * max_dist
        s_mean = np.sqrt(p_dist)
        s = gs_params[:, 3:6, :].transpose(1, 2)
        s = torch.sigmoid(s) * 2 * s_scaling * s_mean + (1 - s_scaling) * s_mean
        r = gs_params[:, 6:, :].transpose(1, 2)
        Cov = build_covariance(s, r)
        det = torch.linalg.det(Cov)
        inv = torch.linalg.inv(Cov)
        interp_feats = query_gs(data['points'], data['points_gs'], {'inv': inv, 'feats': gs_params[:, 6:, :]})
        interp_feats = self.gs_act(interp_feats)
        p_feats_combined = torch.cat([p_feats, interp_feats], dim=1)
        p_pred = self.point_decoder(p_feats_combined)
        return p_pred
```

**Edge Cases and Pitfalls:**
*   U-Net upsampling padding mismatches must be resolved by padding with `diffX // 2` and `diffY // 2` to align skip connections [S1, unofficial].
*   Precision boundaries for the covariance inverse and determinant should be monitored to avoid numerical instability during backpropagation [G].

## Operating characteristics
*   **Time Complexity:** Dominated by the U-Net encoding and the MLP predictions [S1, unofficial]. Gaussian interpolation adds overhead proportional to the number of primitives $K$ [S1, unofficial].
*   **Memory Complexity:** Requires storing features for all views and the Gaussian parameters ($K$ primitives) [S1, unofficial].
*   **Strengths:** Enables differentiable volume reconstruction from multi-view inputs using a continuous Gaussian representation [S1, unofficial].
*   **Limitations:** Performance depends heavily on the quality of the initial 3D point sampling and the U-Net feature extraction [S1, unofficial].
*   **When to use:** When reconstructing 3D volumes from multi-view 2D projections [S1, unofficial].

## Background
The method originates from the xmed-lab/DIF-Gaussian repository and is used in `code/models/model.py` for CBCT volume reconstruction [S1, unofficial]. It extends feed-forward generalizable reconstruction by predicting Gaussian parameters directly from multi-view features [S1, unofficial].

## Sources
[S1] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
