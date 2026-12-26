# Volume Resampling and Overflow Guard

Also called: Resampling with Max Voxel Cap, Safe Volume Resampling

## Overview
This method prevents downstream memory overflow by resampling volumetric data to a target shape that strictly enforces a maximum voxel count [S1, unofficial]. It serves as a safety guard for the [VoxelGrid Down Sample](1014-voxelgrid-down-sample.md) pipeline, ensuring that candidate grids exceeding memory limits are reduced to a valid size before further processing [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A 3D volume tensor $V$ of shape $(D_0, H_0, W_0)$, an optional physical spacing $S_{old} = (s_d, s_h, s_w)$, and a maximum voxel cap $N_{max}$ [S1, unofficial].
- Output: A resampled volume tensor $V'$ of shape $(D_{adj}, H_{adj}, W_{adj})$ and updated physical spacing $S_{new}$ [S1, unofficial].

**Data Structures**
- The volume is represented as a dense tensor [S1, unofficial]. To support standard interpolation routines, the input is unsqueezed to add batch and channel dimensions, resulting in shape $(1, 1, D, H, W)$ before interpolation and squeezed back after [S1, unofficial].

**Parameters**
- $N_{max}$: The conservative safety cap for voxel count, set to $2^{24} - 1$ (approximately 16 million voxels) [S1, unofficial].
- $D_{min}$: The minimum allowed dimension size, enforced as 32 [S1, unofficial].

**Steps**
1. **Calculate Candidate Voxels**: Compute the total number of voxels in the input grid: $N_{cand} = D_0 \times H_0 \times W_0$ [S1, unofficial].
2. **Check Overflow**: If $N_{cand} \le N_{max}$, no resampling is needed [S1, unofficial].
3. **Calculate Scaling Factor**: If $N_{cand} > N_{max}$, calculate the isotropic scaling factor: $scale = \left( \frac{N_{max}}{N_{cand}} \right)^{1/3}$ [S1, unofficial].
4. **Compute Adjusted Dimensions**: Apply the scale to each dimension and enforce the minimum size: $D_{adj} = \max(32, \lfloor D_0 \cdot scale \rfloor)$, $H_{adj} = \max(32, \lfloor H_0 \cdot scale \rfloor)$, $W_{adj} = \max(32, \lfloor W_0 \cdot scale \rfloor)$ [S1, unofficial].
5. **Fallback Check**: If the adjusted voxel count $D_{adj} \times H_{adj} \times W_{adj}$ is not strictly less than $N_{cand}$ (i.e., rounding prevented reduction), fall back to decrementing each dimension by 1 (minimum 32): $D_{adj} = \max(32, D_0 - 1)$, $H_{adj} = \max(32, H_0 - 1)$, $W_{adj} = \max(32, W_0 - 1)$ [S1, unofficial].
6. **Resample Volume**: Resample the volume to the effective target shape $(D_{adj}, H_{adj}, W_{adj})$ using trilinear interpolation with `align_corners=True` [S1, unofficial].
7. **Update Physical Spacing**: If physical spacing $S_{old}$ is known, calculate the new spacing [S1, unofficial]. To avoid division by zero for size 1 dimensions, use $\max(dim - 1, 1)$: $scale_{xyz} = \frac{\max(old\_xyz - 1, 1)}{\max(new\_xyz - 1, 1)}$ and $new\_spacing = old\_spacing \cdot scale_{xyz}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def volume_resampling_overflow_guard(volume, spacing=None, max_voxels=2**24 - 1, min_dim=32):
    """
    Resamples volume to prevent memory overflow.
    
    Args:
        volume: 3D array of shape (D, H, W)
        spacing: Optional tuple (s_d, s_h, s_w) representing physical spacing
        max_voxels: Maximum allowed voxel count
        min_dim: Minimum allowed dimension size
        
    Returns:
        resampled_volume: 3D array of shape (D_adj, H_adj, W_adj)
        new_spacing: Updated spacing tuple or None
    """
    D0, H0, W0 = volume.shape
    candidate_voxels = D0 * H0 * W0
    
    # If within limit, return as is
    if candidate_voxels <= max_voxels:
        return volume, spacing
    
    # Calculate scaling factor
    scale = (max_voxels / candidate_voxels) ** (1/3)
    
    # Compute adjusted dimensions
    D_adj = max(min_dim, math.floor(D0 * scale))
    H_adj = max(min_dim, math.floor(H0 * scale))
    W_adj = max(min_dim, math.floor(W0 * scale))
    
    # Fallback check: ensure strict reduction
    if D_adj * H_adj * W_adj >= candidate_voxels:
        D_adj = max(min_dim, D0 - 1)
        H_adj = max(min_dim, H0 - 1)
        W_adj = max(min_dim, W0 - 1)
        
    # Resample using trilinear interpolation with align_corners=True
    # Unsqueeze to (1, 1, D, H, W)
    vol_expanded = [volume]  # Conceptual batch/chan wrapper
    resampled_expanded = trilinear_interpolate_align_corners(vol_expanded, (D_adj, H_adj, W_adj))
    resampled_volume = resampled_expanded[0]
    
    # Update spacing if provided
    new_spacing = None
    if spacing is not None:
        s_d, s_h, s_w = spacing
        scale_d = max(D0 - 1, 1) / max(D_adj - 1, 1)
        scale_h = max(H0 - 1, 1) / max(H_adj - 1, 1)
        scale_w = max(W0 - 1, 1) / max(W_adj - 1, 1)
        new_spacing = (s_d * scale_d, s_h * scale_h, s_w * scale_w)
        
    return resampled_volume, new_spacing

def trilinear_interpolate_align_corners(volume_4d, target_shape):
    """
    Performs trilinear interpolation with align_corners=True on a (B, C, D, H, W) tensor.
    """
    B, C, D0, H0, W0 = volume_4d.shape
    D1, H1, W1 = target_shape
    output = [[[0.0 for _ in range(W1)] for _ in range(H1)] for _ in range(D1)]
    
    for b in range(B):
        for c in range(C):
            for d in range(D1):
                for h in range(H1):
                    for w in range(W1):
                        # Map target coordinates to source coordinates with align_corners=True
                        src_d = (d * (D0 - 1) / max(D1 - 1, 1)) if D1 > 1 else 0.0
                        src_h = (h * (H0 - 1) / max(H1 - 1, 1)) if H1 > 1 else 0.0
                        src_w = (w * (W0 - 1) / max(W1 - 1, 1)) if W1 > 1 else 0.0
                        
                        # Clamp to valid range [0, D0-1], etc.
                        src_d = max(0.0, min(float(D0 - 1), src_d))
                        src_h = max(0.0, min(float(H0 - 1), src_h))
                        src_w = max(0.0, min(float(W0 - 1), src_w))
                        
                        # Trilinear interpolation
                        d0, h0, w0 = int(math.floor(src_d)), int(math.floor(src_h)), int(math.floor(src_w))
                        d1, h1, w1 = min(d0 + 1, D0 - 1), min(h0 + 1, H0 - 1), min(w0 + 1, W0 - 1)
                        
                        qd, qh, qw = src_d - d0, src_h - h0, src_w - w0
                        
                        val = (1 - qd) * (1 - qh) * (1 - qw) * volume_4d[b][c][d0][h0][w0] + \
                              (1 - qd) * (1 - qh) * qw * volume_4d[b][c][d0][h0][w1] + \
                              (1 - qd) * qh * (1 - qw) * volume_4d[b][c][d0][h1][w0] + \
                              (1 - qd) * qh * qw * volume_4d[b][c][d0][h1][w1] + \
                              qd * (1 - qh) * (1 - qw) * volume_4d[b][c][d1][h0][w0] + \
                              qd * (1 - qh) * qw * volume_4d[b][c][d1][h0][w1] + \
                              qd * qh * (1 - qw) * volume_4d[b][c][d1][h1][w0] + \
                              qd * qh * qw * volume_4d[b][c][d1][h1][w1]
                        output[d][h][w] = val
    return output
```

## Subtopics

### [Volume Resampling](2939-volume-resampling.md)
Volume resampling maps volumetric data from an input grid to a target grid, typically to enforce a maximum voxel count, achieve isotropic spacing, or pad boundaries, thereby preventing downstream memory overflow and standardizing geometry for rendering.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
