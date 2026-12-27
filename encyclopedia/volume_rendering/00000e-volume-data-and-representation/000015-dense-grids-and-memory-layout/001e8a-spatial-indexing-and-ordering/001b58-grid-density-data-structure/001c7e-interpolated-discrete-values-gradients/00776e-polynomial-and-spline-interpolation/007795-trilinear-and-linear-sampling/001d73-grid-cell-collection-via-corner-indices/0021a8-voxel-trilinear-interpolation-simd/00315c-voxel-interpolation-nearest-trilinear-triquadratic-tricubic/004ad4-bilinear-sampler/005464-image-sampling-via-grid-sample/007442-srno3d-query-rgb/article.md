# SRNO3D Query RGB

Also called: grid sampling with area weighting, volume-aware feature aggregation

## Overview
SRNO3D Query RGB samples 3D feature maps at query coordinates by weighting eight corner samples according to the relative volume of the sub-cells they represent, then adding a residual from bilinear upsampling of the input [S1, unofficial]. It differs from standard [Image Sampling via Grid Sample](15200-image-sampling-via-grid-sample.md) by incorporating spatial volume awareness into the sampling weights [S1, unofficial].

## How it works
**Inputs:**
- `feat`: Input feature tensor of shape $(N, C, D, H, W)$, where $N$ is batch size, $C$ is channels, and $D, H, W$ are depth, height, and width [S1, unofficial].
- `coord`: Query coordinates tensor of shape $(N, L, 3)$, where $L$ is the number of query points. Coordinates are in normalized device space $[-1, 1]$ [S1, unofficial].

**Outputs:**
- `out`: Aggregated feature tensor of shape $(N, C', L)$, where $C'$ is the output channel dimension after convolution/attention [S1, unofficial].

**Data Structures:**
- `vz_lst`, `vx_lst`, `vy_lst`: Lists of offsets $\{-1, 1\}$ for the 8 corners of the voxel [S1, unofficial].
- `rz`, `rx`, `ry`: Scaling factors for coordinate offsets, derived from feature map dimensions [S1, unofficial].
- `eps`: Small constant for numerical stability ($10^{-6}$ for clamping, $10^{-9}$ for area calculation) [S1, unofficial].

**Steps:**
1. **Compute Offsets:** Calculate the step size for each dimension based on the feature map size [S1, unofficial]. If feature map dimensions are $D, H, W$, the offsets are proportional to $2/D, 2/H, 2/W$ to span the normalized range $[-1, 1]$ [G]. Let $r_z, r_x, r_y$ be these scaling factors [S1, unofficial].
2. **Initialize Accumulators:** Initialize weighted feature sum `feat_sum` and total area `tot_area` to zero [S1, unofficial].
3. **Iterate Corners:** Loop over $v_z \in \{-1, 1\}$, $v_x \in \{-1, 1\}$, $v_y \in \{-1, 1\}$ [S1, unofficial].
    a. **Offset Coordinates:** For each query point, compute the corner coordinate:
        $$
        \begin{aligned}
        z' &= z + v_z \cdot r_z + \epsilon_{shift} \\
        x' &= x + v_x \cdot r_x + \epsilon_{shift} \\
        y' &= y + v_y \cdot r_y + \epsilon_{shift}
        \end{aligned}
        $$
        where $\epsilon_{shift}$ is a small bias if required by the implementation [S1, unofficial].
    b. **Clamp:** Clamp coordinates to $[-1 + 10^{-6}, 1 - 10^{-6}]$ to prevent out-of-bounds errors during sampling [S1, unofficial].
    c. **Sample Features:** Use nearest-neighbor grid sampling to extract features at the clamped corner coordinates:
        $$
        \text{feat}_c = \text{GridSample}(\text{feat}, \text{coord}_c, \text{mode}=\text{'nearest'})
        $$
    d. **Compute Relative Coordinates:** Calculate the relative position of the query point within the voxel defined by the corner [S1, unofficial]. Let $\text{rel\_coord}$ be the vector from the query point to the corner in normalized space [S1, unofficial].
    e. **Compute Cell Area:** Calculate the relative volume of the sub-cell associated with this corner:
        $$
        \text{area} = |\text{rel\_coord}_z \cdot \text{rel\_coord}_x \cdot \text{rel\_coord}_y| + 10^{-9}
        $$
    f. **Accumulate:** Update the weighted sum and total area:
        $$
        \text{feat\_sum} \leftarrow \text{feat\_sum} + \text{feat}_c \cdot \text{area}
        $$
        $$
        \text{tot\_area} \leftarrow \text{tot\_area} + \text{area}
        $$
    g. **Swap Indices:** Swap area indices to match feature order [S1, unofficial].
4. **Normalize:** Compute the weighted average feature:
    $$
    \text{feat\_avg} = \frac{\text{feat\_sum}}{\text{tot\_area}}
    $$
5. **Residual Addition:** Perform bilinear upsampling of the original input feature map at the query coordinates to get a residual feature $\text{feat}_{res}$ [S1, unofficial]. Add this to the aggregated feature:
    $$
    \text{feat\_final} = \text{feat\_avg} + \text{feat}_{res}
    $$
6. **Post-Processing:** Concatenate relative coords, weighted features, and relative cell [S1, unofficial]. Pass through subsequent convolutional layers and attention mechanisms as defined by the SRNO3D architecture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def srno3d_query_rgb(feat, coord, rz, rx, ry, eps=1e-6, eps_area=1e-9, eps_shift=0.0):
    """
    feat: (N, C, D, H, W)
    coord: (N, L, 3) -> [z, x, y] in [-1, 1]
    rz, rx, ry: scalar offsets for each dimension
    """
    N, C, D, H, W = feat.shape
    L = coord.shape[1]
    
    # Initialize accumulators
    feat_sum = torch.zeros((N, C, L), device=feat.device, dtype=feat.dtype)
    tot_area = torch.zeros((N, 1, L), device=feat.device, dtype=feat.dtype)
    
    # Corner offsets
    vz_lst = [-1, 1]
    vx_lst = [-1, 1]
    vy_lst = [-1, 1]
    
    for vz in vz_lst:
        for vx in vx_lst:
            for vy in vy_lst:
                # Clone coordinates to avoid modifying original
                coord_ = coord.clone()
                
                # Apply offsets
                coord_[:, :, 0] += vz * rz + eps_shift
                coord_[:, :, 1] += vx * rx + eps_shift
                coord_[:, :, 2] += vy * ry + eps_shift
                
                # Clamp to valid range
                coord_.clamp_(-1 + eps, 1 - eps)
                
                # Reshape for 3D grid_sample: (N, 1, 1, L, 3)
                grid = coord_.view(N, 1, 1, L, 3)
                
                # Sample features using nearest neighbor
                feat_c = F.grid_sample(feat, grid, mode='nearest', align_corners=False)
                
                # Compute relative coordinates (offset vector in normalized space)
                rel_coord = coord_ - coord
                
                # Compute cell area
                area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1] * rel_coord[:, :, 2]) + eps_area
                
                # Swap area indices to match feature order [S1, unofficial]
                area = area.unsqueeze(1)
                
                # Accumulate
                feat_sum += feat_c.squeeze(2).squeeze(2) * area
                tot_area += area
                
    # Normalize
    feat_avg = feat_sum / tot_area
    
    # Residual from bilinear upsampling of original input
    grid_orig = coord.view(N, 1, 1, L, 3)
    feat_res = F.grid_sample(feat, grid_orig, mode='bilinear', align_corners=False)
    
    # Add residual
    feat_final = feat_avg + feat_res.squeeze(2).squeeze(2)
    
    # Post-processing: concatenate relative coords, weighted features, and relative cell,
    # then pass through convolutions and attention (architecture-specific)
    return feat_final
```

## Operating characteristics
- **Time Complexity:** $O(L)$ per query point, where $L$ is the number of query points [S1, unofficial]. The constant factor is 8 times the cost of a grid sample plus area calculations [S1, unofficial].
- **Memory Complexity:** $O(C \cdot L)$ for storing intermediate features [S1, unofficial].
- **Performance:** Improves reconstruction quality (PSNR) compared to nearest-neighbor or standard bilinear sampling in neural rendering tasks, at the cost of increased computational overhead due to 8 samples and area weighting [S1, unofficial].
- **Strengths:** Reduces aliasing artifacts, provides smoother gradients, and is robust to query point placement within voxels [S1, unofficial].
- **Limitations:** Higher computational cost than single-sample methods [S1, unofficial]. Sensitive to coordinate normalization and clamping boundaries [S1, unofficial].

## Background
SRNO3D Query RGB is part of the SRNO3D (Super-Resolution Neural 3D) framework, which focuses on efficient neural radiance field representation and super-resolution [S1, unofficial]. The method was introduced to address the limitations of standard grid sampling in capturing high-frequency details in 3D feature spaces [S1, unofficial]. It builds on [Image Sampling via Grid Sample](15200-image-sampling-via-grid-sample.md) by incorporating volume-aware weighting [S1, unofficial].

## Sources
[S1] asheibanifard/EndtoEndCompression, https://github.com/asheibanifard/EndtoEndCompression, fetched 2026-10-27 (unofficial)
