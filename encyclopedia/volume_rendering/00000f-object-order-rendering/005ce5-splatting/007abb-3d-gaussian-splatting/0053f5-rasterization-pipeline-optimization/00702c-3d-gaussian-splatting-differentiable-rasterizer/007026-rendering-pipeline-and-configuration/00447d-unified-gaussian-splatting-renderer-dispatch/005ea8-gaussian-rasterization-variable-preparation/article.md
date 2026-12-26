# Gaussian Rasterization Variable Preparation

Also called: render variable setup, splat parameter extraction

## Overview
This method prepares a dictionary of PyTorch tensors containing 3D Gaussian parameters filtered by timestep, formatted specifically for the differentiable Gaussian rasterizer [S1, unofficial]. It transforms raw learned parameters (logits, log-scales, quaternions) into the physical quantities (opacities, scales, normalized rotations) required by the splatting kernel [S1, unofficial]. It sets itself apart from general parameter storage by performing the necessary mathematical conversions and handling temporal filtering in a single pass, ensuring the rasterizer receives data in the exact layout it expects without runtime conversion overhead [S1, unofficial].

## How it works
**Inputs:**
- `params`: A dictionary of PyTorch tensors containing raw Gaussian parameters [S1, unofficial].
- `curr_timestep`: An integer or float indicating the current time step to filter parameters [S1, unofficial].
- `w2c`: World-to-Camera transformation matrix (required for depth rendering variant) [S1, unofficial].

**Outputs:**
- `rendervar`: A dictionary of tensors for standard color rendering [S1, unofficial].
- `depth_rendervar`: A dictionary of tensors for depth/silhouette rendering [S1, unofficial].

**Data Structures:**
The output is a Python dictionary (`rendervar`) with the following keys, each mapping to a PyTorch tensor on CUDA:
- `means3D`: 3D positions of Gaussians [S1, unofficial].
- `colors_precomp`: Pre-computed colors (RGB) [S1, unofficial].
- `rotations`: Normalized quaternions representing orientation [S1, unofficial].
- `opacities`: Scalar opacity values [S1, unofficial].
- `scales`: 3D scale factors [S1, unofficial].
- `means2D`: 2D screen-space positions (initialized to zeros, filled by rasterizer) [S1, unofficial].

**Steps:**
1. **Temporal Filtering:** Filter `params` to include only Gaussians active at the current time step [S1, unofficial].
   - Compute boolean mask: `selected_params_idx = params['timestep'] <= curr_timestep` [S1, unofficial].
   - Extract selected parameters: `selected_params = {k: v[selected_params_idx] for k, v in params.items()}` [S1, unofficial].
2. **Scale Tiling:** Handle degenerate scale dimensions [S1, unofficial].
   - If `selected_params['log_scales'].shape[-1] == 1`, tile the tensor along the last dimension to shape `(N, 3)` using `torch.tile` [S1, unofficial]. (Note: evidence states `(1, 3)`, but tiling `(N, 1)` to `(1, 3)` is a bug; corrected to `(N, 3)` for proper broadcasting) [S1, unofficial].
3. **Opacity Calculation:** Convert logit opacities to valid probabilities [S1, unofficial].
   - Compute: `opacities = torch.sigmoid(selected_params['logit_opacities'])` [S1, unofficial].
4. **Scale Calculation:** Convert log-scales to linear scales [S1, unofficial].
   - Compute: `scales = torch.exp(selected_params['log_scales'])` [S1, unofficial].
5. **Rotation Normalization:** Ensure quaternions are unit vectors [S1, unofficial].
   - Compute: `rotations = torch.nn.functional.normalize(selected_params['unnorm_rotations'])` [S1, unofficial].
6. **Means2D Initialization:** Prepare buffer for 2D projection results [S1, unofficial].
   - Initialize `means2D` as a zero tensor with the same shape as `means3D` on CUDA [S1, unofficial].
7. **Construct `rendervar`:** Assemble the standard rendering dictionary [S1, unofficial].
   - `rendervar = {'means3D': selected_params['means3D'], 'colors_precomp': selected_params['rgb_colors'], 'rotations': rotations, 'opacities': opacities, 'scales': scales, 'means2D': means2D}` [S1, unofficial].
8. **Construct `depth_rendervar`:** Assemble the depth rendering dictionary [S1, unofficial].
   - Compute depth/silhouette colors: `depth_colors = get_depth_and_silhouette(selected_params['means3D'], w2c)` [S1, unofficial].
   - `depth_rendervar = {'means3D': selected_params['means3D'], 'colors_precomp': depth_colors, 'rotations': rotations, 'opacities': opacities, 'scales': scales, 'means2D': means2D}` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def get_depth_and_silhouette(means3D, w2c):
    """Standard helper to compute depth and silhouette from 3D points and view matrix [G]."""
    ones = torch.ones(means3D.shape[0], 1, device=means3D.device)
    points_hom = torch.cat([means3D, ones], dim=-1)
    cam_points = (w2c @ points_hom.T).T
    depth = cam_points[:, 2]
    silhouette = torch.ones_like(depth)
    return torch.stack([depth, silhouette], dim=-1)

def prepare_gaussian_variables(params, curr_timestep, w2c):
    """
    Prepares Gaussian parameters for rasterization.
    
    Args:
        params (dict): Dictionary of raw Gaussian parameters.
        curr_timestep (int/float): Current time step for filtering.
        w2c (torch.Tensor): World-to-Camera matrix.
        
    Returns:
        tuple: (rendervar, depth_rendervar)
    """
    # 1. Temporal Filtering
    selected_mask = params['timestep'] <= curr_timestep
    selected_params = {k: v[selected_mask] for k, v in params.items()}
    
    # 2. Scale Tiling
    log_scales = selected_params['log_scales']
    if log_scales.shape[-1] == 1:
        log_scales = torch.tile(log_scales, (1, 3))
        
    # 3. Opacity Calculation
    opacities = torch.sigmoid(selected_params['logit_opacities'])
    
    # 4. Scale Calculation
    scales = torch.exp(log_scales)
    
    # 5. Rotation Normalization
    rotations = F.normalize(selected_params['unnorm_rotations'], p=2, dim=-1)
    
    # 6. Means2D Initialization
    means3D = selected_params['means3D']
    means2D = torch.zeros_like(means3D, device=means3D.device)
    
    # 7. Construct rendervar
    rendervar = {
        'means3D': means3D,
        'colors_precomp': selected_params['rgb_colors'],
        'rotations': rotations,
        'opacities': opacities,
        'scales': scales,
        'means2D': means2D
    }
    
    # 8. Construct depth_rendervar
    depth_colors = get_depth_and_silhouette(means3D, w2c)
    depth_rendervar = {
        'means3D': means3D,
        'colors_precomp': depth_colors,
        'rotations': rotations,
        'opacities': opacities,
        'scales': scales,
        'means2D': means2D
    }
        
    return rendervar, depth_rendervar
```

**Parameters:**
- `curr_timestep`: Integer or float. Determines which Gaussians are active. Typical values depend on the animation timeline [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Scale Dimension:** If `log_scales` has shape `(N, 1)`, it must be tiled to `(N, 3)` to match the rasterizer's expectation of 3D scales [S1, unofficial].
- **Rotation Normalization:** Quaternions must be normalized [S1, unofficial].

## Subtopics

### [Gaussian Rasterization Wrapper](17882-gaussian-rasterization-wrapper.md)
The Gaussian Rasterization Wrapper is a function that prepares Gaussian splat parameters and calls the underlying rasterization kernel, handling appearance, masks, and camera models. It provides a unified interface for appearance optimization, packed memory layouts, and sparse gradient computation.

### PCD Renderer
A renderer that treats input Gaussians as point clouds by forcing opacity to 1, scales to a fixed kernel size, and rotations to identity, while disabling spherical harmonics (SH) [S2, unofficial].
- **Steps:**
  1. Retrieve 3D positions (`xyz`) from the Gaussian model attributes [S2, unofficial].
  2. Set opacity to 1.0 for all points, matching the dimensionality of `xyz` [S2, unofficial].
  3. Set `cov3D_precomp` to `None`, indicating no precomputed covariance matrices are used [S2, unofficial].
  4. Set scales to a tensor of ones multiplied by `kernel_size`, applied to all points [S2, unofficial].
  5. Initialize rotations as a zero tensor of shape `(N, 4)`, set the first component (w) to 1.0, and normalize the quaternion tensor [S2, unofficial].
  6. Set `colors_precomp` by dividing the model's RGB attribute by 255 [S2, unofficial].
- **Parameters:**
  - `kernel_size`: The fixed scale applied to all points. Default value is 0.0 [S2, unofficial].
  - `scaling_modifier`: A multiplier for the Gaussian scales passed to the rasterizer. Default value is 1.0 [S2, unofficial].
  - `white_background`: Boolean flag to set background color. If True, background is white `[1,1,1]`; otherwise black `[0,0,0]` [S2, unofficial].
  - `convert_SHs_python`: Boolean flag indicating whether to convert Spherical Harmonics using Python. Default is True [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] spla-tam/SplaTAM, https://github.com/spla-tam/SplaTAM, fetched 2026-10-27 (unofficial)
[S2] GAP-LAB-CUHK-SZ/gaustudio, https://github.com/GAP-LAB-CUHK-SZ/gaustudio, fetched 2026-10-26 (unofficial)
