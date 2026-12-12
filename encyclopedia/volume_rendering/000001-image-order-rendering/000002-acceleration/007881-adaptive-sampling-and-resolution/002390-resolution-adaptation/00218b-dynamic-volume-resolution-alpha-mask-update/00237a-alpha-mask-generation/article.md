# Alpha Mask Generation

Also called: Density Thresholding, TensorBase Alpha Mask Update, Alpha Mask Update & Volume Resolution Adjustment, Dense Alpha Mask Generation, getDenseAlpha, updateAlphaMask

## Overview
Alpha Mask Generation creates a binary occupancy grid from a dense density field to prune empty space and enable adaptive volume resolution [S3, S1, unofficial]. It differs from sibling methods by explicitly combining density thresholding with spatial smoothing (max pooling) to define a tight Axis-Aligned Bounding Box (AABB) for the active volume, whereas alternatives like Seeding Mask Computation rely on rendering errors or geometric edges [S4, unofficial].

## How it works
**Inputs:**
- Dense density field (implicit or explicit tensor) [S1, S3, unofficial].
- Current AABB bounds (`self.aabb[0]`, `self.aabb[1]`) [S1, unofficial].
- Current resolution `reso_cur` (tuple of 3 integers) [S1, unofficial].
- Threshold `alphaMask_thres` (float) [S3, unofficial].
- Grid resolution `gridSize` (tuple of 3 integers, default `(200, 200, 200)`) [S3, unofficial].
- Iteration counter and update schedule `update_AlphaMask_list` [S1, unofficial].

**Outputs:**
- `AlphaGridMask` object containing the binary mask and the new AABB bounds [S1, S3, unofficial].

**Data Structures:**
- `AlphaGridMask`: A container holding the binary mask tensor and bounding box coordinates [S1, S3, unofficial].
- Mask Tensor: 3D grid of shape `(gridSize[0], gridSize[1], gridSize[2])` [S3, unofficial].

**Steps:**
1. **Initialization Check**: If the current iteration is not in `update_AlphaMask_list`, skip generation [S1, unofficial]. If the current voxel count `reso_cur[0] * reso_cur[1] * reso_cur[2]` is less than $256^3$, set `reso_mask = reso_cur` [S1, unofficial]. Otherwise, set `reso_mask = gridSize` [S3, unofficial].
2. **Coordinate Grid Generation**: Generate a 3D grid of normalized coordinates $(u, v, w)$ ranging from 0 to 1 using `torch.meshgrid` with resolution `reso_mask` [S1, unofficial].
3. **World Space Mapping**: Map normalized coordinates to world space `dense_xyz` using linear interpolation between `self.aabb[0]` and `self.aabb[1]` [S1, unofficial].
4. **Alpha Computation**: Iterate over the first dimension of the grid to compute alpha values for each slice using `self.compute_alpha` [S1, unofficial]. This queries the density field and converts density to alpha [S3, unofficial].
5. **Smoothing (Pass 1)**: Apply 3D max pooling with kernel size 3 and padding 1 to smooth the alpha mask [S3, unofficial].
6. **Smoothing (Pass 2)**: Apply 3D max pooling with kernel size 5 and padding 2 to further smooth the mask [S1, unofficial].
7. **Thresholding**: Binarize alpha values. Set voxel to 1 if $\alpha \ge \text{alphaMask\_thres}$, else 0 [S3, unofficial].
8. **AABB Recalculation**: Calculate the new AABB bounds based on the min and max coordinates of voxels where $\alpha > 0.5$ [S1, S3, unofficial].
9. **Object Creation**: Create and return an `AlphaGridMask` object containing the thresholded alpha mask and the new AABB [S1, S3, unofficial].

**Parameters:**
- `alphaMask_thres`: Threshold for binarizing alpha values. Values $\ge$ this become 1, $<$ this become 0 [S3, unofficial].
- `gridSize`: Resolution of the alpha mask grid. Default: `(200, 200, 200)` [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Empty Space**: If no voxels exceed the threshold, the new AABB may become invalid or degenerate. Guard against an empty mask by returning the current AABB or raising an error [G].
- **Precision**: Floating point errors in density-to-alpha conversion may cause boundary instability. Max pooling mitigates high-frequency noise [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def generate_alpha_mask(density_field, aabb_min, aabb_max, reso_cur, gridSize=(200, 200, 200), alphaMask_thres=0.01, current_iter=0, update_AlphaMask_list=None):
    """
    Generates an alpha mask from the dense density field.
    
    Args:
        density_field: Callable or tensor providing density values at 3D coordinates.
        aabb_min: Tensor (3,), minimum bounds of current AABB.
        aabb_max: Tensor (3,), maximum bounds of current AABB.
        reso_cur: Tuple (int, int, int), current resolution.
        gridSize: Tuple (int, int, int), resolution for the mask grid.
        alphaMask_thres: Float, threshold for binarization.
        current_iter: Int, current training iteration.
        update_AlphaMask_list: List of ints, iterations when mask update is triggered.
        
    Returns:
        mask: Tensor (H, W, D), binary mask.
        new_aabb_min: Tensor (3,), new minimum bounds.
        new_aabb_max: Tensor (3,), new maximum bounds.
    """
    if update_AlphaMask_list is None:
        update_AlphaMask_list = []
    if current_iter not in update_AlphaMask_list:
        # Not scheduled for update; return current bounds with zero mask
        return torch.zeros(1), aabb_min, aabb_max

    # Step 1: Determine resolution
    current_voxels = reso_cur[0] * reso_cur[1] * reso_cur[2]
    if current_voxels < 256**3:
        reso_mask = reso_cur
    else:
        reso_mask = gridSize
        
    H, W, D = reso_mask
    
    # Step 2: Generate normalized coordinates
    u = torch.linspace(0, 1, W)
    v = torch.linspace(0, 1, H)
    w = torch.linspace(0, 1, D)
    u_grid, v_grid, w_grid = torch.meshgrid(u, v, w, indexing='ij')
    coords_norm = torch.stack([u_grid, v_grid, w_grid], dim=-1)  # (H, W, D, 3)
    
    # Step 3: Map to world space
    dense_xyz = aabb_min + (aabb_max - aabb_min) * coords_norm  # (H, W, D, 3)
    
    # Step 4: Compute alpha values
    points = dense_xyz.view(-1, 3)
    densities = density_field(points)  # Shape: (H*W*D,)
    densities = densities.view(H, W, D)
    
    # Convert density to alpha using standard volume rendering approximation [G]
    step_size = 1.0 / max(H, W, D)
    alpha_values = 1.0 - torch.exp(-densities * step_size)
    
    # Step 5: Smooth with kernel 3, padding 1
    alpha_3d = alpha_values.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W, D)
    alpha_smoothed = F.max_pool3d(alpha_3d, kernel_size=3, stride=1, padding=1)
    alpha_smoothed = alpha_smoothed.squeeze(0).squeeze(0)
    
    # Step 6: Smooth with kernel 5, padding 2
    alpha_smoothed = F.max_pool3d(alpha_smoothed.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0).squeeze(0)
    
    # Step 7: Threshold
    mask = (alpha_smoothed >= alphaMask_thres).float()  # Binary mask
    
    # Step 8: Calculate new AABB
    indices = torch.nonzero(mask, as_tuple=True)
    
    if len(indices[0]) == 0:
        # Edge case: No active voxels. Return current AABB [G].
        return mask, aabb_min, aabb_max
        
    # Get min and max normalized coordinates of active voxels
    min_u = indices[0].min() / (H - 1)
    max_u = indices[0].max() / (H - 1)
    min_v = indices[1].min() / (W - 1)
    max_v = indices[1].max() / (W - 1)
    min_w = indices[2].min() / (D - 1)
    max_w = indices[2].max() / (D - 1)
    
    # Map back to world space
    new_aabb_min = aabb_min + (aabb_max - aabb_min) * torch.tensor([min_u, min_v, min_w])
    new_aabb_max = aabb_min + (aabb_max - aabb_min) * torch.tensor([max_u, max_v, max_w])
    
    return mask, new_aabb_min, new_aabb_max
```

## Subtopics

### Seeding Mask Computation
A variant used in Gaussian SLAM contexts where the mask is derived from rendering errors rather than density thresholding [S4, unofficial]. It computes a mask by comparing rendered alpha and depth against ground truth, identifying regions with high depth error or low alpha confidence [S4, unofficial]. It uses `alpha_thre` for alpha comparison and a depth error threshold defined as $40 \times \text{median}(\text{depth\_error})$ [S4, unofficial]. The final seeding mask combines the alpha mask and depth error mask using logical OR: $\text{seeding\_mask} = \text{alpha\_mask} \lor \text{depth\_error\_mask}$ [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
Alpha Mask Generation is used in neural radiance fields and volume rendering to manage computational resources by focusing on active regions [S1, S3, unofficial]. It serves as a key component in dynamic resolution adjustment pipelines within implementations like Collaborative Neural Radiance Fields and TensoRF variants [S1, S3, unofficial]. The method leverages the sparsity of natural scenes to reduce the effective volume of computation [S3, unofficial].

## Sources
[S1] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S2] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S3] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S4] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
