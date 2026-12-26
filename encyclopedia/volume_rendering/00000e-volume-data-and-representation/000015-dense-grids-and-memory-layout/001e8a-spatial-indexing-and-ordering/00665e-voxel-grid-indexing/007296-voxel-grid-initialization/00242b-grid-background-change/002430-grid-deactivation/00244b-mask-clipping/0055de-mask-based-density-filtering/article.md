# Mask-based Density Filtering

Also called: Density Disk Function, Segmentation to Density Conversion

## Overview
Mask-based Density Filtering modifies a volumetric density distribution by applying a spatial mask to remove or zero out density in specific regions, effectively shaping the volume [S1, unofficial]. Unlike [Bounding Box Clipping](4643-bounding-box-clipping.md), which restricts data to a geometric axis-aligned volume, this method uses a binary mask grid to define active regions for density retention [S2, unofficial].

## How it works
**Inputs:**
1. `density_grid`: A 3D grid of density values (float) [S2, unofficial].
2. `seg_mask_grid`: A 3D grid of segmentation labels (integers) or binary values, where multi-object labels cannot be applied directly without specifying a target label [S2, unofficial].

**Outputs:**
1. `filtered_density_grid`: A 3D grid with the same shape as `density_grid`, where values are zeroed out or clamped where the mask is inactive [S2, unofficial].

**Data Structures:**
- `density_grid`: Array of floats, same shape as input [S2, unofficial].
- `mask_grid`: Array of floats, same shape as `seg_mask_grid` (typically `(D, 1, W)` due to the `shape[1] == 1` constraint) [S2, unofficial].

**Steps:**
1. Initialize `mask_grid` as zeros with the same shape as `seg_mask_grid` [S2, unofficial].
2. Set `mask_grid` values to 1 where `seg_mask_grid` is greater than 0 [S2, unofficial]. If a specific label is required, set `mask_grid` values to 1 where `seg_mask_grid` equals the target label, else 0 [S4, unofficial].
3. Multiply `density_grid` by `mask_grid` to apply the filter [S2, unofficial].
4. Set `density_grid` values to `-1e7` where the mask is inactive to distinguish filtered regions [S2, unofficial].

**Formulas:**
- Binary mask generation: $M_{binary}[i,j,k] = 1 \text{ if } M_{seg}[i,j,k] > 0 \text{ else } 0$ [S2, unofficial].
- Label-specific mask: $M_{binary}[i,j,k] = 1 \text{ if } M_{seg}[i,j,k] = \text{label} \text{ else } 0$ [S4, unofficial].
- Density application: $D_{filtered}[i,j,k] = D_{input}[i,j,k] \times M_{binary}[i,j,k]$ [S2, unofficial].

**Parameters:**
- `target_label`: `uint32` value to isolate from a segmentation grid [S4, unofficial].
- `background_clamp`: Value set to inactive voxels, typically `-1e7` [S2, unofficial].

**Edge Cases and Pitfalls:**
- The implementation asserts that `seg_mask_grid` has `shape[1] == 1` if it is a 2D mask projected into 3D, or implies a 3D mask [S2, unofficial].
- Multi-object segmentation labels cannot be applied directly to the density grid without specifying a `target_label` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mask_based_density_filtering(density_grid, seg_mask_grid, target_label=None):
    """
    Filters density grid based on a segmentation mask grid.
    Args:
        density_grid: 3D list of floats (D, H, W)
        seg_mask_grid: 3D list of ints (D, H, W) containing segmentation labels
        target_label: Optional uint32 label to isolate. If None, any non-zero label is active.
    Returns:
        filtered_density_grid: 3D list of floats
    """
    D, H, W = len(seg_mask_grid), len(seg_mask_grid[0]), len(seg_mask_grid[0][0])
    
    # Step 1: Create binary mask
    mask_grid = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for d in range(D):
        for h in range(H):
            for w in range(W):
                val = seg_mask_grid[d][h][w]
                if target_label is not None:
                    mask_grid[d][h][w] = 1.0 if val == target_label else 0.0
                else:
                    mask_grid[d][h][w] = 1.0 if val > 0 else 0.0
                    
    # Step 2: Apply mask to density
    filtered_density = [[[density_grid[d][h][w] * mask_grid[d][h][w] 
                          for w in range(W)] for h in range(H)] for d in range(D)]
    
    # Step 3: Background clamping
    for d in range(D):
        for h in range(H):
            for w in range(W):
                if mask_grid[d][h][w] == 0.0:
                    filtered_density[d][h][w] = -1e7
                    
    return filtered_density
```

## Subtopics

### Mask-guided Voxel Filtering
A variant used in sparse-view X-ray reconstruction (e.g., LINGO framework) that filters voxel-space points based on X-ray image projections [S3, unofficial]. It uses Otsu's method to determine high-density thresholds ($T_{oh} = \text{Otsu}(I_o)$) and low thresholds ($T_{ol}$) to generate binary masks $M^l_{I_o}$ and $M^h_{I_o}$ for each view $I_o$ [S3, unofficial]. Voxel points $P_V$ are projected to image space $P^I_o = \text{floor}(\text{clip}(M_o P_V))$ and retained only if they fall within the mask regions [S3, unofficial]. High-density regions are further refined by local interpolation to increase voxel resolution [S3, unofficial]. Parameters include voxel resolution $V_d = (V_1, V_2, V_3)$ containing $N = V_1 \times V_2 \times V_3$ points [S3, unofficial].

### Binary Masking
A specific application where the mask is generated by isolating a single integer label value from a segmentation grid [S4, unofficial]. It iterates over voxel data, setting mask values to 1 if the voxel value equals a specific `label` (uint32), and 0 otherwise [S4, unofficial]. This is often used as a preprocessing step before marching cubes or density filtering to isolate specific anatomical or structural components [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Allows for complex, non-geometric selection of volume data [S1, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** When specific semantic regions need to be isolated from a dense volume [S2, unofficial]. It is also used when initializing Gaussian splats based on X-ray projections [S3, unofficial].
- **When not to use:** Not given in the sources. [G]

## Background
The concept of "Density Disk Function" was demonstrated in a volume rendering project to shape spherical volumes into disks by chopping off top and bottom regions, ensuring ray tracing compatibility [S1, unofficial]. The technique of converting segmentation masks to density filters is implemented in tools like SegmentAnythingin3D, where SAM-generated masks are applied to density grids for 3D reconstruction [S2, unofficial]. In the context of 3D Gaussian Splatting from X-rays, mask-guided filtering is used for robust initialization by suppressing background noise and focusing on high-density structures [S3, unofficial]. Binary masking for label isolation is a standard operation in medical image processing pipelines, such as those in meshconverter, to prepare voxel grids for surface extraction [S4, unofficial].

## Sources
[S1] Volume Rendering Final Project (Longer), https://www.youtube.com/watch?v=j4tECzsy0CE, fetched 2026-10-27 (unofficial)
[S2] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
[S3] LINGO: Latent Initialization and Gradient Optimization for Sparse-view X-ray Novel View Synthesis and CT Reconstruction with 3D Gaussian Splatting, https://arxiv.org/abs/2609.22849, fetched 2026-10-27 (unofficial)
[S4] neurodata/meshconverter, https://github.com/neurodata/meshconverter, fetched 2026-10-28 (unofficial)
