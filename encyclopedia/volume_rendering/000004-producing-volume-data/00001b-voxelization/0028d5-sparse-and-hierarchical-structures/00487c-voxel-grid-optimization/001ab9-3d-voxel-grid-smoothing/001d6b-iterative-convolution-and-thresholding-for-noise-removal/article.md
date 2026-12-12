# Iterative Convolution and Thresholding for Noise Removal
Also called: Noise Removal via Iterative Convolution and Thresholding, Stray Voxel Removal
## Overview
This method removes scattered noise voxels from a 3D voxel grid by iteratively applying a convolution with a filled circle kernel and zeroing out voxels whose convolved output falls below a specified threshold [S1, unofficial]. It is designed to clean up sparse representations where isolated, erroneous voxels degrade rendering quality [S1, unofficial]. Unlike [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md), which averages values, this method acts as a binary masker, preserving the original values of voxels that survive the threshold while eliminating outliers [S1, unofficial]. It differs from [NxNxN Cube Filter for Gradient Smoothing](864-nxnxn-cube-filter-for-gradient-smoothing.md) by using a circular kernel and a thresholding step rather than a gradient-based smoothing pass [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: `grid_cells`, a 3D tensor representing the voxel grid, where the last channel (alpha channel) contains the scalar values to be filtered [S1, unofficial].
- Output: The modified `grid_cells` tensor with noise voxels set to zero [S1, unofficial].

**Data Structures:**
- `grid_cells`: A 3D grid of values. The algorithm operates specifically on the alpha channel (the last dimension) [S1, unofficial].
- `kernel`: A 3D tensor representing a filled circle (sphere) kernel [S1, unofficial].

**Parameters:**
- `kernel_size`: The spatial extent of the kernel (e.g., $3 \times 3 \times 3$). Default: 3 [S1, unofficial].
- `radius`: The radius of the filled circle/sphere within the kernel. Default: 1.0 [S1, unofficial].
- `threshold`: The minimum value for a voxel to be retained after convolution. Voxels below this are zeroed. Default: 2 [S1, unofficial].
- `repeats`: The number of iterative passes. Default: 20 [S1, unofficial].

**Steps:**
1. **Kernel Generation**: Generate a 3D filled circle kernel of size `kernel_size` with the specified `radius` [S1, unofficial]. The kernel value at indices $(i, j, k)$ is $K_{i,j,k} = 1$ if $(i-c)^2 + (j-c)^2 + (k-c)^2 \le r^2$, else $0$, where $c = \lfloor \text{kernel\_size}/2 \rfloor$ and $r = \text{radius}$ [S1, unofficial].
2. **Normalization**: Normalize the kernel by dividing all elements by the kernel's maximum value [S1, unofficial].
3. **Iteration**: For each repeat from 1 to `repeats`:
    a. **Convolution**: Apply 3D convolution to the alpha channel of `grid_cells` using the normalized kernel with 'same' padding [S1, unofficial].
    b. **Thresholding**: Zero out all grid cells where the convolved output is less than the `threshold` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def iterative_convolution_thresholding(grid_cells, kernel_size=3, radius=1.0, threshold=2.0, repeats=20):
    # Step 1: Generate 3D filled circle kernel
    coords = torch.arange(kernel_size)
    x, y, z = torch.meshgrid(coords, coords, coords, indexing='ij')
    center = kernel_size // 2
    dist_sq = (x - center)**2 + (y - center)**2 + (z - center)**2
    weights = (dist_sq <= radius**2).float()

    # Step 2: Normalize kernel
    weights /= weights.max()

    # Prepare for 3D convolution: (out_channels, in_channels, depth, height, width)
    weights = weights.unsqueeze(0).unsqueeze(0)

    # Extract alpha channel (last channel) and add batch/channel dims
    alpha_input = grid_cells[..., -1].unsqueeze(0).unsqueeze(0)

    # Step 3: Iterate
    for _ in range(repeats):
        # Apply 3D convolution with 'same' padding
        conv_out = F.conv3d(alpha_input, weights, padding='same')
        # Remove batch and channel dimensions to match grid spatial shape
        output = conv_out[0, 0]

        # Thresholding: zero out voxels below threshold
        grid_cells[..., -1][output < threshold] = 0

        # Update alpha_input for the next iteration
        alpha_input = grid_cells[..., -1].unsqueeze(0).unsqueeze(0)

    return grid_cells
```

**Edge Cases and Pitfalls:**
- **Precision**: The threshold value is absolute. The sources do not specify behavior for scaled inputs [S1, unofficial].
- **Boundaries**: 'Same' padding ensures that boundary voxels are processed correctly, but the kernel's effective support may be truncated at the grid edges [S1, unofficial].
- **Degenerate Input**: If all voxels are below the threshold, the entire grid becomes zero [S1, unofficial].
- **Kernel Initialization**: If the kernel maximum is zero, division fails; guard against empty or zero-valued kernels [G].

## Subtopics

### [Foreground Selection with Cleanup](11591-foreground-selection-with-cleanup.md)
Foreground Selection with Cleanup isolates foreground voxels from background air and noise, producing a binary mask. It builds on [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md) and serves as a preprocessing step for [Mask Cleaning (Speckle Kill and Grow)](20201-mask-cleaning-speckle-kill-and-grow.md) [G].

### Variance-based artifact removal
Variance-based artifact removal removes false skin voxels caused by metallic streaking artifacts by selecting voxels with high local variance, as real skin exhibits higher variance than the slowly varying surroundings of metal artifacts [S2, unofficial]. It computes local variance for each voxel using a spherical neighborhood (radius 2.0 voxels) and selects voxels exceeding a high-variance threshold to filter out artifacts [S2, unofficial]. This method is distinct from the iterative convolution approach as it relies on statistical variance rather than convolutional smoothing [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Effective at removing isolated noise voxels [S1, unofficial].
- Limitations: Requires tuning of the threshold and number of iterations [S1, unofficial].

**When to Use:**
- Use when dealing with sparse voxel grids containing scattered noise [S1, unofficial].

**When Not to Use:**
- Do not use when preserving fine details is critical, as the thresholding may remove valid low-value voxels [S1, unofficial].

## Background
The method was introduced in the context of Plenoxels, a sparse representation for neural radiance fields [S1, unofficial]. It is used to clean up the voxel grid before rendering [S1, unofficial]. The variance-based variant was proposed in the context of multi-dimensional transfer function design for volume visualization, specifically to handle metallic streaking artifacts in medical imaging [S2, unofficial].

## Sources
[S1] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S2] Multi-Dimensional Transfer Function Design Using Sorted Histograms, https://doi.org/10.2312/vg/vg06/001-008, fetched 2026-10-26 (unofficial)
