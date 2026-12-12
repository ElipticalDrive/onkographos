# Total Variation Loss

Also called: Bilateral Grid Total Variation Loss, TVLoss, Total Variation Loss for Bilateral Grids

## Overview
Total Variation (TV) Loss is a regularization constraint applied to explicit feature volumes or bilateral grid parameters to enforce spatial smoothness in learned radiance fields [S1, S3, S5, S6, unofficial]. It penalizes large variations between adjacent elements in the grid tensors, encouraging smooth color transformations and reducing noise [S3, S6, unofficial]. It is distinct from photometric reconstruction losses by acting as a prior on the latent representation rather than the rendered output, and differs from Eikonal losses by operating on discrete grid values rather than continuous field gradients [S1, S9954-numerical-gradient-eikonal-loss.md, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A multi-dimensional tensor $x$ representing bilateral grid parameters or feature volumes, with shape $(B, C, \dots)$, where $B$ is the batch size and $C$ is the channel size [S2, S6, unofficial].
- Output: A scalar loss value representing the total variation, averaged over the batch [S2, S5, unofficial].

**Data Structures:**
- The bilateral grid is typically a 4D tensor with dimensions corresponding to appearance groups, color channels, and spatial dimensions (height, width) [S4, S7, unofficial].
- Indices for adjacent elements are created using `arange` to select elements at $j$ and $j-1$ along each spatial dimension [S2, S5, unofficial].

**Steps:**
1. Initialize the total variation accumulator $tv = 0$ [S2, unofficial].
2. Determine the batch size $B$ from the input tensor $x$ [S7, unofficial].
3. Iterate over each spatial dimension $i$ from index 2 to $D$ (the number of dimensions in $x$), skipping the batch ($0$) and channel ($1$) dimensions [S2, S5, unofficial].
4. For each dimension $i$:
   a. Let $n_{res}$ be the size of dimension $i$ [S2, unofficial].
   b. Create index vectors $idx1 = [1, \dots, n_{res}-1]$ and $idx2 = [0, \dots, n_{res}-2]$ [S5, unofficial].
   c. Select adjacent elements: $x_1 = x[..., idx1]$ and $x_2 = x[..., idx2]$ along dimension $i$ [S5, unofficial].
   d. Calculate the count of elements in the spatial dimensions excluding the batch and channel dimensions: $count = \prod_{j=1}^{D-1} size_j$ [S5, unofficial]. In implementation, this is often computed as the product of sizes of all dimensions except the first (batch) [S2, unofficial].
   e. Compute the squared difference between adjacent elements: $diff = (x_1 - x_2)^2$ [S2, unofficial].
   f. Accumulate the normalized squared difference: $tv \leftarrow tv + \frac{\sum diff}{count}$ [S2, S5, unofficial].
5. Normalize the total variation by the batch size: $L_{TV} = \frac{tv}{B}$ [S2, S5, unofficial].
6. If the loss is applied to multiple bilateral grids in a model, sum the individual TV losses and multiply by a configuration multiplier $config.bilgrid\_tv\_loss\_mult$ [S3, S5, unofficial].
7. The final weighted loss is often scaled by a weight parameter $TVLoss\_weight$ (default 1.0 or 10.0 depending on implementation) [S7, S4, unofficial].

**Formulas:**
The total variation loss for a tensor $x$ is defined as [S3, S5, unofficial]:
$$ L_{TV} = \frac{1}{B} \sum_{i=2}^{D} \frac{\sum_{j} (x_{..., j+1, ...} - x_{..., j, ...})^2}{N_i} $$
Where:
- $B$ is the batch size.
- $D$ is the number of dimensions in the tensor.
- $N_i$ is the number of elements in dimension $i$ excluding batch and channel dimensions (i.e., $count$) [S3, S5, unofficial].
- The summation $\sum_{j}$ represents the sum over all adjacent pairs along dimension $i$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    """
    Computes the total variation regularization term on a multi-dimensional tensor.
    
    Args:
        x: Input tensor of shape (B, C, ...), where B is batch size and C is channel size.
        
    Returns:
        Scalar tensor representing the average total variation loss over the batch.
    """
    batch_size = x.shape[0]
    tv = 0.0
    
    # Iterate over spatial dimensions (skip batch dim 0 and channel dim 1)
    for i in range(2, len(x.shape)):
        n_res = x.shape[i]
        
        # Create indices for adjacent elements
        idx1 = torch.arange(1, n_res, device=x.device)
        idx2 = torch.arange(0, n_res - 1, device=x.device)
        
        # Select adjacent elements along dimension i
        x1 = x.index_select(i, idx1)
        x2 = x.index_select(i, idx2)
        
        # Calculate count of elements in spatial dimensions excluding batch
        # Product of sizes of all dimensions except the first (batch)
        count = 1.0
        for dim_size in x.shape[1:]:
            count *= dim_size
        # Ensure count is at least 1 to avoid division by zero
        count = max(count, 1.0)
        
        # Accumulate squared differences normalized by count
        tv += torch.pow(x1 - x2, 2).sum() / count
        
    # Normalize by batch size
    return tv / batch_size

def compute_bilateral_grid_tv_loss(model, config) -> torch.Tensor:
    """
    Computes the total variation loss over all bilateral grids in a model.
    
    Args:
        model: Model object containing a list of bilateral grids.
        config: Configuration object containing bilgrid_tv_loss_mult.
        
    Returns:
        Weighted total variation loss.
    """
    total_loss = 0.0
    for bil_grid in model.bil_grids:
        # Compute TV loss for the grid tensor
        grid_tv = total_variation_loss(bil_grid.grids)
        # Multiply by configuration multiplier and add to total
        total_loss += config.bilgrid_tv_loss_mult * grid_tv
    return total_loss
```

**Parameters:**
- `config.bilgrid_tv_loss_mult`: Weight multiplier for the bilateral grid TV loss term [S5, S6, unofficial].
- `TVLoss_weight`: Weight multiplier for the loss, default value 1.0 [S7, unofficial]. In some implementations (e.g., Gaussian-Splatting-Lightning), `tv_loss_weight` is set to 10.0 [S4, unofficial].
- `grid_x`, `grid_y`, `grid_w`: Spatial dimensions of the bilateral grid. Typical values are 16, 16, and 8 respectively [S4, unofficial].
- `fused`: Boolean flag to use fused bilateral grid operations for performance [S4, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If a spatial dimension has size 1, the range of adjacent indices is empty, and the count calculation must handle this to avoid division by zero [S7, unofficial]. The implementation should ensure `count` is at least 1.0 [S6, unofficial].
- **Precision:** Use of `torch.pow` and summation can lead to precision issues with very large tensors; however, normalization by count helps stabilize gradients [S2, S7, unofficial].
- **Boundary Conditions:** The loss naturally handles boundaries by only considering existing adjacent pairs, effectively applying a one-sided difference at the edges [S2, S5, unofficial].

## Subtopics

### Color-Aware Voxel Smoothness (CAVS)
A regularization loss that uses activated color values to guide the Total Variation (TV) loss on the density voxel grid, leveraging the correlation between density and color changes [S8]. It combines standard TV losses on feature and density grids with a color-aware term $L_{CATV}$ that weights the density smoothness by the activated color features [S8]. It is chosen when explicit voxel grids are used and strong correlation between density and color boundaries needs to be enforced to reduce artifacts [S8]. See [Color-Aware Voxel Smoothness](color-aware-voxel-smoothness.md) for details.

## Operating characteristics
**Time and Memory Complexity:**
- Time Complexity: $O(N \cdot D)$, where $N$ is the total number of elements in the grid tensor and $D$ is the number of spatial dimensions [S2, S5, unofficial]. The operation involves iterating over spatial dimensions and computing differences for adjacent elements.
- Memory Complexity: $O(N)$ for storing the input tensor and intermediate tensors for differences [S2, unofficial].

**Measured Performance:**
- Performance depends on the hardware and resolution of the bilateral grid. Fused implementations (e.g., `fused_bilagrid`) can significantly speed up computation compared to standard PyTorch operations [S4, S6, unofficial].
- Typical grid sizes (e.g., 16x16x8) result in manageable computational overhead during training [S4, unofficial].

**Scaling:**
- The loss scales linearly with the number of bilateral grids in the model and the size of each grid [S5, unofficial].
- Batch size normalization ensures the loss magnitude is consistent across different batch sizes [S2, S5, unofficial].

**Strengths and Limitations:**
- **Strengths:** Effective at enforcing smoothness in latent representations, reducing noise and artifacts in rendered images [S1, S3, unofficial]. Simple to implement and integrate into existing optimization pipelines [S6, unofficial].
- **Limitations:** May oversmooth fine details if the weight is too high [S1, unofficial]. Computationally expensive for very large voxel grids if not optimized (e.g., CAVS uses CUDA kernels for speed) [S8].

**When to Use:**
- Use when training explicit radiance fields or bilateral grids that require spatial smoothness priors [S1, S3, unofficial].
- Use when dealing with noisy or sparse input data where regularization is crucial [S1, unofficial].

**When Not to Use:**
- Avoid if the scene contains high-frequency details that might be smoothed out [S1, unofficial].
- Avoid if computational resources are severely limited and the overhead of TV loss is prohibitive [S8].

## Background
Total Variation Loss originated from image processing and denoising literature, specifically the Rudin-Osher-Fatemi (ROF) model [S8]. It has been widely adopted in recent radiance field optimization methods to regularize explicit feature volumes and bilateral grids [S1, S3, S5, unofficial]. Key papers include PDRF (Progressively Deblurring Radiance Field) which applies TV constraints to feature volumes [S1, unofficial], and GS-Scale which uses TV loss on bilateral grids for color correction [S6, unofficial]. The Color-Aware Voxel Smoothness (CAVS) variant was introduced in VGOS to better align density and color smoothness [S8].

## Sources
[S1] PDRF: Progressively Deblurring Radiance Field for Fast and Robust Scene Reconstruction from Blurry Images, https://doi.org/10.48550/arxiv.2208.08049, fetched 2026-10-26 (unofficial)
[S2] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S3] nerfstudio-project/gsplat, https://github.com/nerfstudio-project/gsplat, fetched 2026-10-27 (unofficial)
[S4] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S5] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S6] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S7] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S8] VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs, https://doi.org/10.24963/ijcai.2023/157, fetched 2026-10-26
