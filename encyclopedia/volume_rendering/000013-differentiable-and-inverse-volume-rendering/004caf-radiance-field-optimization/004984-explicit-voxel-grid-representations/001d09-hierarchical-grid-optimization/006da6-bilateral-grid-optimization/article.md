# Bilateral Grid Optimization

Also called: Bilagrid, Bilateral Grid Processing, Bilateral Grid Training, Learnable Bilateral Grid

## Overview
Bilateral Grid Optimization is a post-processing technique that refines rendered images or depth maps by optimizing a learnable bilateral grid [S1, S2, unofficial]. It is distinguished from sibling methods like [PlenOctree Optimization](1291-plenoctree-optimization.md) and [Sparse Voxel Grid Optimization](2568-sparse-voxel-grid-optimization.md) by its reliance on a differentiable, grid-based parameterization of the refinement operator rather than direct optimization of scene geometry or radiance fields [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A rendered image or depth map $\mathbf{I}$ (or $\mathbf{D}$), and a bilateral grid $\mathbf{G}$ of dimensions $(grid\_X, grid\_Y, grid\_W)$ [S1, S2, unofficial].
- **Output:** A refined image $\hat{\mathbf{I}}$ and the optimized grid parameters $\mathbf{G}$ [S1, S2, unofficial].

**Data Structures:**
The bilateral grid $\mathbf{G}$ is a 3D tensor of shape $(grid\_X, grid\_Y, grid\_W)$ [S1, S2, unofficial]. It is initialized with zeros or identity and optimized via gradient descent [S1, S2, unofficial].

**Numbered Steps:**
1. **Initialization:** Initialize the bilateral grid $\mathbf{G}$ with shape $(grid\_X, grid\_Y, grid\_W)$ [S1, S2, unofficial].
2. **Mapping:** Map each pixel's spatial coordinates and feature value (e.g., depth) to a location in the bilateral grid [S1, S2, unofficial].
3. **Slicing:** Extract the relevant weights from the grid $\mathbf{G}$ at the mapped location [S1, unofficial].
4. **Filtering:** Apply a linear combination of the grid weights to the input pixel value to produce the refined output [S1, S2, unofficial].
5. **Loss Computation:** Compute the total variation (TV) loss on the grid $\mathbf{G}$ to enforce smoothness [S1, unofficial].
6. **Optimization:** Update the grid parameters $\mathbf{G}$ using an optimizer with a warmup and exponential decay schedule [S1, S2, unofficial].

**Formulas:**
The refined color $\hat{C}$ for a pixel is computed by slicing the bilateral grid [S1, S2, unofficial]:
$$
\hat{C} = \text{Slice}(\mathbf{G}, u, v, f)
$$
where $u, v$ are spatial coordinates and $f$ is the feature value (e.g., depth) [S1, S2, unofficial].

The total variation loss is defined as [S1, unofficial]:
$$
\mathcal{L}_{TV} = \sum_{i,j,k} \left( |G_{i+1,j,k} - G_{i,j,k}| + |G_{i,j+1,k} - G_{i,j,k}| + |G_{i,j,k+1} - G_{i,j,k}| \right)
$$
The total loss is [S1, unofficial]:
$$
\mathcal{L} = \mathcal{L}_{TV} \times \text{tv\_loss\_weight}
$$

**Parameters:**
- $grid\_X, grid\_Y$: Spatial dimensions, default 16 [S1, unofficial].
- $grid\_W$: Feature dimension, default 8 [S1, unofficial].
- $lr\_init$: Initial learning rate, default $2 \times 10^{-3}$ [S1, unofficial].
- $lr\_final\_factor$: Final LR factor, default 0.01 [S1, unofficial].
- $max\_steps$: Maximum optimization steps, default 30,000 [S1, unofficial].
- $tv\_loss\_weight$: TV loss weight, default 10 [S1, unofficial].
- $fused$: Boolean flag for CUDA kernel usage [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Use fused CUDA kernels for performance if available [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class BilateralGridOptimizer:
    def __init__(self, grid_shape, lr_init, max_steps, tv_loss_weight, fused):
        self.grid_shape = grid_shape
        self.lr_init = lr_init
        self.max_steps = max_steps
        self.tv_loss_weight = tv_loss_weight
        self.fused = fused
        self.grid = nn.Parameter(torch.zeros(grid_shape))
        self.optimizer = torch.optim.Adam([self.grid], lr=lr_init)
        self.scheduler = torch.optim.lr_scheduler.ChainedScheduler([
            torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=0.01, total_iters=1000),
            torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.01 ** (1.0 / max_steps))
        ])

    def slice(self, u, v, f):
        # Sources import slice from fused_bilagrid or internal.utils.lib_bilagrid [S1, unofficial].
        # The step performs differentiable trilinear interpolation on the 3D grid [G].
        # Implementation omitted as it is provided by the cited repositories.
        raise NotImplementedError("Grid slicing logic is provided by fused_bilagrid or lib_bilagrid [S1, unofficial].")

    def total_variation_loss(self):
        # Computes the sum of absolute differences along each dimension [S1, unofficial].
        diff_i = torch.diff(self.grid, dim=0, prepend=self.grid[0:1])
        diff_j = torch.diff(self.grid, dim=1, prepend=self.grid[0:1, :])
        diff_k = torch.diff(self.grid, dim=2, prepend=self.grid[0:1, :, :])
        return torch.mean(torch.abs(diff_i) + torch.abs(diff_j) + torch.abs(diff_k))

    def optimize_step(self, u, v, f, target):
        self.optimizer.zero_grad()
        refined = self.slice(u, v, f)
        loss_recon = torch.mean((refined - target) ** 2)
        loss_tv = self.total_variation_loss()
        loss = loss_recon + self.tv_loss_weight * loss_tv
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()

    def get_refined_image(self, u, v, f):
        return self.slice(u, v, f)
```

## Subtopics

### PlenOctree Optimization
Optimizes hierarchical octree structures for radiance fields. Choose when hierarchical spatial representation is needed for large scenes [G]. [1291-plenoctree-optimization.md]

### Sparse Voxel Grid Optimization
Optimizes sparse voxel grids for efficient memory usage. Choose when memory is a constraint [G]. [2568-sparse-voxel-grid-optimization.md]

### Multi-scale Neural Field Reconstruction
Uses neural fields at multiple scales. Choose when high-frequency details are critical [G]. [7437-multi-scale-neural-field-reconstruction.md]

### Plenoxels
Uses spherical harmonics in voxel grids. Choose when compact representation with view-dependent effects is needed [G]. [7440-plenoxels.md]

### PlenOctree Compression with Modified Training and Sparsity
Compresses PlenOctrees. Choose when storage efficiency is paramount [G]. [11443-plenoctree-compression-with-modified-training-and-sparsity.md]

## Operating characteristics
- **Time Complexity:** Depends on grid size and number of optimization steps [S1, S2, unofficial].
- **Memory Complexity:** Proportional to the grid dimensions $(grid\_X \times grid\_Y \times grid\_W)$ [S1, S2, unofficial].
- **Measured Performance:** Optimized for up to 30,000 steps with a base learning rate scaled by batch size [S1, S2, unofficial].
- **Scaling:** Larger grids allow for more complex refinements but increase memory and compute [S1, S2, unofficial].
- **Strengths:** Differentiable, allows for spatially-adaptive refinement, efficient post-processing [S1, S2, unofficial].
- **Limitations:** Requires careful tuning of grid dimensions and learning rate schedule [S1, S2, unofficial].
- **When to Use:** When refining rendered images or depth maps with spatially-adaptive smoothing [S1, S2, unofficial].
- **When Not to Use:** When real-time performance is critical and grid optimization is too slow [S1, S2, unofficial].

## Background
Bilateral Grid Optimization was introduced as a post-processing technique for refining rendered features [S1, S2, unofficial]. It has been used in conjunction with Gaussian Splatting variants to improve visual quality [S1, S2, unofficial]. The method leverages the differentiability of the bilateral grid operation to optimize the grid parameters directly [S1, S2, unofficial].

## Sources
[S1] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S2] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
