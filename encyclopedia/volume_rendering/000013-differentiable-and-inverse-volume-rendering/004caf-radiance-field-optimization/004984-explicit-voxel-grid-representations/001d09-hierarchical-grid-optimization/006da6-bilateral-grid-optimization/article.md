# Bilateral Grid Optimization

Also called: Bilagrid, Bilateral Grid Processing, Bilateral Grid Training, Learnable Bilateral Grid

## Overview
Bilateral Grid Optimization is a post-processing technique that refines rendered features or images by optimizing a learnable bilateral grid parameterized per image [S1, S2, unofficial]. It solves the problem of appearance artifacts or depth inaccuracies in initial renders by applying a spatially-adaptive filter whose weights are optimized via gradient descent [S1, S2, unofficial]. It differs from sibling methods like [PlenOctree Optimization](1291-plenoctree-optimization.md) or [Sparse Voxel Grid Optimization](2568-sparse-voxel-grid-optimization.md) by operating in a bilateral space (spatial + feature/weight) rather than directly optimizing 3D voxel densities, allowing for non-linear smoothing that preserves edges [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A rendered image or feature map (e.g., color, depth) from a base volume rendering pass.
- Output: A refined image or feature map.
- Parameters: The bilateral grid weights, optimized during training.

**Data Structures:**
The bilateral grid is a dense tensor with dimensions $grid\_X$, $grid\_Y$, and $grid\_W$ representing spatial and feature/weight spaces [S1, S2, unofficial]. The exact layout is a dense tensor of floating-point values [S1, S2, unofficial].

**Steps:**
1. **Initialization**: Initialize the bilateral grid with zeros or small random values [G].
2. **Slicing**: For each pixel in the input image, map its spatial coordinates and feature values to the bilateral grid using trilinear interpolation to produce a set of grid weights for that pixel [G].
3. **Filtering**: Apply the bilateral filter using the sliced weights to compute the refined output value for each pixel [G].
4. **Loss Computation**: Compute a Total Variation (TV) loss on the bilateral grid weights to encourage smoothness and regularization [S1, unofficial]. The reconstruction loss computation is not specified in the sources [G].
5. **Optimization**: Update the bilateral grid weights using an optimizer with a custom learning rate schedule [S2, unofficial].

**Formulas:**
- **Total Variation Loss**: 
  $$ L_{TV} = \sum_{i,j,k} \left( |g_{i+1,j,k} - g_{i,j,k}| + |g_{i,j+1,k} - g_{i,j,k}| + |g_{i,j,k+1} - g_{i,j,k}| \right) $$
  where $g$ is the bilateral grid tensor [S1, G, unofficial].
- **Total Loss**: 
  $$ L_{total} = L_{recon} + \lambda_{TV} L_{TV} $$
  where $\lambda_{TV}$ is the TV loss weight and $L_{recon}$ is the reconstruction loss [S1, G, unofficial].

**Parameters:**
- $lr\_init$: Initial learning rate, default $2 \times 10^{-3}$ [S1, unofficial].
- $grid\_X, grid\_Y$: Spatial dimensions, default 16 [S1, unofficial].
- $grid\_W$: Feature dimension, default 8 [S1, unofficial].
- $tv\_loss\_weight$: Weight for TV loss, default 10 [S1, unofficial].
- $max\_steps$: Maximum optimization steps, default 30,000 [S1, unofficial].
- $lr\_final\_factor$: Final learning rate factor relative to initial, default 0.01 [S1, unofficial].
- $cfg.bilateral\_grid\_lr$: Base learning rate for the bilateral grid optimizer; actual LR is $2 \times 10^{-3} \times \sqrt{batch\_size}$ [S2, unofficial].
- $cfg.bilateral\_grid\_shape$: Specifies grid dimensions [S2, unofficial].
- $fused$: Boolean flag to use fused CUDA kernels if True, otherwise uses internal Python implementation [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Use fused CUDA kernels for performance if available [S1, unofficial].
- Boundaries: Handle grid boundaries carefully during slicing to avoid out-of-bounds indexing [G].
- Degenerate Input: Ensure input features are normalized to fit the grid range to prevent interpolation artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class BilateralGridOptimizer:
    def __init__(self, grid_shape, lr_init, max_steps, tv_loss_weight, fused=True):
        self.grid_shape = grid_shape
        self.lr_init = lr_init
        self.max_steps = max_steps
        self.tv_loss_weight = tv_loss_weight
        self.fused = fused
        
        # Initialize grid
        self.grid = nn.Parameter(torch.zeros(grid_shape))
        
        # Import slicing and loss functions
        if self.fused:
            from fused_bilagrid import slice, total_variation_loss
        else:
            from internal.utils.lib_bilagrid import slice, total_variation_loss
            
        self.slice = slice
        self.total_variation_loss = total_variation_loss
        
        # Optimizer
        self.optimizer = torch.optim.Adam([self.grid], lr=lr_init)
        
        # Scheduler: linear warmup for 1000 steps from 1%, then exponential decay to 0.01 of initial
        self.scheduler = torch.optim.lr_scheduler.ChainedScheduler([
            torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=0.01, total_iters=1000),
            torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.01 ** (1.0 / max_steps))
        ])

    def optimize(self, input_image, ground_truth, batch_size=1):
        # Actual LR is 2e-3 * sqrt(batch_size) [S2, unofficial]
        actual_lr = 2e-3 * (batch_size ** 0.5)
        self.optimizer.param_groups[0]['lr'] = actual_lr
        
        for step in range(self.max_steps):
            self.optimizer.zero_grad()
            
            # Slice grid for input image to get per-pixel weights
            weights = self.slice(self.grid, input_image)
            
            # Apply filter using sliced weights to compute refined output [G]
            # Exact filtering algorithm is not provided in the sources [G]
            # refined_image = apply_bilateral_filter(input_image, weights)
            refined_image = input_image  # Placeholder for actual filter application [G]
            
            # Compute Total Variation loss on grid weights for regularization [S1, unofficial]
            tv_loss = self.total_variation_loss(self.grid)
            
            # Reconstruction loss computation is not specified in the sources [G]
            # recon_loss = compute_reconstruction_loss(refined_image, ground_truth)
            recon_loss = torch.nn.functional.l1_loss(refined_image, ground_truth)
            
            loss = recon_loss + self.tv_loss_weight * tv_loss
            
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            
            if step % 1000 == 0:
                print(f"Step {step}, Loss: {loss.item()}")
                
        return self.grid
```

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: $O(grid\_X \cdot grid\_Y \cdot grid\_W)$ for the grid storage [S1, S2, unofficial].
- **Measured Performance**: Optimized for up to 30,000 steps with a batch size-dependent learning rate [S1, S2, unofficial].
- **Scaling**: Scales with grid resolution and batch size [S1, S2, unofficial].
- **Strengths**: Edge-preserving smoothing, post-processing flexibility [S1, S2, unofficial].
- **Limitations**: Requires per-image optimization, not suitable for real-time rendering [S1, S2, unofficial].
- **When to Use**: Post-processing for high-quality still images [S1, S2, unofficial].
- **When Not to Use**: Real-time applications or large-scale dynamic scenes [S1, S2, unofficial].

## Background
Bilateral Grid Optimization was introduced as a post-processing technique for refining rendered images [S1, S2, unofficial]. It builds on the concept of bilateral filtering but learns the filter weights in a spatial and feature space [S1, S2, unofficial].

## Sources
[S1] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S2] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
