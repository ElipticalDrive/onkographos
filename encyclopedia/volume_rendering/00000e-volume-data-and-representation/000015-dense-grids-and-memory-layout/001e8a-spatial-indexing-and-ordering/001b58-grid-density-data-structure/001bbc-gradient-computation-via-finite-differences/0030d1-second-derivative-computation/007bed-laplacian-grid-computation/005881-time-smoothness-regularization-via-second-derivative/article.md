# Time Smoothness Regularization via Second Derivative

Also called: Temporal Smoothness, Temporal Smoothness Regularization, TimeSmoothness

## Overview
Time Smoothness Regularization is a regularization term that enforces smoothness over the time dimension of spatiotemporal grids by penalizing the second derivative of grid values over time [S1, S2, unofficial]. It differs from spatial smoothness regularizers by operating exclusively on the temporal axis, ensuring the rendered scene evolves smoothly across frames [S1, S2, unofficial].

## How it works
The method computes a loss term based on the second-order finite difference of grid values along the time axis [S2, unofficial]. It identifies specific grids designated as time grids within the model's parameter set and applies a plane-wise smoothness constraint to them [S1, S2, unofficial].

### Inputs and Outputs
- **Inputs**: A collection of learned grids (tensors) representing the spatiotemporal volume [S1, S2, unofficial].
- **Outputs**: A scalar loss value representing the temporal smoothness penalty [S1, S2, unofficial].

### Data Structures
The input is a list or dictionary of grids [S1, S2, unofficial]. Each grid has a shape typically involving spatial dimensions and a time dimension [S2, unofficial]. The specific indices of grids considered for temporal regularization depend on the total number of grids:
- If the total number of grids is 3, no time grids are selected (empty list) [S1, S2, unofficial].
- Otherwise, time grids are identified by indices `[2, 4, 5]` [S1, S2, unofficial].

### Algorithm Steps
1. **Identify Time Grids**: Determine which grids in the input collection are subject to temporal regularization [S1, S2, unofficial].
2. **Compute First Difference**: Compute the first-order difference along the time dimension [S2, unofficial].
3. **Compute Second Difference**: Compute the second-order difference from the first-order difference [S2, unofficial].
4. **Compute Loss**: Compute the mean squared value of the second-order difference [S2, unofficial].
5. **Aggregate**: Sum the smoothness values from all time grids to produce the final loss [S1, S2, unofficial].

### Formulas
Let $t$ be a grid tensor with shape $(\dots, H, \dots)$, where $H$ is the time dimension size [S2, unofficial]. The first difference is computed as:
$$ \Delta_1 t = t[..., 1:, :] - t[..., :H-1, :] $$
The second difference is:
$$ \Delta_2 t = \Delta_1 t[..., 1:, :] - \Delta_1 t[..., :H-2, :] $$
The smoothness loss for a single grid is:
$$ L_t = \frac{1}{N} \sum_{i} (\Delta_2 t_i)^2 $$
where $N$ is the number of elements in $\Delta_2 t$ [S1, S2, unofficial]. The total loss is:
$$ L_{total} = \sum_{t \in T} L_t $$

### Parameters and Edge Cases
- **Grid Count**: The logic explicitly branches on `len(grids) == 3` [S1, S2, unofficial]. If the grid count is exactly 3, the regularizer contributes 0 to the loss [S1, S2, unofficial].
- **Time Dimension Size**: The second difference requires at least 3 time steps ($H \ge 3$) to be non-empty [G]. If $H < 3$, the slicing `:H-2` results in empty tensors, which `mean()` handles as 0 or raises a framework-specific warning [G].
- **Precision**: Using `torch.square` and `mean` is standard [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_time_smoothness(grids):
    """
    Computes the time smoothness regularization loss.
    
    Args:
        grids: A list or tuple of torch.Tensor objects representing the learned grids.
        
    Returns:
        A scalar torch.Tensor representing the total temporal smoothness loss.
    """
    total_loss = 0.0
    
    # Identify time grids based on the number of grids
    if len(grids) == 3:
        time_grids = []
    else:
        time_grids = [grids[2], grids[4], grids[5]]
        
    for t in time_grids:
        # Define time dimension size once to avoid variable reuse
        h = t.shape[-1]
        
        # First difference along the time dimension
        first_diff = t[..., 1:, :] - t[..., :h-1, :]
        
        # Second difference from the first difference
        second_diff = first_diff[..., 1:, :] - first_diff[..., :h-2, :]
        
        # Compute mean squared value
        loss = torch.square(second_diff).mean()
        
        total_loss = total_loss + loss
        
    return total_loss
```

## Operating characteristics
- **Complexity**: The operation is $O(N \cdot H)$, where $N$ is the number of spatial elements and $H$ is the time dimension size [G]. It is linear in the number of time steps and spatial elements [G].
- **Performance**: The computation is lightweight and can be performed every training step [G]. It adds minimal overhead to the training loop [G].
- **Strengths**: Effectively reduces temporal flickering and high-frequency noise in dynamic scenes [S1, S2, unofficial].
- **Limitations**: May oversmooth rapid, legitimate changes in the scene if the regularization weight is too high [G]. It only enforces smoothness in the time dimension, not spatial consistency [S1, S2, unofficial].

## Background
This method originates from implementations of dynamic scene rendering frameworks that extend static splatting to 4D [S1, S2, unofficial]. It serves as a prior to ensure that the learned spatiotemporal representation is temporally coherent [S1, S2, unofficial]. The specific implementation of time smoothness regularization via second derivatives is found in the training code of 4DGS variants [S1, S2, unofficial].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
