# Fast UDF Normal Grid Computation
## Overview
Computes a signed distance field (SDF) and its normalized gradient vectors on a 3D grid of size $N \times N \times N$ by querying a neural network decoder and its gradient function [S1, unofficial]. It optimizes for speed by evaluating the network only at specific indices provided, falling back to a slow full-grid evaluation if indices are not provided [S1, unofficial]. It differs from [Analytic Normal Interpolation for SDF Grids](9650-analytic-normal-interpolation-for-sdf-grids.md) by computing normals via direct neural network gradient evaluation rather than interpolating precomputed values [S1, unofficial].
## How it works
**Inputs:**
- `func`: Neural network function returning distance field values [S1, unofficial].
- `func_grad`: Function returning gradients of the distance field [S1, unofficial].
- `N`: Grid resolution ($N \times N \times N$) [S1, unofficial].
- `voxel_origin`: The (bottom, left, down) corner of the voxel grid, not the center. Default: `[-0.55, -0.55, -0.55]` [S1, unofficial].
- `samples`: Optional tensor of shape $(N^3, 7)$ storing $(x,y,z, \text{distance field}, \text{grad}_x, \text{grad}_y, \text{grad}_z)$ from previous iterations to avoid recomputation [S1, unofficial].
- `indices`: Optional tensor of indices into the `samples` array that need updating [S1, unofficial].

**Data Structures:**
- `samples`: Tensor of shape $(N^3, 7)$ [S1, unofficial].
  - Columns 0-2: $x, y, z$ coordinates [S1, unofficial].
  - Column 3: Distance field value [S1, unofficial].
  - Columns 4-6: Gradient components $(\text{grad}_x, \text{grad}_y, \text{grad}_z)$ [S1, unofficial].

**Steps:**
1. Check if `indices` or `samples` are `None`. If so, call `get_udf_normals_grid_slow` and return [S1, unofficial].
2. Get `num_samples = indices.shape[0]`. Set `samples.requires_grad = False` and `samples.pin_memory()` [S1, unofficial].
3. Initialize `head = 0`. Loop while `head < num_samples`:
   - Extract `sample_subset`: `samples[indices[head: min(head + max_batch, num_samples)], 0:3].clone().cuda()` [S1, unofficial].
   - Set `sample_subset.requires_grad = True` [S1, unofficial].
   - Reshape `sample_subset` to `input = xyz.reshape(-1, xyz.shape[-1])` [S1, unofficial].
   - Inside `torch.no_grad()`: `df = func(input)` [S1, unofficial]. Store `df` in `samples`: `samples[indices[head: min(head + max_batch, num_samples)], 3] = df.squeeze(-1).detach().cpu()` [S1, unofficial].
   - Compute gradient: `grad = func_grad(input).detach()` [S1, unofficial]. Store normalized negative gradient in `samples`: `samples[indices[head: min(head + max_batch, num_samples)], 4:] = - F.normalize(grad, dim=1).cpu()` [S1, unofficial].
   - Increment `head`: `head += max_batch` [S1, unofficial].
4. After loop, extract `df_values = samples[:, 3]`. Reshape to $(N, N, N)$. Extract `vecs = samples[:, 4:]`. Reshape to $(N, N, N, 3)$. Return `df_values`, `vecs`, `samples` [S1, unofficial].

**Parameters:**
- `max_batch`: Maximum number of points evaluated simultaneously. Default: $2^{20}$ [S1, unofficial].

**Edge Cases:**
- If `indices` is `None`, the method falls back to `get_udf_normals_grid_slow`, which computes the entire grid [S1, unofficial].
- The `voxel_origin` is the bottom-left-down corner, not the center [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from torch.nn import functional as F

def get_udf_normals_grid_fast(func, func_grad, N, max_batch=2**20, voxel_origin=[-0.55, -0.55, -0.55], samples=None, indices=None):
    # Fallback to full-grid computation if indices are not provided
    if indices is None or samples is None:
        return get_udf_normals_grid_slow(func, func_grad, N, max_batch, voxel_origin)
    
    num_samples = indices.shape[0]
    samples.requires_grad = False
    samples.pin_memory()
    
    head = 0
    while head < num_samples:
        end = min(head + max_batch, num_samples)
        idx_subset = indices[head:end]
        
        # Extract coordinates, move to GPU, enable gradients
        sample_subset = samples[idx_subset, 0:3].clone().cuda()
        sample_subset.requires_grad = True
        
        # Reshape for network input
        input = sample_subset.reshape(-1, sample_subset.shape[-1])
        
        with torch.no_grad():
            # Evaluate distance field
            df = func(input)
            samples[idx_subset, 3] = df.squeeze(-1).detach().cpu()
            
            # Compute and store normalized negative gradient
            grad = func_grad(input).detach()
            samples[idx_subset, 4:] = - F.normalize(grad, dim=1).cpu()
            
        head += max_batch
        
    # Reshape flat tensors to 3D grid
    df_values = samples[:, 3].reshape(N, N, N)
    vecs = samples[:, 4:].reshape(N, N, N, 3)
    return df_values, vecs, samples

def get_udf_normals_grid_slow(func, func_grad, N, max_batch=2**20, voxel_origin=[-0.55, -0.55, -0.55]):
    # Initialize samples tensor
    samples = torch.zeros(N ** 3, 7)
    
    # Calculate voxel size and generate linear indices
    voxel_size = 2 * abs(voxel_origin[0]) / (N - 1)
    overall_index = torch.arange(0, N ** 3, 1, out=torch.LongTensor())
    
    # Convert linear indices to x, y, z grid indices
    samples[:, 2] = overall_index % N
    samples[:, 1] = torch.div(overall_index, N, rounding_mode='floor') % N
    samples[:, 0] = torch.div(torch.div(overall_index, N, rounding_mode='floor'), N, rounding_mode='floor') % N
    
    # Convert grid indices to coordinates
    samples[:, 0] = (samples[:, 0] * voxel_size) + voxel_origin[2]
    samples[:, 1] = (samples[:, 1] * voxel_size) + voxel_origin[1]
    samples[:, 2] = (samples[:, 2] * voxel_size) + voxel_origin[0]
    
    num_samples = N ** 3
    samples.requires_grad = False
    
    # Pass 1: Compute distance field for all points
    head = 0
    while head < num_samples:
        end = min(head + max_batch, num_samples)
        sample_subset = samples[head:end, 0:3].clone().cuda()
        input = sample_subset.reshape(-1, sample_subset.shape[-1])
        
        with torch.no_grad():
            df = func(input)
            samples[head:end, 3] = df.squeeze(-1).detach().cpu()
        head += max_batch
        
    # Pass 2: Compute gradients only where distance field is small
    max_batch = max_batch // 4
    norm_mask = samples[:, 3] < 2 * voxel_size
    norm_idx = torch.where(norm_mask)[0]
    head, num_samples = 0, norm_idx.shape[0]
    
    while head < num_samples:
        end = min(head + max_batch, num_samples)
        idx_subset = norm_idx[head:end]
        sample_subset = samples[idx_subset, 0:3].clone().cuda()
        sample_subset.requires_grad = True
        input = sample_subset.reshape(-1, sample_subset.shape[-1])
        
        with torch.no_grad():
            grad = func_grad(input).detach()
            samples[idx_subset, 4:] = - F.normalize(grad, dim=1).cpu()
        head += max_batch
        
    # Reshape and return
    df_values = samples[:, 3].reshape(N, N, N)
    vecs = samples[:, 4:].reshape(N, N, N, 3)
    return df_values, vecs, samples
```
## Subtopics

### Slow UDF Normal Grid Computation
Computes a dense $N \times N \times N$ grid of Unsigned Distance Field (UDF) values and their gradients by querying a neural network decoder [S1, unofficial]. It calculates voxel size as $2 \times |voxel\_origin[0]| / (N - 1)$ [S1, unofficial]. It generates indices from $0$ to $N^3-1$, converts them to coordinates, and identifies points where the distance field value is less than $2 \times voxel\_size$ using a mask [S1, unofficial]. Gradients are computed only for masked points [S1, unofficial]. `max_batch` is set to the previous value divided by 4 [S1, unofficial]. Default `max_batch` is $2^{20}$ [S1, unofficial]. Default `voxel_origin` is `[-0.55, -0.55, -0.55]` [S1, unofficial].

## Operating characteristics
Time complexity is proportional to the number of samples evaluated, with a batch size limit of $2^{20}$ by default [S1, unofficial]. Memory usage is $O(N^3)$ for the grid storage [S1, unofficial]. Performance is optimized by only evaluating the network at specific indices, falling back to a slower full-grid evaluation if indices are not provided [S1, unofficial].
## Background
Originated in the GauSDF project by Kim Minsol, this method is part of a pipeline for extracting meshes from signed distance fields represented by neural networks [S1, unofficial].
## Sources
[S1] GauSDF, https://github.com/kim-minsol/GauSDF, fetched 2026-11-05 (unofficial)
