# Total Variation Gradient Kernel
## Overview
The Total Variation Gradient Kernel computes per-region gradient updates for grid embeddings to enforce total variation regularization [S1, unofficial]. It operates directly on the gradient accumulator tensor via atomic additions during the optimization step [S1, unofficial].
## How it works
**Inputs and Outputs:**
- `inputs`: `[B, D]` float tensor, batch of $D$-dimensional positions normalized to $[0, 1]$ [S1, unofficial].
- `grid`: `[sO, C]` float tensor, sparse output embeddings where `sO` is the number of occupied cells [S1, unofficial].
- `grad`: `[sO, C]` float tensor, output gradient accumulator [S1, unofficial].
- `offsets`: `[L + 1]` int tensor, level offsets for multi-resolution grid structure [S1, unofficial].
- `B`: batch size [S1, unofficial].
- `D`: spatial dimension (typically 3) [S1, unofficial].
- `C`: embedding channel dimension [S1, unofficial].
- `L`: number of resolution levels [S1, unofficial].

**Data Structures:**
- `grid` and `grad`: Hashed sparse grids accessed via linear indices derived from `get_grid_index` [S1, unofficial].
- `pos_grid`: Integer array of size $D$, storing floor-mapped coordinates [S1, unofficial].

**Parameters:**
- `weight`: Regularization weight (float) [S1, unofficial].
- `N_THREAD`: Fixed at 512 threads per block [S1, unofficial].
- `align_corners`: Boolean flag for coordinate alignment [S1, unofficial].
- `S`, `H`: Level scaling constants (float) [S1, unofficial].

**Formulas:**
1. Scale factor per level:
   $$ scale = 2^{level \cdot S} \cdot H - 1 $$
2. Resolution:
   $$ resolution = \lceil scale \rceil + 1 $$
3. Position mapping:
   $$ pos[d] = inputs[d] \cdot scale + (\text{align\_corners} ? 0.0 : 0.5) $$
4. Grid coordinate:
   $$ pos\_grid[d] = \lfloor pos[d] \rfloor $$
5. Weight per dimension:
   $$ w = \frac{weight}{2 \cdot D} $$

**Steps:**
1. Calculate thread index $b = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$ [S1, unofficial]. If $b \ge B$, return [S1, unofficial].
2. Retrieve current resolution level from `blockIdx.y` [S1, unofficial].
3. Locate pointers: `input_ptr = inputs + b * D`, `grid_ptr = grid + offsets[level] * C`, `grad_ptr = grad + offsets[level] * C` [S1, unofficial].
4. Validate input range: If any `input_ptr[d] < 0` or `> 1`, set `flag_oob = true` [S1, unofficial].
5. If `flag_oob` is true, return without computing gradient [S1, unofficial].
6. Initialize `pos_grid` to zeros, then compute `pos_grid[d] = floorf(pos[d])` for each dimension [S1, unofficial].
7. Compute base grid index: `base_index = get_grid_index(pos_grid)` [S1, unofficial].
8. For each dimension $d \in [0, D-1]$:
   a. **Right Neighbor**: If `cur_d < resolution`, set `pos_grid[d] = cur_d + 1`, compute `index_right = get_grid_index(pos_grid)`, compute `grad_val = grid[index + ch] - grid[index_right + ch]` for each channel $ch$, accumulate `results[ch] += grad_val` and `idelta[ch] += 1`, then reset `pos_grid[d] = cur_d` [S1, unofficial].
   b. **Left Neighbor**: If `cur_d > 0`, set `pos_grid[d] = cur_d - 1`, compute `index_left = get_grid_index(pos_grid)`, compute `grad_val = grid[index + ch] - grid[index_left + ch]` for each channel $ch$, accumulate `results[ch] += grad_val` and `idelta[ch] += 1`, then reset `pos_grid[d] = cur_d` [S1, unofficial].
9. Write gradients using atomic addition: `atomicAdd(grad_ptr[base_index + ch], w * results[ch] * rsqrtf(idelta[ch] + 1e-9))` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_grid_index(pos_grid, sO):
    """Standard sparse grid hash indexer [G]. Maps coordinates to a flat array index."""
    idx = 0
    for p in pos_grid:
        idx = (idx * 2654435761) ^ (p & 0xFFFFFFFF)
    return idx % sO

def total_variation_gradient_kernel(inputs, grid, grad, offsets, weight, align_corners, S, H, sO):
    B, D = inputs.shape
    C = grid.shape[1]
    b = 0  # Simulated: blockIdx.x * blockDim.x + threadIdx.x
    l = 0  # Simulated: blockIdx.y
    if b >= B:
        return

    cur_inputs = inputs[b]
    if any(p < 0.0 or p > 1.0 for p in cur_inputs):
        return

    scale = (2.0 ** (l * S)) * H - 1.0
    res = int(math.ceil(scale)) + 1

    pos_grid = [0] * D
    for d in range(D):
        pos_d = cur_inputs[d] * scale + (0.0 if align_corners else 0.5)
        pos_grid[d] = int(math.floor(pos_d))

    base_index = get_grid_index(pos_grid, sO)
    grid_offset = offsets[l] * C
    grad_offset = offsets[l] * C

    results = [0.0] * C
    idelta = [0] * C

    for d in range(D):
        cur_d = pos_grid[d]
        if cur_d < res:
            pos_grid[d] = cur_d + 1
            idx_right = get_grid_index(pos_grid, sO)
            for ch in range(C):
                results[ch] += grid[base_index + ch] - grid[idx_right + ch]
                idelta[ch] += 1
            pos_grid[d] = cur_d
        if cur_d > 0:
            pos_grid[d] = cur_d - 1
            idx_left = get_grid_index(pos_grid, sO)
            for ch in range(C):
                results[ch] += grid[base_index + ch] - grid[idx_left + ch]
                idelta[ch] += 1
            pos_grid[d] = cur_d

    w = weight / (2.0 * D)
    for ch in range(C):
        delta = idelta[ch]
        if delta > 0:
            grad[base_index + ch] += w * results[ch] * (1.0 / math.sqrt(delta + 1e-9))
```

**Edge Cases:**
- Input values outside $[0, 1]$ are ignored to prevent invalid memory access [S1, unofficial].
- Index collisions in the sparse hash grid are handled by `atomicAdd` on the `grad` tensor, which accumulates contributions safely [S1, unofficial].
- Division by zero is avoided by adding $10^{-9}$ to the delta count before square root [S1, unofficial].
## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** The kernel launches one thread per batch element, with 512 threads per block [S1, unofficial]. Performance scales with batch size and number of channels [S1, unofficial].
- **Strengths:** Efficiently enforces smoothness on sparse grids without dense voxelization [S1, unofficial]. Handles hash collisions via atomics [S1, unofficial].
- **Limitations:** Atomic contention on `grad` tensor may reduce performance for high concurrency [S1, unofficial]. Relies on correct `get_grid_index` implementation [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].
## Background
The method originates from the Simple-ZipNeRF implementation [S1, unofficial]. It is integrated into multi-GPU training pipelines using the Accelerate library for neural rendering optimization [S1, unofficial].
## Sources
[S1] NagabhushanSN95/Simple-ZipNeRF, https://github.com/NagabhushanSN95/Simple-ZipNeRF, fetched 2026-11-05 (unofficial)
