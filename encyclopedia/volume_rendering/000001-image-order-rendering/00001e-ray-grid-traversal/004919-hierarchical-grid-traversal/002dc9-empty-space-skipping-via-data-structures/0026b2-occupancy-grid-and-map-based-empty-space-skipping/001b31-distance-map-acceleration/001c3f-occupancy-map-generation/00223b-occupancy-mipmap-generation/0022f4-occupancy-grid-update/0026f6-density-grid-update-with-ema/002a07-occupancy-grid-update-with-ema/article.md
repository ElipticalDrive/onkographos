# Occupancy Grid Update with EMA

Also called: Dynamic Space Occupancy Grids

## Overview
This method maintains a dynamic occupancy grid to accelerate ray-marching by skipping empty space during differentiable volume rendering [S1, unofficial][S2]. It updates the occupancy estimator using an Exponential Moving Average (EMA) of density estimates, adaptively guiding point sampling along rays [S1, unofficial][S2]. The method is explicitly restricted to training phases [S1, unofficial].

## How it works
**Inputs:**
- `step`: Current training step (integer) [S1, unofficial].
- `self.training`: Boolean flag indicating training mode [S1, unofficial].
- `self.resolution`: Resolution of the occupancy grid (integer) [S1, unofficial].
- `self.cells_per_lvl`: Number of cells per level (integer) [S1, unofficial].
- `self.grid_coords`: Tensor of grid coordinates [S1, unofficial].
- `self.levels`: List of grid levels [S1, unofficial].
- `occ_eval_fn`: Callable taking sample locations `(N, 3)` and returning occupancy/density values `(N, 1)` [S1, unofficial][S2].
- `occ_thre`: Threshold for binarizing occupancy (float, default: `1e-2`) [S1, unofficial].
- `ema_decay`: Decay rate parameter (float, default: `0.95`) [S1, unofficial].
- `warmup_steps`: Number of steps to sample all cells (integer, default: `256`) [S1, unofficial].
- `n`: Update interval in steps (integer, default: `16`) [S1, unofficial].
- `alpha`: EMA smoothing factor (float, default: `0.05`) [S2].

**Outputs:**
- Updated `self.binaries` occupancy grid [S1, unofficial].

**Data Structures:**
- `self.binaries`: Binary tensor representing occupancy. `1` indicates occupied, `0` empty [S1, unofficial].
- `self.occupancy_ema`: Tensor storing the EMA state per cell [S2].
- `self.grid_coords`: Tensor storing 3D coordinates of grid cells [S1, unofficial].
- `self.levels`: List of grid levels [S1, unofficial].

**Steps:**
1. Check if `self.training` is `False`. If so, raise `RuntimeError` [S1, unofficial].
2. If `step % n == 0` and `self.training` is `True`, call `_update(step, occ_eval_fn, occ_thre, ema_decay, warmup_steps, alpha)` [S1, unofficial].
3. In `_update`:
   a. If `step < warmup_steps`, get all cell indices using `self._get_all_cells()` [S1, unofficial].
   b. If `step >= warmup_steps`, set `N = self.cells_per_lvl // 4` and sample cells using `self._sample_uniform_and_occupied_cells(N)`, which samples 1/4 of cells uniformly and 1/4 from occupied regions [S1, unofficial].
   c. For each level `lvl` and indices in `lvl_indices`:
      i. Get `grid_coords = self.grid_coords[indices]` [S1, unofficial].
      ii. For each grid `g`, set a point set `Xg` containing the center and 8 vertices of the grid [S2].
      iii. Evaluate densities at these 9 points using `occ_eval_fn` to get `Dg` [S2].
      iv. Calculate density `σg` as `max(Dg)` [S2].
      v. Update occupancy `oEMA_g` using EMA: `oEMA_g ← max(σg, α(σg - oEMA_g) + oEMA_g)` where `α = 0.05` [S2].
      vi. Binarize `oEMA_g` using `occ_thre` to update `self.binaries` [S1, unofficial].

**Formula:**
$$oEMA_g \leftarrow \max(\sigma_g, \alpha(\sigma_g - oEMA_g) + oEMA_g)$$
where `σg` is the density at grid `g` induced by the SDF function `f`, and `α = 0.05` [S2].

**Parameters:**
- `step`: Current training step [S1, unofficial].
- `occ_eval_fn`: Callable for occupancy evaluation [S1, unofficial].
- `occ_thre`: Threshold for binarization, default `1e-2` [S1, unofficial].
- `ema_decay`: Decay rate parameter, default `0.95` [S1, unofficial].
- `warmup_steps`: Steps to sample all cells, default `256` [S1, unofficial].
- `n`: Update interval, default `16` [S1, unofficial].
- `alpha`: EMA smoothing factor, default `0.05` [S2].

**Edge Cases and Pitfalls:**
- Precision: EMA updates may accumulate floating-point drift over long training runs; periodic re-normalization or double precision may be required [G].
- Boundaries: Ensure `grid_coords` are within valid scene bounds before sampling to avoid out-of-bounds evaluation [G].
- Degenerate Input: If `occ_eval_fn` returns NaN or Inf, clamp or filter values before EMA update to prevent corruption [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_occupancy_grid(step, self, occ_eval_fn, occ_thre=1e-2, ema_decay=0.95, warmup_steps=256, n=16, alpha=0.05):
    if not self.training:
        raise RuntimeError("Occupancy grid update only supported during training")
    if step % n == 0:
        _update(step, self, occ_eval_fn, occ_thre, ema_decay, warmup_steps, alpha)

def _update(step, self, occ_eval_fn, occ_thre, ema_decay, warmup_steps, alpha):
    # Sample cell indices: all during warmup, else 1/4 uniform + 1/4 occupied [S1, unofficial]
    if step < warmup_steps:
        indices = self._get_all_cells()
    else:
        N = self.cells_per_lvl // 4
        indices = self._sample_uniform_and_occupied_cells(N)

    for lvl in self.levels:
        lvl_indices = indices[lvl]
        grid_coords = self.grid_coords[lvl_indices]
        K = len(grid_coords)

        # Generate 9 sample points per grid: center + 8 vertices [S2]
        offsets = [
            (-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5),
            (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5),
            (0.0, 0.0, 0.0)
        ]
        points = []
        for c in grid_coords:
            for dx, dy, dz in offsets:
                points.append((c[0] + dx, c[1] + dy, c[2] + dz))

        # Evaluate densities at all points [S2]
        densities = occ_eval_fn(points)
        
        # Reshape to [K, 9] and take max over the 9 points to get sigma_g [S2]
        sigma_g = []
        for i in range(K):
            grid_densities = densities[i*9:(i+1)*9]
            sigma_g.append(max(grid_densities))

        # Update EMA occupancy: oEMA_g ← max(σg, α(σg - oEMA_g) + oEMA_g) [S2]
        oEMA_g = self.occupancy_ema[lvl_indices]
        new_oEMA = []
        for s, o in zip(sigma_g, oEMA_g):
            new_oEMA.append(max(s, alpha * (s - o) + o))
        self.occupancy_ema[lvl_indices] = new_oEMA

        # Binarize occupancy using threshold [S1, unofficial]
        binaries = [1.0 if o > occ_thre else 0.0 for o in new_oEMA]
        self.binaries[lvl_indices] = binaries
```

## Subtopics

### [Dynamic Occupancy Grid Sampling](20666-dynamic-occupancy-grid-sampling.md)
Dynamic Occupancy Grid Sampling is a ray-marching acceleration technique that partitions the 3D scene into a fixed-resolution grid of occupancy voxels to skip empty space during differentiable volume rendering. It improves training efficiency by adaptively guiding point sampling along rays, skipping voxels deemed empty based on an Exponential Moving Average (EMA) of density estimates, whereas ordinary sampling processes all points along the ray regardless of occupancy.

## Operating characteristics
- Time Complexity: Not given in the sources. [S1, unofficial][S2]
- Memory Complexity: Not given in the sources. [S1, unofficial][S2]
- Measured Performance: Not given in the sources. [S1, unofficial][S2]
- Scaling: Not given in the sources. [S1, unofficial][S2]
- Strengths: Adaptive empty-space skipping during training [S1, unofficial][S2].
- Limitations: Explicitly restricted to training; raises RuntimeError during inference [S1, unofficial].
- When to Use: During training of neural radiance fields or implicit surfaces [S1, unofficial][S2].
- When Not to Use: During inference or when static occupancy is sufficient [S1, unofficial].

## Background
Originated in the context of dynamic occupancy grids for accelerating ray-marching in neural rendering [S1, unofficial][S2]. Developed to adaptively guide point sampling along rays [S2]. Used in methods like HelixSurf for robust neural implicit surface learning [S2].

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
