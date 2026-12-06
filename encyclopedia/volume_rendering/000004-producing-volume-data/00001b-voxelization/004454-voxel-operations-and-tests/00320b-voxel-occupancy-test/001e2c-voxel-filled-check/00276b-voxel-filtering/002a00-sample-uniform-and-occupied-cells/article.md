# Sample Uniform and Occupied Cells

Also called: Uniform and Occupied Cell Sampling

## Overview
This method generates a mixed set of voxel indices for volume rendering by combining uniformly random samples with samples drawn from occupied (non-empty) cells. It addresses the need to balance exploration of the entire volume space with focused sampling on visible geometry, filtering out cells with invalid density values (specifically -1) [S1, unofficial]. It differs from [Volume Subset Extraction](5602-volume-subset-extraction.md) by returning a fixed-size random subset rather than all valid cells, and from [Empty-Brick Threshold Calculation](8812-empty-brick-threshold-calculation.md) by operating on individual cells rather than hierarchical bricks [S1, unofficial].

## How it works
**Inputs:**
- `n`: Integer, number of samples to draw per level [S1, unofficial].
- `self.levels`: Integer, number of hierarchical levels in the grid [S1, unofficial].
- `self.cells_per_lvl`: Integer, number of cells per level [S1, unofficial].
- `self.device`: Device identifier (e.g., 'cuda') [S1, unofficial].
- `self.occs`: Tensor of occupancy values, where -1 indicates invalid/non-visible cells [S1, unofficial].
- `self.binaries`: List of tensors, one per level, containing binary occupancy masks [S1, unofficial].
- `self.grid.ijk.jdata[uniform_selector]`: Data structure containing pre-defined uniform indices (optional, used in variant [S2, unofficial]).
- `self.grid.ijk_enabled.jdata`: Data structure containing indices of enabled/occupied voxels [S2, unofficial].

**Outputs:**
- `lvl_indices`: List of tensors, one per level, each containing `2*n` indices (n uniform + n occupied) filtered for validity [S1, unofficial].

**Data Structures:**
- `uniform_indices`: Tensor of shape `(n,)` containing random integer indices [S1, unofficial].
- `occupied_indices`: Tensor of shape `(n,)` or `(len(occupied_ijks),)` containing indices of occupied cells [S1, unofficial].
- `cell_ids`: Tensor of shape `(n,)` mapping local indices to global grid IDs [S1, unofficial].

**Steps:**
1. Initialize an empty list `lvl_indices` [S1, unofficial].
2. Iterate through each level `lvl` from `0` to `self.levels - 1`:
    1. **Generate Uniform Samples:**
        - If using the standard method [S1, unofficial]: Generate `uniform_indices` by drawing `n` random integers in the range `[0, self.cells_per_lvl)` using `torch.randint`.
        - If using the variant [S2, unofficial]: Retrieve pre-computed uniform `ijks` from `self.grid.ijk.jdata[uniform_selector]`.
    2. **Generate Occupied Samples:**
        - If using the standard method [S1, unofficial]:
            - Compute `cell_ids` for the uniform samples: `cell_ids = lvl * self.cells_per_lvl + uniform_indices`.
            - Filter `uniform_indices` to keep only those where `self.occs[cell_ids] >= 0.0` [S1, unofficial].
            - Get `occupied_indices` by finding all non-zero entries in `self.binaries[lvl].flatten()` [S1, unofficial].
            - If the number of valid `occupied_indices` is greater than `n`, randomly select `n` indices using `torch.randint`. Otherwise, use all available occupied indices [S1, unofficial].
        - If using the variant [S2, unofficial]:
            - Retrieve `occupied_ijks` from `self.grid.ijk_enabled.jdata` [S2, unofficial].
            - If `n < len(occupied_ijks)`, randomly select `n` indices from `occupied_ijks` using `torch.randint` [S2, unofficial].
    3. **Combine and Store:**
        - Concatenate `uniform_indices` and `occupied_indices` along dimension 0 to form `indices` [S1, unofficial].
        - Append `indices` to `lvl_indices` [S1, unofficial].
3. Return `lvl_indices` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_uniform_and_occupied_cells(self, n):
    """
    Samples n uniform and n occupied cells per level.
    Filters out cells with occupancy < 0.
    """
    lvl_indices = []
    
    for lvl in range(self.levels):
        # 1. Generate uniform indices
        # [S1, unofficial]
        uniform_indices = torch.randint(
            self.cells_per_lvl, 
            (n,), 
            device=self.device
        )
        
        # 2. Filter uniform indices based on occupancy
        # Compute global cell IDs for uniform samples
        cell_ids = lvl * self.cells_per_lvl + uniform_indices
        
        # Filter: keep only if occupancy >= 0.0
        # [S1, unofficial]
        valid_uniform_mask = self.occs[cell_ids] >= 0.0
        uniform_indices = uniform_indices[valid_uniform_mask]
        
        # 3. Generate occupied indices
        # Get all occupied indices for this level
        # [S1, unofficial]
        occupied_indices = torch.nonzero(
            self.binaries[lvl].flatten()
        )[:, 0]
        
        # Sample n occupied indices if more are available
        if len(occupied_indices) > n:
            occupied_indices = occupied_indices[
                torch.randint(
                    len(occupied_indices), 
                    (n,), 
                    device=self.device
                )
            ]
        # If fewer than n, use all available [S1, unofficial]
        
        # 4. Concatenate
        indices = torch.cat([uniform_indices, occupied_indices], dim=0)
        
        # 5. Append to result
        lvl_indices.append(indices)
        
    return lvl_indices
```

**Edge Cases and Pitfalls:**
- **Precision:** Ensure `torch.randint` and tensor operations are performed on the correct device (`self.device`) to avoid synchronization errors [S1, unofficial].
- **Boundaries:** If `self.binaries[lvl]` is empty, `occupied_indices` will be empty, resulting in only uniform samples being returned for that level [S1, unofficial].
- **Degenerate Input:** If `self.occs` contains -1 for all cells, `uniform_indices` will be filtered out completely, potentially resulting in an empty list if no occupied cells exist [S1, unofficial].

## Subtopics

### Grid Cell Collection via Occupancy Filtering
This variant returns *all* valid cells of the grid rather than a fixed-size random subset. It filters out cells with -1 density (non-visible to any camera) [S1, unofficial]. It is chosen when exhaustive iteration over visible geometry is required, such as for global statistics or full-volume processing, rather than stochastic sampling [S1, unofficial]. The method iterates through levels, computes global `cell_ids`, and filters `self.grid_indices` where `self.occs[cell_ids] >= 0.0` [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(L \cdot N)$, where $L$ is the number of levels and $N$ is the number of samples per level [S1, unofficial]. The filtering step depends on the sparsity of the grid.
**Memory Complexity:** $O(L \cdot N)$ to store the resulting indices [S1, unofficial].
**Performance:** Performance is heavily dependent on the sparsity of the grid and the efficiency of the `torch.nonzero` and `torch.randint` operations on GPU [S1, unofficial].
**Strengths:** Combines the benefits of uniform exploration and occupied-area focus in a single pass [S1, unofficial].
**Limitations:** Does not guarantee a fixed number of occupied samples if the grid is sparse [S1, unofficial].

## Background
This method is part of the voxel operations toolkit in modern neural volume rendering pipelines, specifically designed to optimize sampling strategies for sparse voxel grids [S1, unofficial]. It is implemented in libraries such as `faster-occgrid` [S1, unofficial].

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
