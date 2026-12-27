# Sample Uniform and Occupied Cells

Also called: Uniform and Occupied Cell Sampling

## Overview
This method generates a mixed set of voxel indices for volume rendering by combining uniformly random samples with samples drawn from occupied (non-empty) cells [S1, unofficial]. It addresses the need to balance exploration of the entire volume space with focused sampling on visible geometry, filtering out cells with invalid density values (specifically -1) [S1, unofficial]. It differs from [Volume Subset Extraction](5602-volume-subset-extraction.md) by returning a fixed-size random subset rather than all valid cells, and from [Empty-Brick Threshold Calculation](8812-empty-brick-threshold-calculation.md) by operating on individual cells rather than hierarchical bricks [S1, unofficial].

## How it works
**Inputs:**
- `n`: Integer, number of samples to draw per level [S1, unofficial].
- `self.levels`: Integer, number of hierarchical levels in the grid [S1, unofficial].
- `self.cells_per_lvl`: Integer, number of cells per level [S1, unofficial].
- `self.device`: Device identifier (e.g., 'cuda') [S1, unofficial].
- `self.occs`: Tensor of occupancy values [S1, unofficial].
- `self.binaries`: List of tensors, one per level, containing binary occupancy masks [S1, unofficial].
- `self.grid.ijk.jdata[uniform_selector]`: Data structure containing pre-defined uniform indices [S2, unofficial].
- `self.grid.ijk_enabled.jdata`: Data structure containing indices of enabled/occupied voxels [S2, unofficial].

**Outputs:**
- `lvl_indices`: List of tensors, one per level, containing concatenated uniform and occupied indices filtered for validity [S1, unofficial].

**Data Structures:**
- `uniform_indices`: Tensor of random integer indices [S1, unofficial].
- `occupied_indices`: Tensor of occupied cell indices [S1, unofficial].
- `cell_ids`: Tensor mapping local indices to global grid IDs [S1, unofficial].

**Steps:**
1. Initialize `lvl_indices = []` [S1, unofficial].
2. Iterate through each level `lvl` from `0` to `self.levels - 1`:
    1. **Generate Uniform Samples:**
        - If using the standard method, generate `uniform_indices = torch.randint(self.cells_per_lvl, (n,), device=self.device)` [S1, unofficial].
        - If using the variant, retrieve uniform `ijks` from `self.grid.ijk.jdata[uniform_selector]` [S2, unofficial].
    2. **Compute Global IDs:**
        - Compute `cell_ids = lvl * self.cells_per_lvl + uniform_indices` [S1, unofficial].
    3. **Filter Uniform Samples:**
        - Filter `uniform_indices` to keep only those where `self.occs[cell_ids] >= 0.0` [S1, unofficial].
    4. **Generate Occupied Samples:**
        - Get `occupied_indices = torch.nonzero(self.binaries[lvl].flatten())[:, 0]` [S1, unofficial].
        - If `n < len(occupied_indices)`, select `n` random indices from `occupied_indices` using `torch.randint(len(occupied_indices), (n,), device=self.device)` [S1, unofficial].
        - Alternatively, retrieve occupied `ijks` from `self.grid.ijk_enabled.jdata` and subset if `n < len(occupied_ijks)` [S2, unofficial].
    5. **Combine and Store:**
        - Concatenate `uniform_indices` and `occupied_indices` along dimension 0: `indices = torch.cat([uniform_indices, occupied_indices], dim=0)` [S1, unofficial].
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
        uniform_indices = torch.randint(
            self.cells_per_lvl, 
            (n,), 
            device=self.device
        )
        
        # 2. Compute global cell IDs for uniform samples
        cell_ids = lvl * self.cells_per_lvl + uniform_indices
        
        # 3. Filter uniform indices based on occupancy
        uniform_indices = uniform_indices[self.occs[cell_ids] >= 0.0]
        
        # 4. Generate occupied indices
        occupied_indices = torch.nonzero(
            self.binaries[lvl].flatten()
        )[:, 0]
        
        # 5. Sample n occupied indices if more are available
        if len(occupied_indices) > n:
            occupied_indices = occupied_indices[
                torch.randint(
                    len(occupied_indices), 
                    (n,), 
                    device=self.device
                )
            ]
        
        # 6. Concatenate
        indices = torch.cat([uniform_indices, occupied_indices], dim=0)
        
        # 7. Append to result
        lvl_indices.append(indices)
        
    return lvl_indices
```

**Edge Cases and Pitfalls:**
- **Precision:** Ensure `torch.randint` and tensor operations are performed on the correct device (`self.device`) to avoid synchronization errors [G].
- **Boundaries:** If `self.binaries[lvl]` is empty, `occupied_indices` will be empty, resulting in only uniform samples being returned for that level [S1, unofficial].
- **Degenerate Input:** If `self.occs` contains -1 for all cells, `uniform_indices` will be filtered out completely, potentially resulting in an empty list if no occupied cells exist [S1, unofficial].

## Subtopics

### Grid Cell Collection via Occupancy Filtering
This variant returns all valid cells of the grid rather than a fixed-size random subset [S1, unofficial]. It filters out cells with -1 density (non-visible to any camera) [S1, unofficial]. It is chosen when exhaustive iteration over visible geometry is required, such as for global statistics or full-volume processing, rather than stochastic sampling [S1, unofficial]. The method iterates through levels, computes global `cell_ids = lvl * self.cells_per_lvl + self.grid_indices`, and filters `self.grid_indices` where `self.occs[cell_ids] >= 0.0` [S1, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Performance:** Not given in the sources.
**Strengths:** Not given in the sources.
**Limitations:** Does not guarantee a fixed number of occupied samples if the grid is sparse [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
