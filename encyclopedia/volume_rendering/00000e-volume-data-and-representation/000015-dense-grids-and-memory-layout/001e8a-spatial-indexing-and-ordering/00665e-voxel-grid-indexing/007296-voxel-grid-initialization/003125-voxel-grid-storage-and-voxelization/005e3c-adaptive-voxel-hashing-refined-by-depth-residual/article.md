# Adaptive Voxel Hashing Refined by Depth Residual

Also called: Adaptive resolution built from existing infrastructure, tsdf::AdaptiveGrid

## Overview
Adaptive Voxel Hashing Refined by Depth Residual is a hierarchical volume representation that fuses depth data into a stack of uniform voxel grids with halving voxel sizes, refining only those blocks where the depth systematically deviates from the coarser surface [S1, unofficial]. It replaces the retired octree trial by using depth residuals to drive dynamic allocation, allowing finer resolution (e.g., 5 mm) only where necessary while maintaining free-space carving across all levels [S1, unofficial]. Unlike uniform grids, it reduces memory usage and meshing overhead by concentrating detail, and unlike octrees, it leverages existing uniform grid infrastructure for stamps, garbage collection, and extraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of `FrameInput` sets, each containing host or device depth maps and optional color data [S1, unofficial].
*   **Output:** A stack of uniform voxel grids, one per level, containing TSDF values and color [S1, unofficial]. The grid exposes `owned_blocks(level)` for meshing [S1, unofficial].

**Data Structures:**
The core structure is `tsdf::AdaptiveGrid`, a Pimpl, move-only class [S1, unofficial].
*   **Level Stack:** A vector of uniform voxel grids [S1, unofficial]. Default voxel sizes are 2 cm, 1 cm, and 5 mm [S1, unofficial].
*   **Block Hashing:** Each level uses a hash map to store active blocks [S1, unofficial]. A block's parent in a coarser level is identified by halving its coordinate key (`key / 2`) in the coarser hash; no explicit parent pointers are stored [S1, unofficial].
*   **Residual Grid Attribute:** Each coarse level maintains a `residual` grid attribute associated with its blocks [S1, unofficial]. This attribute stores the sum of residuals and the count of samples per 2×2×2-voxel cell to track systematic offsets [S1, unofficial].
*   **Refinement Flags:** Tagged with the block's coordinate, indicating whether a block is refined, coarsening, or stable [S1, unofficial].

**Parameters:**
*   **Voxel Sizes:** Default stack: 2 cm, 1 cm, 5 mm [S1, unofficial].
*   **Sensor Floor:** The median offset of the coarsest level's blocks, representing the baseline sensor noise/bias [S1, unofficial].
*   **Refine Offset:** A threshold added to the sensor floor to trigger refinement [S1, unofficial].
*   **Calm Checks:** The number of consecutive checks below `floor + half_refine_offset` required to trigger coarsening [S1, unofficial].
*   **Dynamic TSDF Weight Cap:** 20 by default in live mode [S1, unofficial].
*   **Color Resolution:** Optional, e.g., 3840x2160 [S1, unofficial].
*   **Min Cells:** Must be between 1 and 64; zero depth is treated as missing [S1, unofficial].
*   **Sample Limit:** Cells stop accumulating samples at 8192 to prevent integer overflow in sum-of-squares calculations [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Create `tsdf::AdaptiveGrid` with device, allocator, and `AdaptiveGridConfig` specifying voxel sizes and thresholds [S1, unofficial].
2.  **Coarsest Level Fusion:** The coarsest level (e.g., 2 cm) fuses every incoming frame [S1, unofficial]. It integrates the full depth map, carving free space and updating TSDF values [S1, unofficial].
3.  **Residual Calculation (Per Set):**
    *   For each depth point, compute the residual: $R = \frac{TSDF_{coarse}(p)}{||\nabla TSDF_{coarse}(p)||}$, where $p$ is the depth point and the denominator is the gradient length (distance along the normal, independent of view angle) [S1, unofficial].
    *   Accumulate residuals per 2×2×2-voxel cell in the coarse level's residual grid attribute [S1, unofficial].
    *   Update cell statistics:
        *   Let $n$ be the sample count, $S_1$ be the sum of residuals, and $S_2$ be the sum of squared residuals [S1, unofficial].
        *   If $n \ge 8192$, stop updating the cell to keep the sum of squares inside an integer range [S1, unofficial].
        *   To maintain mean accuracy when halving counts (e.g., during GC or growth), halve the count and scale sums by the same ratio [S1, unofficial].
4.  **Systematic Offset Check:**
    *   For each cell, compute the systematic offset: $O = \bar{R}^2 - \frac{\sigma^2}{n}$, where $\bar{R}$ is the mean residual and $\sigma^2$ is the variance [S1, unofficial]. This formula cancels out sensor noise [S1, unofficial].
    *   Determine the sensor floor as the median offset of all coarsest blocks [S1, unofficial].
5.  **Refinement Decision:**
    *   A block refines if its offset $O$ exceeds $Floor + RefineOffset$ and the remaining noise is below a threshold [S1, unofficial].
    *   If a block refines, allocate it in the next finer level [S1, unofficial]. The finer level integrates the full depth map, but only allocates blocks masked by the refined coarser blocks (GPU mask) [S1, unofficial].
6.  **Coarsening Decision:**
    *   A block coarsens if its offset stays below $Floor + \frac{1}{2}RefineOffset$ for `calm_checks` consecutive checks [S1, unofficial].
    *   A block also coarsens if its surface is gone (cleared by Dynamic TSDF updates) [S1, unofficial].
    *   Coarsening removes the finer blocks associated with the coarsened parent [S1, unofficial].
    *   Blocks merely out of view retain their detail [S1, unofficial].
7.  **Integration:** Each level allocates and integrates once per set [S1, unofficial]. The finer levels integrate the whole frame to carve free space, using the mask to limit allocation [S1, unofficial].
8.  **Growth:** If a level's hash map fills, it grows [S1, unofficial]. The residual grid attribute is kept with the blocks to preserve history during removal, clearing, GC, and growth [S1, unofficial].
9.  **Extraction:** `owned_blocks(level)` lists the blocks to be meshed for each level [S1, unofficial]. The viewer meshes each level's owned blocks and draws them together [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VoxelBlockGrid:
    def __init__(self, voxel_size, device, allocator):
        self.voxel_size = voxel_size
        self.blocks = {}  # key -> BlockData
        self.device = device
        self.allocator = allocator

    def integrate(self, depth, color):
        # Integrates full depth map, carving free space
        pass

    def get_owned_blocks(self):
        return list(self.blocks.keys())

    def allocate_block(self, key):
        self.blocks[key] = BlockData()

    def remove_block(self, key):
        self.blocks.pop(key, None)

    def has_block(self, key):
        return key in self.blocks

    def get_block(self, key):
        return self.blocks.get(key)

    def blocks(self):
        return self.blocks.values()

    def refined_blocks(self):
        return [b for b in self.blocks.values() if b.refine]

class BlockData:
    def __init__(self):
        self.refine = False
        self.coarsen = False
        self.calm_count = 0
        self.residual_cells = {}  # 2x2x2 cell key -> CellStats

class CellStats:
    def __init__(self):
        self.n = 0
        self.sum_r = 0.0
        self.sum_r2 = 0.0

class AdaptiveGrid:
    def __init__(self, device, allocator, config):
        self.levels = []
        self.sensor_floor = 0.0
        self.refine_offset = config.refine_offset
        self.calm_checks = config.calm_checks
        self.levels.append(VoxelBlockGrid(config.voxel_sizes[0], device, allocator))
        for size in config.voxel_sizes[1:]:
            self.levels.append(VoxelBlockGrid(size, device, allocator))

    def fuse(self, frame_inputs):
        for frame_set in frame_inputs:
            self._fuse_coarsest(frame_set)
            self._accumulate_residual(frame_set)
            self._check_residuals()
            self._decide_refinement_coarsening()
            self._fuse_finer_levels(frame_set)

    def _fuse_coarsest(self, frame_set):
        self.levels[0].integrate(frame_set.depth, frame_set.color)

    def _accumulate_residual(self, frame_set):
        coarsest = self.levels[0]
        for block in coarsest.blocks():
            for cell_key, cell in block.residual_cells.items():
                if cell.n >= 8192:
                    continue  # Stop updating to keep sum of squares inside an int
                # Compute residual R = TSDF_coarse / ||grad||
                R = self._compute_residual(frame_set, cell_key)
                cell.sum_r += R
                cell.sum_r2 += R * R
                cell.n += 1
                # Halve if needed to preserve mean during GC/growth
                if cell.n % 2 == 0 and cell.n > 0:
                    cell.n //= 2
                    cell.sum_r /= 2.0
                    cell.sum_r2 /= 2.0

    def _compute_residual(self, frame_set, cell_key):
        # Placeholder for depth-to-TSDF lookup and gradient computation
        # Returns TSDF_coarse(p) / ||grad TSDF_coarse(p)||
        pass

    def _check_residuals(self):
        coarsest = self.levels[0]
        offsets = []
        for block in coarsest.blocks():
            cell_offsets = []
            for cell in block.residual_cells.values():
                if cell.n > 0:
                    mean_r = cell.sum_r / cell.n
                    var_r = (cell.sum_r2 / cell.n) - (mean_r ** 2)
                    offset = (mean_r ** 2) - (var_r / cell.n)
                    cell_offsets.append(offset)
            if cell_offsets:
                offsets.append(sum(cell_offsets) / len(cell_offsets))
        self.sensor_floor = self._median(offsets)
        for block in coarsest.blocks():
            block_offsets = []
            for cell in block.residual_cells.values():
                if cell.n > 0:
                    mean_r = cell.sum_r / cell.n
                    var_r = (cell.sum_r2 / cell.n) - (mean_r ** 2)
                    block_offsets.append((mean_r ** 2) - (var_r / cell.n))
            if not block_offsets:
                continue
            block_offset = sum(block_offsets) / len(block_offsets)
            if block_offset > self.sensor_floor + self.refine_offset:
                block.refine = True
            elif block_offset < self.sensor_floor + (self.refine_offset / 2):
                block.calm_count += 1
                if block.calm_count >= self.calm_checks:
                    block.coarsen = True
            else:
                block.calm_count = 0
                block.coarsen = False
                block.refine = False

    def _decide_refinement_coarsening(self):
        for i in range(1, len(self.levels)):
            coarse_level = self.levels[i-1]
            fine_level = self.levels[i]
            mask = [b.key for b in coarse_level.refined_blocks()]
            fine_level.integrate_with_mask(self.frame_set.depth, self.frame_set.color, mask)
            for block in fine_level.blocks():
                parent_key = block.key // 2
                parent = coarse_level.get_block(parent_key)
                if parent and parent.coarsen:
                    fine_level.remove_block(block.key)
                elif parent and parent.refine:
                    if not fine_level.has_block(block.key):
                        fine_level.allocate_block(block.key)

    def owned_blocks(self, level_index):
        return self.levels[level_index].get_owned_blocks()

    def stats(self, level_index):
        return self.levels[level_index].get_stats()

    def sensor_floor(self):
        return self.sensor_floor

    def set_refine_offset(self, offset):
        self.refine_offset = offset

    def _median(self, values):
        s = sorted(values)
        n = len(s)
        if n == 0: return 0.0
        mid = n // 2
        return s[mid] if n % 2 else (s[mid-1] + s[mid]) / 2.0
```

**Edge Cases and Pitfalls:**
*   **Calibration Error:** Refinement cannot distinguish between calibration errors (e.g., stale camera calibration) and actual shape changes, causing overlapping floors to refine incorrectly [S1, unofficial].
*   **Block Boundaries:** Small objects cut by block boundaries split their evidence, as a block is judged from only two sampled cells [S1, unofficial].
*   **Seams:** Seams between levels are not stitched; the viewer textures from the set's first camera only [S1, unofficial].
*   **Performance:** Each level submits its own allocate/integrate; `owned_blocks` compacts on the host, which can add latency [S1, unofficial].
*   **Sample Limit:** Cells stop at 8192 samples to prevent integer overflow in sum-of-squares calculations [S1, unofficial].
*   **Zero Depth:** Zero depth is treated as missing [S1, unofficial].
*   **Min Cells:** `min_cells` must be between 1 and 64; invalid values are refused [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Per-frame host time is dominated by fusion and remeshing [S1, unofficial]. On an Apple M5 Max, 7.2 ms per fused frame with 171 remeshes for 400 preloaded frames across three levels [S1, unofficial]. On a four-camera rig, ~24–29 sets/s, with ~16 ms per set at 1280×720 color and ~23 ms at 4K [S1, unofficial].
*   **Memory Complexity:** Reduces voxel count compared to uniform grids [S1, unofficial]. In an offline prototype, it used 0.86× the voxels of a uniform 1 cm grid [S1, unofficial].
*   **Accuracy:** Mesh accuracy is within 0.26 mm (accuracy) and 0.46 mm (coverage p95) of a uniform 5 mm grid, compared to 0.79 mm and 0.86 mm for a uniform 1 cm grid [S1, unofficial].
*   **Strengths:** Dynamic resolution adapts to scene complexity; leverages existing uniform grid infrastructure; reduces memory and meshing overhead [S1, unofficial].
*   **Limitations:** Seams between levels; sensitivity to calibration errors; small objects at block boundaries; host-side compaction latency [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Adaptive Voxel Hashing Refined by Depth Residual was introduced as part of the `tsdf::AdaptiveGrid` tier API in the `volumetric_kit_recon` project [S1, unofficial]. It replaces the retired octree trial (#138–#155) due to the complexity and overhead of octree-based approaches [S1, unofficial]. The method was promoted from a viewer prototype to the main `tsdf` tier, leveraging existing `VoxelBlockGrid` infrastructure for stamps, garbage collection, and extraction [S1, unofficial]. It is used in `adaptive_viewer` and drives end-to-end reconstruction on Replica, single-camera (Orbbec), and four-camera rigs [S1, unofficial].

## Sources
[S1] feat(tsdf): adaptive voxel hashing refined by depth residual, with a live viewer, https://github.com/taojin-6/volumetric_kit_recon/pull/169, fetched 2026-10-28 (unofficial)
