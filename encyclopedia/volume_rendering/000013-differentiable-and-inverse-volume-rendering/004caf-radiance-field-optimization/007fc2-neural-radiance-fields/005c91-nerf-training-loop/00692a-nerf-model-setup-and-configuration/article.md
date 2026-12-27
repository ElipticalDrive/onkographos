# NeRF Model Setup and Configuration
Also called: NeRF Initialization, NeRF Scene Setup

## Overview
This method initializes the NeRF model's geometry and texture modules, scene bounding volume, occupancy grids, and sampling parameters based on whether a learned background is enabled [S1, unofficial]. It establishes the coordinate space and sampling constants required before the first training iteration, distinguishing itself from sibling methods by configuring static scene representations (AABB vs. unbounded sphere) and derived sampling values rather than dynamic weight updates or architectural changes [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Configuration object `self.config` (containing `learned_background`, `grid_prune`, `num_samples_per_ray`, `radius`), scene bounding box `self.scene_aabb`, and current step `global_step` [S1, unofficial].
- **Outputs:** Initialized model state including `occupancy_grid`, `near_plane`, `far_plane`, `cone_angle`, `render_step_size`, and `contraction_type` [S1, unofficial].

**Data Structures:**
- `occupancy_grid`: A 3D grid storing occupancy probabilities for pruning [S1, unofficial].
  - **Fields:** `roi_aabb` (Axis-Aligned Bounding Box), `resolution` (integer, side length of the cubic grid), `contraction_type` (enum) [S1, unofficial].
  - **Layout:** Not given in the sources. [G] Typically implemented as a dense 3D array or sparse hash map depending on the framework.
- `ContractionType`: Enum with values `AABB` and `UN_BOUNDED_SPHERE` [S1, unofficial].

**Parameters:**
- `occupancy_grid_res`: Integer. 256 if `learned_background` is true; 128 otherwise [S1, unofficial].
- `near_plane`: Float or `None`. 0.2 if `learned_background` is true; `None` otherwise [S1, unofficial].
- `far_plane`: Float or `None`. $10^4$ if `learned_background` is true; `None` otherwise [S1, unofficial].
- `cone_angle`: Float. Calculated as $10^{(\log_{10}(\text{far\_plane}) / \text{num\_samples\_per\_ray})} - 1$ if `learned_background` is true; 0.0 otherwise [S1, unofficial].
- `render_step_size`: Float. 0.01 if `learned_background` is true; $1.732 \times 2 \times \text{radius} / \text{num\_samples\_per\_ray}$ otherwise [S1, unofficial].

**Numbered Steps:**
1. **Determine Contraction and Bounds:**
   - If `self.config.learned_background` is true: set `contraction_type = ContractionType.UN_BOUNDED_SPHERE`, `near_plane = 0.2`, `far_plane = 1e4`, `occupancy_grid_res = 256`, `render_step_size = 0.01`, and `cone_angle = 10 ** (\log_{10}(\text{far\_plane}) / \text{self.config.num\_samples\_per\_ray}) - 1` [S1, unofficial].
   - Else (`learned_background` is false): set `contraction_type = ContractionType.AABB`, `near_plane = None`, `far_plane = None`, `occupancy_grid_res = 128`, `render_step_size = 1.732 \times 2 \times \text{self.config.radius} / \text{self.config.num\_samples\_per\_ray}`, and `cone_angle = 0.0` [S1, unofficial].
2. **Initialize Occupancy Grid (if pruning enabled):**
   - If `self.config.grid_prune` is true: create `self.occupancy_grid` with `roi_aabb = self.scene_aabb`, `resolution = self.occupancy_grid_res`, and `contraction_type = self.contraction_type` [S1, unofficial].
3. **Define Occupancy Evaluation Function:**
   - Define `occ_eval_fn(x)` which returns `density[..., None] * self.render_step_size` [S1, unofficial]. [G] `density` refers to the raw density output of the NeRF network at query points `x`.
4. **Update Loop (Runtime):**
   - In the training step `update_step`: if training and `self.config.grid_prune` is true, update `self.occupancy_grid` every `global_step` using `occ_eval_fn` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class NeRFSetup:
    def __init__(self, config, scene_aabb):
        self.config = config
        self.scene_aabb = scene_aabb
        self.occupancy_grid = None
        self.contraction_type = None
        self.near_plane = None
        self.far_plane = None
        self.cone_angle = None
        self.render_step_size = None
        self.occ_eval_fn = None
        self._setup()

    def _setup(self):
        if self.config.learned_background:
            self.contraction_type = "UN_BOUNDED_SPHERE"
            self.near_plane = 0.2
            self.far_plane = 1e4
            self.occupancy_grid_res = 256
            self.render_step_size = 0.01
            self.cone_angle = 10 ** (math.log10(self.far_plane) / self.config.num_samples_per_ray) - 1
        else:
            self.contraction_type = "AABB"
            self.near_plane = None
            self.far_plane = None
            self.occupancy_grid_res = 128
            self.render_step_size = 1.732 * 2 * self.config.radius / self.config.num_samples_per_ray
            self.cone_angle = 0.0

        if self.config.grid_prune:
            # [G] Source specifies initialization with these three fields; internal grid allocation is framework-dependent
            self.occupancy_grid = OccupancyGrid(
                roi_aabb=self.scene_aabb,
                resolution=self.occupancy_grid_res,
                contraction_type=self.contraction_type
            )

        def occ_eval_fn(density):
            return density[..., None] * self.render_step_size

        self.occ_eval_fn = occ_eval_fn

    def update_step(self, global_step, density):
        if self.config.grid_prune and self.occupancy_grid is not None:
            # [G] Source states update occurs every global_step; implementation typically wraps this in a frequency check
            self.occupancy_grid.update(self.occ_eval_fn(density))

class OccupancyGrid:
    def __init__(self, roi_aabb, resolution, contraction_type):
        self.roi_aabb = roi_aabb
        self.resolution = resolution
        self.contraction_type = contraction_type
        # [G] Initialize grid storage
        self.data = None

    def update(self, occupancy_values):
        # [G] Source does not specify internal update logic; typically merges density values into grid cells
        pass
```

**Edge Cases and Pitfalls:**
- **Precision:** The calculation of `cone_angle` involves logarithms and exponentials. Ensure floating-point precision is maintained. [G]
- **Bounded vs. Unbounded:** Using `AABB` contraction with `learned_background=True` or `UN_BOUNDED_SPHERE` with `learned_background=False` is incorrect per the source logic. [S1, unofficial]
- **Radius Dependency:** For bounded scenes, `render_step_size` scales linearly with `self.config.radius`. If `radius` is not defined or zero, this will fail. [S1, unofficial]

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G] Standard grid allocation is $O(N^3)$ where $N = \text{occupancy\_grid\_res}$.
- **Memory Complexity:** Not given in the sources. [G] Occupancy grid requires $O(N^3)$ space.
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Strengths:** Provides a robust default configuration for both bounded and unbounded scenes. [S1, unofficial]
- **Limitations:** Static configuration; does not adapt to scene content dynamically without the `grid_prune` update loop. [S1, unofficial]
- **When to use:** At the start of any NeRF training pipeline. [G]
- **When not to use:** When using alternative scene representations (e.g., explicit meshes) or non-NeRF methods. [G]

## Background
This configuration logic originates from the implementation details of the NeRF framework, specifically as documented in the GSDF repository [S1, unofficial]. It addresses the need to map 3D coordinates to a normalized space suitable for neural network training, handling both bounded indoor scenes and unbounded outdoor scenes [S1, unofficial].

## Sources
[S1] GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
