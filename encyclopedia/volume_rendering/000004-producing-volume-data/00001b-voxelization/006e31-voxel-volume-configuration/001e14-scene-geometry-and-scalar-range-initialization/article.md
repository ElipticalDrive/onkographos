# Scene Geometry and Scalar Range Initialization

Also called: BuildSceneGeometry

## Overview
Constructs the scene geometry and scalar ranges for volume rendering by aggregating Adaptive Mesh Refinement (AMR) box data, computing global bounding boxes via MPI, applying normalization scaling, and determining scalar value ranges (original and processed) including optional logarithmic scaling [S1, unofficial]. It solves the problem of initializing a consistent spatial and coordinate system for distributed AMR datasets, ensuring that all ranks agree on the global extent and value distribution before rendering [S1, unofficial].

## How it works
**Inputs:**
- `ownedLevels`: A vector of pointers to `MultiFab` objects, where each `MultiFab` represents a level in the AMR hierarchy [S1, unofficial].
- `levelGeometry`: A vector of geometry objects corresponding to each level, providing problem domain lower bounds (`probLo`) and cell sizes (`cellSize`) [S1, unofficial].
- `options`: A configuration structure containing:
  - `minLevel`, `maxLevel`: Integer bounds for the AMR levels to process [S1, unofficial].
  - `component`: Integer index specifying which component of the `MultiFab` to use for scalar values [S1, unofficial].
  - `logScaleInput`: Boolean flag to enable logarithmic scaling [S1, unofficial].
  - `noDataError`, `invalidScalarError`: Error messages for runtime exceptions [S1, unofficial].

**Outputs:**
- `scene`: A `VolumeRenderer::Scene` object populated with:
  - `ownedLevels`: The input AMR levels [S1, unofficial].
  - `localBoxes`: A list of `AmrBox` objects representing local geometry [S1, unofficial].
  - `globalMinOriginal`, `globalMaxOriginal`: The global bounding box in original coordinates [S1, unofficial].
  - `globalMin`, `globalMax`: The global bounding box after scaling [S1, unofficial].
  - `explicitBounds`: The bounding box with padding [S1, unofficial].
  - `originalScalarRange`: The min/max scalar values in original data [S1, unofficial].
  - `processedScalarRange`: The min/max scalar values after transformation [S1, unofficial].
  - `scalarTransform`: Transformation parameters for scalar mapping [S1, unofficial].

**Data Structures:**

`VolumeRenderer::AmrBox` layout:
- `cellDimensions`: `amrex::IntVect` (3 integers) [S1, unofficial].
- `validBox`: `amrex::Box` (defines the valid region) [S1, unofficial].
- `values`: `const array reference` from `MultiFab` [S1, unofficial].
- `component`: `int` (component index) [S1, unofficial].
- `minCorner`: `Vec3` (3 floats, physical coordinates) [S1, unofficial].
- `maxCorner`: `Vec3` (3 floats, physical coordinates) [S1, unofficial].

`LocalScalarStats` layout:
- `minValue`: `amrex::Real` (float/double), initialized to $+\infty$ [S1, unofficial].
- `maxValue`: `amrex::Real` (float/double), initialized to $-\infty$ [S1, unofficial].
- `minPositive`: `amrex::Real` (float/double), initialized to $+\infty$ [S1, unofficial].
- `finiteCount`: `amrex::Long` (long integer), initialized to 0 [S1, unofficial].

**Steps:**

1. **Validate Inputs:**
   - If `ownedLevels` is null or `ownedLevels->size() != levelGeometry.size()`, throw `std::invalid_argument` [S1, unofficial].

2. **Initialize Scene Object:**
   - Move `ownedLevels` into `scene.ownedLevels` [S1, unofficial].
   - Reserve 64 slots for `scene.localBoxes` [S1, unofficial].
   - Initialize `localMinOriginal` and `localMaxOriginal` to $+\infty$ and $-\infty$ respectively [S1, unofficial].
   - Set `hasLocalBoxes = false` [S1, unofficial].
   - Initialize `localScalarStats` with default values [S1, unofficial].

3. **Iterate Levels:**
   - Loop `level` from `options.minLevel` to `options.maxLevel` [S1, unofficial].
   - If `level < 0` or `level >= scene.ownedLevels->size()`, skip [S1, unofficial].
   - Get `MultiFab mf` from `ownedLevels[level]` [S1, unofficial].
   - If `mf.size() == 0`, skip [S1, unofficial].

4. **Compute Local Scalar Statistics:**
   - Call `reduceLocalScalarStats(mf, options.component)` to compute `LocalScalarStats` for the current `MultiFab` [S1, unofficial].
   - Merge results into `localScalarStats` (sum `finiteCount`, update min/max/positive min) [S1, unofficial].

5. **Iterate Valid Boxes:**
   - Use `amrex::MFIter` to iterate valid boxes in `mf` [S1, unofficial].
   - Get `box`, `lo` (smallEnd), `hi` (bigEnd) [S1, unofficial].
   - Compute dimensions `nx = hi[0] - lo[0] + 1`, `ny = hi[1] - lo[1] + 1`, `nz = hi[2] - lo[2] + 1` [S1, unofficial].
   - If any dimension $\le 0$, skip [S1, unofficial].
   - Get `geom` from `levelGeometry[level]` [S1, unofficial].
   - Compute `minCorner` and `maxCorner` for the box:
     $$ \text{minCorner}[x] = \text{geom.probLo}[x] + \text{lo}[x] \times \text{geom.cellSize}[x] $$
     $$ \text{maxCorner}[x] = \text{geom.probLo}[x] + (\text{hi}[x] + 1) \times \text{geom.cellSize}[x] $$
     for $x \in \{0, 1, 2\}$ [S1, unofficial].
   - Update `localMinOriginal` and `localMaxOriginal` using the component min/max values from the box data [S1, unofficial].
   - Set `hasLocalBoxes = true` [S1, unofficial].
   - Create `AmrBox` with `minCorner`, `maxCorner`, and push to `scene.localBoxes` [S1, unofficial].

6. **Compute Global Bounding Box (Original):**
   - Gather `localMinOriginal` and `localMaxOriginal` arrays to all ranks using `MPI_Allreduce` with `MPI_MIN` and `MPI_MAX` respectively [S1, unofficial].
   - Result: `globalMinOriginal` and `globalMaxOriginal` [S1, unofficial].

7. **Compute Global Scale Factor:**
   - Compute `globalExtentOriginal` as `globalMaxOriginal - globalMinOriginal` [S1, unofficial].
   - Find `minExtent` as the minimum non-zero finite axis length of `globalExtentOriginal` [S1, unofficial].
   - Set `globalScale = 1.0 / minExtent` [S1, unofficial].
   - If `minExtent <= 0` or not finite, set `globalScale = 1.0` [S1, unofficial].
   - If `globalScale` is not finite or $\le 0$, reset `globalScale = 1.0` [S1, unofficial].

8. **Apply Global Scale:**
   - If `globalScale != 1.0`, multiply all `AmrBox` `minCorner`/`maxCorner`, `globalMinOriginal`, and `globalMaxOriginal` by `globalScale` [S1, unofficial].

9. **Compute Final Global Bounding Box (Scaled):**
   - Compute `globalMin` and `globalMax` from the scaled boxes using `MPI_Allreduce` (`MPI_MIN`/`MPI_MAX`) [S1, unofficial].

10. **Compute Explicit Bounds:**
    - Compute `extent = globalMax - globalMin` [S1, unofficial].
    - Compute `maxExtent = max(axis extents)` [S1, unofficial].
    - Compute `paddingAmount = maxExtent * 0.05` if `maxExtent > 0`, else `1.0` [S1, unofficial].
    - Set `scene.explicitBounds.minCorner = globalMin - padding` [S1, unofficial].
    - Set `scene.explicitBounds.maxCorner = globalMax + padding` [S1, unofficial].
    - Set `scene.hasExplicitBounds = true` [S1, unofficial].

11. **Gather Scalar Statistics:**
    - Determine `localOriginalMinSend` and `localOriginalMaxSend` based on `localScalarStats.finiteCount > 0` [S1, unofficial].
    - Send via `MPI_Allreduce` (`MPI_MIN`/`MPI_MAX`) to get `globalOriginalScalarMin` and `globalOriginalScalarMax` [S1, unofficial].
    - Sum `finiteCount` via `MPI_SUM` to get `globalOriginalFiniteCount` [S1, unofficial].

12. **Set Original Scalar Range:**
    - If `globalOriginalFiniteCount > 0` and both min/max are finite, set `scene.originalScalarRange = makeScalarRange(globalOriginalScalarMin, globalOriginalScalarMax)` and `scene.hasOriginalScalarRange = true` [S1, unofficial].

13. **Logarithmic Scaling (Optional):**
    - If `options.logScaleInput` is true:
      - Gather `globalPositiveMin` (min of positive values) via `MPI_MIN` [S1, unofficial].
      - Count `globalPositiveCount` via `MPI_SUM` [S1, unofficial].
      - If `globalPositiveCount <= 0` or `globalPositiveMin` not finite or $\le 0$, throw `std::runtime_error` "Log scaling requested but no positive scalar values were found." [S1, unofficial].
      - Compute `processedMin = log(globalPositiveMin)` [S1, unofficial].
      - Compute `processedMax = log(max(globalOriginalScalarMax, globalPositiveMin))` [S1, unofficial].
      - Set `scene.processedScalarRange = makeScalarRange(processedMin, processedMax)` [S1, unofficial].
      - Set `scene.hasProcessedScalarRange = true` [S1, unofficial].
      - Set `scene.scalarTransform.processedMin = processedMin` [S1, unofficial].
      - Set `scene.scalarTransform.processedMax = processedMax` [S1, unofficial].
      - Set `scene.scalarTransform.inverseProcessedSpan = 1.0 / (processedMax - processedMin)` [S1, unofficial].
      - Set `scene.scalarTransform.positiveFloor = globalPositiveMin` [S1, unofficial].

14. **Edge Cases and Pitfalls:**
    - If `hasLocalBoxes` is false (no boxes processed), reset `localMinOriginal` to `max()` and `localMaxOriginal` to `-max()` to indicate empty range [S1, unofficial].
    - If `globalMin > globalMax` on any axis, throw `std::runtime_error` with `options.noDataError` [S1, unofficial].
    - If `processedMin` or `processedMax` is not finite, throw `std::runtime_error` with `options.invalidScalarError` [S1, unofficial].
    - If `processedMin == processedMax`, set `processedMax = processedMin + 1.0` to avoid division by zero [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def is_finite(val):
    return math.isfinite(val)

def mpi_allreduce(value, op):
    # Simplified MPI_Allreduce for single-process demonstration.
    # In a real MPI environment, this performs a collective reduction.
    return value

def make_scalar_range(min_val, max_val):
    return (min_val, max_val)

def get_component_min_max(mf, box, component):
    # Placeholder for extracting min/max scalar values from a MultiFab box.
    # Returns a tuple (min_val, max_val).
    return (0.0, 1.0)

class LocalScalarStats:
    def __init__(self):
        self.min_value = float('inf')
        self.max_value = float('-inf')
        self.min_positive = float('inf')
        self.finite_count = 0
        self.positive_count = 0

class AmrBox:
    def __init__(self, cell_dimensions, valid_box, values, component, min_corner, max_corner):
        self.cell_dimensions = cell_dimensions
        self.valid_box = valid_box
        self.values = values
        self.component = component
        self.min_corner = min_corner
        self.max_corner = max_corner

class Scene:
    def __init__(self):
        self.owned_levels = None
        self.local_boxes = [None] * 64
        self.global_min_original = [0.0, 0.0, 0.0]
        self.global_max_original = [0.0, 0.0, 0.0]
        self.global_min = [0.0, 0.0, 0.0]
        self.global_max = [0.0, 0.0, 0.0]
        self.explicit_bounds = type('ExplicitBounds', (), {'min_corner': [0.0, 0.0, 0.0], 'max_corner': [0.0, 0.0, 0.0]})()
        self.has_explicit_bounds = False
        self.original_scalar_range = None
        self.has_original_scalar_range = False
        self.processed_scalar_range = None
        self.has_processed_scalar_range = False
        self.scalar_transform = type('ScalarTransform', (), {'processed_min': 0.0, 'processed_max': 0.0, 'inverse_processed_span': 0.0, 'positive_floor': 0.0})()

def reduce_local_scalar_stats(mf, component):
    # Simulates GPU reduce kernel: checks finiteness, returns stats.
    # Returns a LocalScalarStats object.
    stats = LocalScalarStats()
    # In reality, this iterates over the MultiFab data.
    return stats

def build_scene_geometry(owned_levels, level_geometry, options):
    # 1. Validate Inputs
    if owned_levels is None or len(owned_levels) != len(level_geometry):
        raise ValueError("Invalid input levels")

    # 2. Initialize Scene Object
    scene = Scene()
    scene.owned_levels = owned_levels
    scene.local_boxes = [None] * 64
    local_min_original = [float('inf')] * 3
    local_max_original = [float('-inf')] * 3
    has_local_boxes = False
    local_scalar_stats = LocalScalarStats()

    # 3. Iterate Levels
    for level in range(options.min_level, options.max_level + 1):
        if level < 0 or level >= len(scene.owned_levels):
            continue
        
        mf = scene.owned_levels[level]
        if mf.size() == 0:
            continue

        # 4. Compute Local Scalar Statistics
        stats = reduce_local_scalar_stats(mf, options.component)
        local_scalar_stats.finite_count += stats.finite_count
        local_scalar_stats.min_value = min(local_scalar_stats.min_value, stats.min_value)
        local_scalar_stats.max_value = max(local_scalar_stats.max_value, stats.max_value)
        local_scalar_stats.min_positive = min(local_scalar_stats.min_positive, stats.min_positive)
        local_scalar_stats.positive_count += stats.positive_count

        # 5. Iterate Valid Boxes
        geom = level_geometry[level]
        for box in mf.valid_boxes():
            lo = box.small_end
            hi = box.big_end
            nx = hi[0] - lo[0] + 1
            ny = hi[1] - lo[1] + 1
            nz = hi[2] - lo[2] + 1
            
            if nx <= 0 or ny <= 0 or nz <= 0:
                continue

            min_corner = [0.0, 0.0, 0.0]
            max_corner = [0.0, 0.0, 0.0]
            for x in range(3):
                min_corner[x] = geom.prob_lo[x] + lo[x] * geom.cell_size[x]
                max_corner[x] = geom.prob_lo[x] + (hi[x] + 1) * geom.cell_size[x]

            # Update local min/max original
            box_min, box_max = get_component_min_max(mf, box, options.component)
            for x in range(3):
                local_min_original[x] = min(local_min_original[x], box_min)
                local_max_original[x] = max(local_max_original[x], box_max)

            has_local_boxes = True
            amr_box = AmrBox(
                cell_dimensions=[nx, ny, nz],
                valid_box=box,
                values=mf.values,
                component=options.component,
                min_corner=min_corner,
                max_corner=max_corner
            )
            scene.local_boxes.append(amr_box)

    # Edge Case: No boxes processed
    if not has_local_boxes:
        local_min_original = [float('inf')] * 3
        local_max_original = [float('-inf')] * 3

    # 6. Compute Global Bounding Box (Original)
    global_min_original = [0.0, 0.0, 0.0]
    global_max_original = [0.0, 0.0, 0.0]
    for i in range(3):
        global_min_original[i] = mpi_allreduce(local_min_original[i], op='min')
        global_max_original[i] = mpi_allreduce(local_max_original[i], op='max')

    # 7. Compute Global Scale Factor
    global_extent_original = [global_max_original[i] - global_min_original[i] for i in range(3)]
    finite_extents = [e for e in global_extent_original if e > 0 and is_finite(e)]
    min_extent = min(finite_extents) if finite_extents else 0.0
    if min_extent <= 0 or not is_finite(min_extent):
        global_scale = 1.0
    else:
        global_scale = 1.0 / min_extent
    
    if not is_finite(global_scale) or global_scale <= 0:
        global_scale = 1.0

    # 8. Apply Global Scale
    if global_scale != 1.0:
        for box in scene.local_boxes:
            box.min_corner = [c * global_scale for c in box.min_corner]
            box.max_corner = [c * global_scale for c in box.max_corner]
        global_min_original = [c * global_scale for c in global_min_original]
        global_max_original = [c * global_scale for c in global_max_original]

    # 9. Compute Final Global Bounding Box (Scaled)
    global_min = [float('inf')] * 3
    global_max = [float('-inf')] * 3
    for box in scene.local_boxes:
        for i in range(3):
            global_min[i] = min(global_min[i], box.min_corner[i])
            global_max[i] = max(global_max[i], box.max_corner[i])
    for i in range(3):
        global_min[i] = mpi_allreduce(global_min[i], op='min')
        global_max[i] = mpi_allreduce(global_max[i], op='max')

    # 10. Compute Explicit Bounds
    extent = [global_max[i] - global_min[i] for i in range(3)]
    max_extent = max(extent)
    padding_amount = max_extent * 0.05 if max_extent > 0 else 1.0
    padding = [padding_amount] * 3
    scene.explicit_bounds.min_corner = [global_min[i] - padding[i] for i in range(3)]
    scene.explicit_bounds.max_corner = [global_max[i] + padding[i] for i in range(3)]
    scene.has_explicit_bounds = True

    # 11. Gather Scalar Statistics
    if local_scalar_stats.finite_count > 0:
        local_min_send = local_scalar_stats.min_value
        local_max_send = local_scalar_stats.max_value
    else:
        local_min_send = float('inf')
        local_max_send = float('-inf')
    
    global_original_scalar_min = mpi_allreduce(local_min_send, op='min')
    global_original_scalar_max = mpi_allreduce(local_max_send, op='max')
    global_original_finite_count = mpi_allreduce(local_scalar_stats.finite_count, op='sum')

    # 12. Set Original Scalar Range
    if global_original_finite_count > 0 and is_finite(global_original_scalar_min) and is_finite(global_original_scalar_max):
        scene.original_scalar_range = make_scalar_range(global_original_scalar_min, global_original_scalar_max)
        scene.has_original_scalar_range = True

    # 13. Logarithmic Scaling (Optional)
    if options.log_scale_input:
        global_positive_min = mpi_allreduce(local_scalar_stats.min_positive, op='min')
        global_positive_count = mpi_allreduce(local_scalar_stats.positive_count, op='sum')
        
        if global_positive_count <= 0 or not is_finite(global_positive_min) or global_positive_min <= 0:
            raise RuntimeError("Log scaling requested but no positive scalar values were found.")
        
        processed_min = math.log(global_positive_min)
        processed_max = math.log(max(global_original_scalar_max, global_positive_min))
        
        scene.processed_scalar_range = make_scalar_range(processed_min, processed_max)
        scene.has_processed_scalar_range = True
        scene.scalar_transform.processed_min = processed_min
        scene.scalar_transform.processed_max = processed_max
        scene.scalar_transform.inverse_processed_span = 1.0 / (processed_max - processed_min)
        scene.scalar_transform.positive_floor = global_positive_min

    # 14. Edge Cases and Pitfalls
    if any(global_min[i] > global_max[i] for i in range(3)):
        raise RuntimeError(options.no_data_error)
    
    if options.log_scale_input:
        if not is_finite(processed_min) or not is_finite(processed_max):
            raise RuntimeError(options.invalid_scalar_error)
        if processed_min == processed_max:
            scene.scalar_transform.processed_max = processed_min + 1.0

    return scene
```

## Subtopics

### [Data Bounds Determination](3997-data-bounds-determination.md)
Data Bounds Determination is a preprocessing procedure that establishes the minimum and maximum scalar values ($v_{min}, v_{max}$) for a volume dataset to enable consistent color mapping. It solves the problem of outlier sensitivity and cross-file consistency in volume rendering by selecting a scalar range from three available strategies: manual user specification, percentile-based filtering, or global extremum selection.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of AMR levels and boxes, $O(L + B)$, where $L$ is the number of levels and $B$ is the total number of boxes [G]. MPI communication adds a constant factor per level/box aggregation [G].
- **Memory Complexity:** Linear with respect to the number of boxes, $O(B)$, to store `AmrBox` structures [G]. Scalar statistics require constant space per rank [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of MPI ranks due to parallel reduction operations (`MPI_Allreduce`) [G].
- **Strengths:** Handles distributed AMR data efficiently, provides robust scalar range detection including logarithmic scaling, and ensures consistent global bounding boxes [G].
- **Limitations:** Requires all ranks to participate in MPI reductions, which can be a bottleneck for very large numbers of small boxes [G]. Logarithmic scaling requires positive values [G].
- **When to use:** When initializing a volume renderer for AMR datasets that require consistent scalar mapping and global bounding box computation [G].
- **When not:** When scalar ranges are known a priori and do not need to be computed from data, or when logarithmic scaling is not needed and data contains no positive values [G].

## Background
Originated in the `amrVolumeRenderer` project by Ben Wibking [S1, unofficial]. It is part of the volume rendering pipeline for Adaptive Mesh Refinement (AMR) data, specifically handling the initialization of scene geometry and scalar ranges [S1, unofficial].

## Sources
[S1] BenWibking/amrVolumeRenderer, https://github.com/BenWibking/amrVolumeRenderer, fetched 2026-10-26 (unofficial)
