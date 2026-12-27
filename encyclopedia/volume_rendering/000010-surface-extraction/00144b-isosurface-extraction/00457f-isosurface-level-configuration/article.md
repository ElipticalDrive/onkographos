# Isosurface Level Configuration

Also called: Contour Value, Threshold Value

## Overview
Isosurface Level Configuration specifies the scalar threshold value used to slice a discretized volume field for surface generation [S2]. It acts as a filter that selects cells based on a scalar value range, determining which grid cells participate in the extraction while ignoring those below the threshold [S1, unofficial][S2].

## How it works
### Inputs and Outputs
- **Input**: A scalar volume grid $V$ and a target threshold level $L$ [S2].
- **Output**: A set of active cell indices where the surface generation algorithm will operate [S2].
- **Output**: Grid cells with values below $L$ are excluded from the extraction process [S2].

### Data Structures
The configuration filters access to the grid without modifying the underlying data structure [G]. For binary occupancy conventions, a voxel is marked active if its value satisfies $v_{ijk} \ge L$ (or $v_{ijk} < L$ depending on the inside/outside convention) [G].

### Steps
1. **Receive Level**: Accept the scalar threshold $L$ from user input or an automatic computation routine [S4, unofficial].
2. **Handle Special Sentinels**: If $L$ is NaN, $-\infty$, or $+\infty$, trigger automatic thresholding routines that map these values to specific mode indices [S4, unofficial].
3. **Apply Threshold Filter**: Iterate through the volume grid and mark cells as active if they satisfy the threshold condition relative to $L$ [S2].
4. **Volume-Enclosing Adjustment**: If targeting a specific enclosed volume, iteratively adjust $L$ using a binary search between the grid's minimum and maximum values until the target volume is matched [S5].

### Formulas
The basic selection criterion for a voxel $v$ to be considered active is:
$$ v \ge L $$
The binary search midpoint update rule is:
$$ L_{\text{mid}} = \frac{L_{\min} + L_{\max}}{2} $$
The iteration terminates when the absolute difference between the actual enclosed volume $V_{\text{actual}}$ and the target volume $V_{\text{target}}$ satisfies:
$$ |V_{\text{actual}} - V_{\text{target}}| < 0.001 \times V_{\text{target}} $$
or after 30 iterations [S5].

### Parameters
- **Isosurface Level ($L$)**: The scalar threshold value [S2].
  - **Phoenix Liquids**: Range $[0, 1]$. $L=0.5$ is optimal for visualizing the air-liquid interface [S2].
  - **Houdini Caches**: Range includes positive/negative values. $L=0.0$ is the correct halfway value [S2].
  - **Phoenix Smoke**: $L \approx 0.01$ [S2].
  - **Phoenix Temperature**: $L$ is several hundred (Kelvins) [S2].
  - **Depth Values**: Range $[1, 3]$ [S1, unofficial].

### Edge Cases and Pitfalls
- **Data Range Mismatch**: Using a default $L$ on data with a different numerical range results in incorrect geometry [S2].
- **Zoning Artifacts**: When calculating enclosed volumes for automatic thresholding, voxels hidden by zoning but within the display bounding box are included in the calculation, potentially skewing the result [S5].
- **Empty Shell Rendering**: By default, isosurface filters render as an empty shell [S3].
- **Interior Filling**: To fill the interior of an empty shell, a solid color or fog filter must be explicitly applied targeting the isosurface [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def configure_isosurface_level(volume_grid, level, target_volume=None):
    """
    Configures the isosurface extraction based on the scalar level.
    Args:
        volume_grid: 3D array of scalar values.
        level: The isosurface threshold value.
        target_volume: Optional target enclosed volume for binary search adjustment.
    Returns:
        active_level: The final threshold level to use.
        active_cells: A list of cell indices to process.
    """
    # Step 1 & 2: Handle special sentinel values for automatic thresholding [S4, unofficial]
    if math.isnan(level):
        # setThreshold(img, nvox, 2) for NaN [S4, unofficial]
        level = 0.0 # Exact computation not given in the sources.
    elif math.isinf(level) and level < 0:
        # setThreshold(img, nvox, 1) for -inf [S4, unofficial]
        level = 0.0 # Exact computation not given in the sources.
    elif math.isinf(level) and level > 0:
        # setThreshold(img, nvox, 3) for +inf [S4, unofficial]
        level = 0.0 # Exact computation not given in the sources.

    # Step 4: Volume-Enclosing Adjustment (if target volume specified) [S5]
    if target_volume is not None:
        lower_bound = min(volume_grid.flat)
        upper_bound = max(volume_grid.flat)
        for _ in range(30):
            level = (lower_bound + upper_bound) / 2
            # Calculate enclosed volume for current level [G]
            enclosed_count = 0
            for i in range(volume_grid.shape[0]):
                for j in range(volume_grid.shape[1]):
                    for k in range(volume_grid.shape[2]):
                        if volume_grid[i, j, k] >= level:
                            enclosed_count += 1
            enclosed_vol = enclosed_count # Assumes unit cell volume; scale by grid spacing [G]
            if abs(enclosed_vol - target_volume) < 0.001 * target_volume:
                break
            if enclosed_vol > target_volume:
                lower_bound = level
            else:
                upper_bound = level

    # Step 3: Apply Threshold Filter [S2]
    active_cells = []
    for i in range(volume_grid.shape[0]):
        for j in range(volume_grid.shape[1]):
            for k in range(volume_grid.shape[2]):
                if volume_grid[i, j, k] >= level:
                    active_cells.append((i, j, k))
    return level, active_cells
```

## Subtopics

### Isosurface Filter
Constructs an isosurface using a critical value, acting as an empty shell by default [S3]. It sets apart from full volume rendering by extracting a single geometric boundary rather than a volumetric field [S3]. Choose it when a simple, potentially hollow geometric representation is required without full volume rendering [S3]. See [Isosurface extraction](30-isosurface-extraction.md).

### Automatic Isosurface Thresholding
Computes a default isovalue from volume data when the user provides special floating-point values (NaN, -inf, +inf) [S4, unofficial]. It sets apart from manual configuration by using heuristic defaults mapped to specific mode indices [S4, unofficial]. Choose it when the data range is unknown or dynamic, and a heuristic default is needed [S4, unofficial]. See [Isosurface extraction](30-isosurface-extraction.md).

### Automatic Isosurface Thresholding — Volume-Enclosing Binary Search
Automatically sets a surface or mesh threshold level to enclose a specified target volume in cubic distance units [S5]. It sets apart from statistical thresholding by targeting physical volume rather than data percentiles [S5]. Choose it when the visual appearance must correspond to a specific physical volume rather than a statistical percentile [S5]. See [Isosurface extraction](30-isosurface-extraction.md).

## Operating characteristics
- **Time and Memory Complexity**: Not given in the sources [G].
- **Measured Performance**: Not given in the sources [G].
- **Scaling**: Not given in the sources [G].
- **Strengths**: Simple filter mechanism that decouples geometric definition from topological extraction [S1, unofficial].
- **Limitations**: Highly sensitive to data range conventions; incorrect level selection leads to topological errors or empty meshes [S2].
- **When to use**: When the scalar field has a known physical meaning and a specific threshold is required [S2].
- **When not to use**: Not given in the sources [G].

## Background
- **Origin and History**: Not given in the sources [G].
- **Usage**: Used in Phoenix for 3ds Max for liquid, smoke, and temperature rendering [S2]. Used in ChimeraX for molecular visualization volume enclosure [S5]. Used in tree-based AMR grid visualization pipelines [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
[S2] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S3] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S4] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)
[S5] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
