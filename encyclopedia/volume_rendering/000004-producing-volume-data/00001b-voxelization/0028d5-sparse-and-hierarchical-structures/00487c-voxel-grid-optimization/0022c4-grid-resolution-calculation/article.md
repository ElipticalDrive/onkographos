# Grid Resolution Calculation

Also called: proportional grid, voxel count

## Overview
Grid Resolution Calculation determines the discrete dimensions ($N_x, N_y, N_z$) of a uniform voxel grid by anchoring the resolution on the Y-axis to a target voxel count and scaling the X and Z axes according to the aspect ratio of the scene's bounding box [S1, unofficial]. It solves the problem of mapping a continuous 3D spatial extent into a finite, addressable data structure while preserving the geometric proportions of the scene [G]. It sets itself apart from methods like [Voxel Grid Resolution Calculation](13832-voxel-grid-resolution-calculation.md) by deriving dimensions from a global voxel budget rather than a fixed physical voxel size, and from adaptive methods like [Adaptive Voxel Spacing](#adaptive-voxel-spacing) by enforcing a strictly regular topology [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- `voxels_on_y`: Target number of voxels along the Y-axis (integer).
- `size`: A 3D vector representing the physical dimensions of the scene bounding box ($size.x, size.y, size.z$).

**Outputs:**
- `grid_x`: Integer number of voxels along the X-axis.
- `grid_y`: Integer number of voxels along the Y-axis (equal to `voxels_on_y`).
- `grid_z`: Integer number of voxels along the Z-axis.

**Data Structures:**
- `size`: `vec3` (float32), fields `x`, `y`, `z`.
- `voxels_on_y`: `uint32`.

**Steps:**
1. Set the Y-axis resolution directly to the target value:
   $$grid\_y = voxels\_on\_y$$
2. Calculate the X-axis resolution by scaling the Y-resolution by the ratio of the bounding box width to height, rounding up to the nearest integer:
   $$grid\_x = \lceil voxels\_on\_y \times \frac{size.x}{size.y} \rceil$$
3. Calculate the Z-axis resolution by scaling the Y-resolution by the ratio of the bounding box depth to height, rounding up to the nearest integer:
   $$grid\_z = \lceil voxels\_on\_y \times \frac{size.z}{size.y} \rceil$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_grid_resolution(voxels_on_y: int, size_x: float, size_y: float, size_z: float) -> tuple[int, int, int]:
    """
    Calculate grid dimensions based on a target Y-axis voxel count and bounding box aspect ratios.
    
    Args:
        voxels_on_y: Target number of voxels along the Y-axis.
        size_x: Width of the scene bounding box.
        size_y: Height of the scene bounding box.
        size_z: Depth of the scene bounding box.
        
    Returns:
        Tuple (grid_x, grid_y, grid_z) representing the integer dimensions of the voxel grid.
    """
    # Guard against division by zero
    if size_y == 0:
        raise ValueError("Bounding box height (size.y) cannot be zero.")
        
    # Y resolution is fixed by the target
    grid_y = voxels_on_y
    
    # X and Z resolutions are scaled by the aspect ratios relative to Y
    # Using math.ceil to ensure the grid covers the entire bounding box
    grid_x = math.ceil(voxels_on_y * (size_x / size_y))
    grid_z = math.ceil(voxels_on_y * (size_z / size_y))
    
    return (grid_x, grid_y, grid_z)
```

**Parameters:**
- `voxels_on_y`: Typical values depend on the desired visual fidelity and memory budget. No standard default is given in the sources [S1, unofficial].
- `size`: Derived from the scene's bounding box.

**Edge Cases and Pitfalls:**
- **Zero Height:** If `size.y` is zero, division by zero occurs. A guard is required [G].
- **Degenerate Bounding Boxes:** If the bounding box is flat (e.g., $size.x=0$ or $size.z=0$), the resulting grid dimensions will be zero or minimal, potentially failing to represent the scene.
- **Precision:** Floating-point division followed by ceiling ensures the grid is large enough to contain the bounding box, but may introduce slight oversampling compared to exact integer division [S1, unofficial].

## Subtopics

### Adaptive Voxel Spacing
Adaptive Voxel Spacing adjusts the voxel grid resolution dynamically using a quality parameter to balance performance and detail [S2, unofficial]. It sets itself apart from proportional grid methods by allowing real-time adjustment of voxel size based on user input or scene complexity, rather than a fixed aspect-ratio-based calculation [S2, unofficial]. It is chosen when interactive performance tuning is required [S2, unofficial].

**Definition:**
Adjusts voxel grid resolution dynamically using a quality parameter to balance performance and detail [S2, unofficial].

**Steps:**
1. Define a quality parameter ranging from 0.0f to 3.0f, adjustable by key presses (+/-) [S2, unofficial].
2. Calculate the X and Y voxel sizes using the formula:
   $$voxel\_size_{x/y} = \frac{2.0f \times vw.aspx}{vw.xdim} \times (1.0f + quality \times 4.0f)$$
3. Calculate the Z voxel size using the formula:
   $$voxel\_size_{z} = \frac{2.0f \times vw.aspz}{200.0f} \times (1.0f + quality)$$
   Where `vw.aspx`, `vw.xdim`, and `vw.aspz` are scene-specific viewport parameters [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_adaptive_voxel_size(quality: float, vw_aspx: float, vw_xdim: float, vw_aspz: float) -> tuple[float, float, float]:
    """
    Calculate adaptive voxel sizes based on a quality parameter.
    
    Args:
        quality: Quality parameter between 0.0f and 3.0f.
        vw_aspx: Viewport aspect parameter for X.
        vw_xdim: Viewport X dimension.
        vw_aspz: Viewport aspect parameter for Z.
        
    Returns:
        Tuple (voxel_size_x, voxel_size_y, voxel_size_z).
    """
    # Clamp quality to valid range
    quality = max(0.0, min(3.0, quality))
    
    # Calculate X and Y voxel sizes
    voxel_size_x = (2.0 * vw_aspx / vw_xdim) * (1.0 + quality * 4.0)
    voxel_size_y = voxel_size_x  # X and Y share the same formula
    
    # Calculate Z voxel size
    voxel_size_z = (2.0 * vw_aspz / 200.0) * (1.0 + quality)
    
    return (voxel_size_x, voxel_size_y, voxel_size_z)
```

## Operating characteristics
- **Time Complexity:** $O(1)$ for the proportional method, as it involves a constant number of arithmetic operations [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space, as it only stores the resulting grid dimensions [S1, unofficial].
- **Strengths:** Simple to implement; ensures the grid maintains the aspect ratio of the scene; easy to control total voxel count via the Y-axis target [S1, unofficial].
- **Limitations:** Does not account for geometric complexity within the bounding box; may result in empty voxels if the scene is sparse [S1, unofficial].
- **When to use:** When a uniform grid is required and the scene's bounding box is known; when memory budget is constrained by a target voxel count [S1, unofficial].
- **When not to use:** When the scene has varying levels of detail that require adaptive resolution; when the bounding box is not a good fit for the scene's geometry [S1, unofficial].

## Background
The proportional grid method originates from the `voxelizer` project by loryruta, which uses it to determine the dimensions of a voxel grid for ray tracing acceleration structures [S1, unofficial]. It is used in real-time voxelization and ray tracing applications where a uniform grid is preferred for simplicity and predictable memory usage [S1, unofficial].

## Sources
[S1] loryruta/voxelizer, https://github.com/loryruta/voxelizer, fetched 2026-10-27 (unofficial)
[S2] jtomori/holographic_fractals, https://github.com/jtomori/holographic_fractals, fetched 2026-10-26 (unofficial)
