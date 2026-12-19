# Downscaled Grid Map Generation
## Overview
Downscaled Grid Map Generation creates a low-resolution spatial coordinate representation alongside an index map that maps high-resolution coordinates to their corresponding low-resolution grid cells [S1, unofficial]. It differs from sibling methods by generating explicit coordinate and index tensors for spatial mapping rather than multi-scale filtered textures [G].
## How it works
**Inputs:**
- Original grid dimensions: $H_{\text{orig}}$ (height), $W_{\text{orig}}$ (width) [S1, unofficial].
- Scale factor: $s$ [S1, unofficial].
- Stride: $stride$ [S1, unofficial].

**Outputs:**
- `downscaled_grid`: Tensor of shape $(H_{\text{new}}, W_{\text{new}})$ containing scaled coordinates [S1, unofficial].
- `index_map`: Tensor of shape $(H_{\text{orig}}, W_{\text{orig}})$ containing integer indices mapping high-resolution coordinates to low-resolution coordinates [S1, unofficial].

**Data Structures:**
- `downscaled_grid`: Float tensor [S1, unofficial].
- `index_map`: Integer tensor [S1, unofficial].

**Steps:**
1. Calculate the stride of the original grid map [S1, unofficial].
2. Compute new dimensions: $H_{\text{new}} = \lceil H_{\text{orig}} / s \rceil$, $W_{\text{new}} = \lceil W_{\text{orig}} / s \rceil$ [S1, unofficial].
3. Generate a new meshgrid for the downscaled resolution $(H_{\text{new}}, W_{\text{new}})$ [S1, unofficial]. Let this be $M_{\text{new}}$.
4. Scale the new grid map: $M_{\text{scaled}} = M_{\text{new}} \times (s \times stride)$ [S1, unofficial].
5. Shift the scaled grid: $M_{\text{shifted}} = M_{\text{scaled}} + \frac{(s \times stride) - 1}{2}$ [S1, unofficial]. Assign `downscaled_grid` = $M_{\text{shifted}}$.
6. Generate the original meshgrid $M_{\text{orig}}$ for the original resolution [S1, unofficial]. Compute the index map by dividing the original grid mesh coordinates by scale, adding 1, taking the ceiling, and subtracting 1: $I = \lceil M_{\text{orig}} / s + 1 \rceil - 1$ [S1, unofficial].
7. Validate that the maximum index in the flattened `index_map` does not exceed the number of elements in the new grid map ($H_{\text{new}} \times W_{\text{new}}$) [S1, unofficial]. If it does, raise a `ValueError` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_downscaled_grid_map(original_height: int, original_width: int, scale: float, stride: int) -> tuple:
    # Step 1: Calculate stride (implementation detail not specified in sources)
    # stride is assumed to be provided or computed externally
    
    # Step 2: Compute new dimensions
    new_height = math.ceil(original_height / scale)
    new_width = math.ceil(original_width / scale)

    # Step 3: Generate new meshgrid for downscaled resolution
    y_new = [float(i) for i in range(new_height)]
    x_new = [float(j) for j in range(new_width)]
    y_grid_new = [[y_new[i] for _ in range(new_width)] for i in range(new_height)]
    x_grid_new = [[x_new[j] for j in range(new_width)] for _ in range(new_height)]

    # Step 4 & 5: Scale and shift
    scale_factor = scale * stride
    shift = (scale_factor - 1) / 2.0
    downscaled_grid = [[(y_grid_new[i][j] * scale_factor + shift, x_grid_new[i][j] * scale_factor + shift) for j in range(new_width)] for i in range(new_height)]

    # Step 6: Compute index map from original grid mesh coordinates
    y_orig = [float(i) for i in range(original_height)]
    x_orig = [float(j) for j in range(original_width)]
    y_grid_orig = [[y_orig[i] for _ in range(original_width)] for i in range(original_height)]
    x_grid_orig = [[x_orig[j] for j in range(original_width)] for _ in range(original_height)]

    # Formula: divide by scale, add 1, take ceiling, subtract 1
    index_map = [[(math.ceil(y_grid_orig[i][j] / scale + 1) - 1, math.ceil(x_grid_orig[i][j] / scale + 1) - 1) for j in range(original_width)] for i in range(original_height)]

    # Step 7: Validate bounds
    flat_indices = [val for row in index_map for val in row]
    max_idx = max(flat_indices)
    total_elements = new_height * new_width
    if max_idx > total_elements:
        raise ValueError("Maximum index in flattened index map exceeds the number of elements in the new grid map.")

    return downscaled_grid, index_map
```

**Parameters:**
- `scale`: Typical values depend on the desired downsampling factor (e.g., 2, 4) [S1, unofficial].
- `stride`: Not given in the sources.

**Edge Cases and Pitfalls:**
- If the calculated maximum index in the flattened index map exceeds the number of elements in the new grid map, a `ValueError` is raised [S1, unofficial].
- Precision issues with floating-point division and ceiling operations may lead to off-by-one errors if not handled carefully [G].
## Subtopics

### [Index-Based Upsampling with Recalibration](2352-index-based-upsampling-with-recalibration.md)
Upsamples low-resolution tensors to high resolution by gathering values via an index map and scaling them with a recalibration map, specifically designed for depth values. It differs from siblings like Depth-Aware Upsampling by relying on explicit index and scaling tensors rather than depth-weighted interpolation. Choose when explicit index-based upsampling is required for depth data [G].

### [Light Grid Resolution](17019-light-grid-resolution.md)
Specifies the resolution of a secondary light grid as a percentage of the fire grid's resolution. It approximates fire self-illumination by placing one Omni light per cell in a downscaled grid instead of the full-resolution fire grid, which speeds up rendering at the expense of illumination detail. It differs from siblings like [Index-Based Upsampling with Recalibration](2352-index-based-upsampling-with-recalibration.md) by operating at the light source generation stage rather than during texture coordinate remapping [G]. Choose when approximating fire self-illumination with a downscaled light grid [G].

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not to use: Not given in the sources.
## Background
This method is described in the context of the DIST-Renderer project, which uses differentiable rendering to optimize shapes from 2D observations [S1, unofficial].
## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
