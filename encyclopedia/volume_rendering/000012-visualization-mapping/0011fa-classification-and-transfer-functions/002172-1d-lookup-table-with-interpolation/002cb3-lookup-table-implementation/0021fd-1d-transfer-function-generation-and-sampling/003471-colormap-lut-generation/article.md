# Colormap LUT Generation

Also called: Named Colormap LUT Generation, TransferFunction Colormap Generation

## Overview
Colormap LUT Generation procedurally creates a 1D transfer function texture (typically 256×1 RGBA) from a named colormap definition to map scalar voxel intensities to colors [S1, S2, S3, unofficial]. It provides standardized perceptual or sequential color maps (e.g., Viridis, Jet, Hot, Parula, Heat, Turbo, Magma, Inferno, Plasma, Cividis, Github, Cubehelix, HSV) for volume rendering classification [S3, unofficial]. It differs from [Voxel Color Mapping](2970-voxel-color-mapping.md) by focusing on the generation of the lookup table itself rather than the application of colors to voxels, and from [Parametric Function Generation](5349-parametric-function-generation.md) by relying on predefined named palettes rather than mathematical functions of position [S1, S2, S3, unofficial].

## How it works
**Inputs:**
- `name`: String identifier for the colormap (e.g., 'viridis', 'hot', 'gray', 'inferno') [S2, S3, unofficial].
- `n_bins`: Number of entries in the LUT. Default is 256 [S3, unofficial].
- `contrast_window` (optional): Tuple `(lo, hi)` defining the range of scalar values mapped to the colormap [S4, unofficial].

**Outputs:**
- A 1D array or texture of size `n_bins` containing RGBA values [S1, S3, unofficial].
- In VTK variants, a `vtkColorTransferFunction` object populated with control points [S4, unofficial].

**Data Structures:**
- **LUT Array**: A 1D array of size `n_bins`. Each entry is a 4-component vector (R, G, B, A) [S1, S3, unofficial].
    - R, G, B: 8-bit unsigned integers (0–255) [S2, unofficial].
    - A: 8-bit unsigned integer (0–255) in some implementations, or a normalized float in [0, 1] in others [S1, S3, unofficial].
- **Texture Structure**: Contains `size` (x, y) and `data` as a `Uint8Array` of RGBA values [S1, unofficial]. For 1D LUTs, `y` is typically 1.

**Steps:**

1. **Initialize LUT**: Create an empty array or clear existing LUT data of size `n_bins` [S3, unofficial].
2. **Select Colormap Source**: Identify the color function corresponding to `name` [S2, S3, unofficial].
3. **Sample Colormap**: For each index `i` from 0 to `n_bins - 1`:
    a. Calculate normalized position `f`:
       $$ f = \frac{i}{n\_bins} $$
       This formula avoids division by zero when `n_bins` is 1 [S3, unofficial].
    b. If a `contrast_window` `(lo, hi)` is provided, adjust `f` to map the window to [0, 1]:
       $$ t = lo + (hi - lo) \times \frac{i}{n\_bins - 1} $$
       Clamp `hi` to `lo + 1` if `hi <= lo` [S4, unofficial]. Otherwise, use `f` directly [S2, S3, unofficial].
    c. Retrieve RGB color `C` from the colormap at `f`:
       - Using `cmap` library: `C = cmap.Colormap(name).lut()[i, :3]` [S2, unofficial].
       - Using `tinycolormap`: `C = tinycolormap.GetColor(f, name)` [S3, unofficial].
       - Using VTK: Sample the named colormap into an `(n, 3)` RGB array [S4, unofficial].
    d. Convert RGB to 8-bit integers:
       $$ R, G, B = \text{round}(C \times 255) $$
       Clip to [0, 255] [S2, unofficial].
    e. Set Alpha:
       - Default: `A = 255` (opaque) [S1, unofficial].
       - Opacity Fading: `A = \lfloor \frac{i}{size.x - 1} \times 255 \rfloor` [S1, unofficial].
       - Opacity Clamping: If `minAlpha <= i < maxAlpha`, keep original `A`; else `A = 0` [S1, unofficial].
       - Normalized Alpha: Some implementations store `A = f` directly [S3, unofficial].
4. **Store Entry**: Push `(R, G, B, A)` to the LUT [S3, unofficial].
5. **Post-Processing (Optional)**:
    - **VTK Construction**: Add RGB points to `vtkColorTransferFunction` at normalized positions `t` [S4, unofficial].
    - **GPU Upload**: Transfer LUT data to GPU texture memory [S3, unofficial].
    - **Image Save**: Reshape LUT to `(1, n_bins, 3)` and save as RGB image [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_colormap_lut(name: str, n_bins: int = 256, contrast_window: tuple = None, opacity_mode: str = 'opaque') -> np.ndarray:
    """
    Generate a 1D colormap LUT.
    
    Args:
        name: Colormap name (e.g., 'viridis', 'hot').
        n_bins: Number of entries.
        contrast_window: (lo, hi) tuple for VTK-style contrast window.
        opacity_mode: 'opaque', 'fade', 'clamp', or 'normalized'.
        
    Returns:
        np.ndarray of shape (n_bins, 4) with dtype uint8.
    """
    lut = np.zeros((n_bins, 4), dtype=np.uint8)
    
    # Sources [S2, S3, unofficial] rely on external libraries (cmap, tinycolormap) for colormap resolution.
    # The exact resolver implementation is not provided in the sources. [G]
    # In practice: colors = cmap.Colormap(name).lut()[:, :3] or tinycolormap.GetColor(f, name)
    colors = np.zeros((n_bins, 3)) 

    for i in range(n_bins):
        # Step 3a: Calculate normalized position f = i / n_bins [S3, unofficial]
        f = i / n_bins
        
        # Step 3b: Handle contrast window if provided [S4, unofficial]
        if contrast_window is not None:
            lo, hi = contrast_window
            if hi <= lo:
                hi = lo + 1  # Clamp invalid window [S4, unofficial]
            t = lo + (hi - lo) * i / (n_bins - 1) if n_bins > 1 else lo
        else:
            t = f
            
        # Step 3c & 3d: Retrieve RGB and convert to uint8 [S2, unofficial]
        r, g, b = colors[i]
        lut[i, 0] = int(np.clip(r * 255, 0, 255))
        lut[i, 1] = int(np.clip(g * 255, 0, 255))
        lut[i, 2] = int(np.clip(b * 255, 0, 255))
        
        # Step 3e: Set Alpha based on mode [S1, S3, unofficial]
        if opacity_mode == 'opaque':
            lut[i, 3] = 255
        elif opacity_mode == 'fade':
            lut[i, 3] = int(np.floor((i / (n_bins - 1)) * 255)) if n_bins > 1 else 0
        elif opacity_mode == 'clamp':
            # Placeholder for minAlpha/maxAlpha logic not fully specified in sources [G]
            lut[i, 3] = 255
        elif opacity_mode == 'normalized':
            lut[i, 3] = int(np.clip(f * 255, 0, 255))
            
    return lut
```

**Edge Cases and Pitfalls:**
- **Precision**: Linear interpolation in RGB space distorts perceptual colormaps (e.g., Viridis, Turbo). VTK historically suffered from this with sparse control points [S4, unofficial].
- **Boundary Conditions**: `f = i / n_bins` avoids division by zero when `n_bins` is 1 [S3, unofficial].
- **Deprecated APIs**: Some libraries (e.g., `matplotlib` in newer versions) remove deprecated functions like `get_cmap`. Compatibility shims may be required [S4, unofficial].
- **Contrast Window**: If `hi <= lo`, the window is invalid. Clamp `hi` to `lo + 1` or handle as error [S4, unofficial].

## Subtopics

### VTK Color Transfer Function Construction
A variant that constructs a VTK `vtkColorTransferFunction` object instead of a raw LUT array. It maps voxel intensities to RGB colors using a sampled colormap over a contrast window [S4, unofficial]. It differs from standard LUT generation by integrating with VTK's control point system and handling the contrast window mapping explicitly [S4, unofficial]. Choose this when using VTK-based rendering pipelines [S4, unofficial].
- **Definition**: Maps voxel intensities to RGB colors using a sampled colormap over a contrast window [S4, unofficial].
- **Steps**:
    1. Remove existing points from the transfer function [S4, unofficial].
    2. If range is invalid or empty, set points at `(0,0,0,0)` and `(1,1,1,1)` [S4, unofficial].
    3. Clamp `hi` to `lo+1` if `hi <= lo` [S4, unofficial].
    4. Sample colormap to 256 RGB values [S4, unofficial].
    5. For each index, compute normalized `t = lo + (hi-lo)*idx/(n-1)` [S4, unofficial].
    6. Add RGB point `(t, r, g, b)` to the transfer function [S4, unofficial].
- **Parameters**: `colormap` (string name), `value_range` (tuple `lo, hi`), `n` (default 256) [S4, unofficial].
- **Pitfalls**: Previous 8-point sampling caused VTK to linearly interpolate in RGB between widely spaced control points, visibly distorting perceptual colormaps like Viridis/Turbo. Fixed by sampling densely (256 points) [S4, unofficial].

### Colormap Notch Generation
A method for inserting specific visual markers (notches or steps) into a colormap to highlight particular scalar values [S5]. It differs from standard generation by allowing manual or algorithmic placement of control points on Hue, Saturation, Value, or Opacity curves [S5]. Choose this when specific values need to stand out against the background color ramp [S5].
- **Steps**:
    1. Choose 'Generate Waveforms...' from the Edit menu in the Colormap window [S5].
    2. Select an 'S' shaped curve from the pop-up menu [S5].
    3. Click Apply to place control points on the chosen curve (Hue, Saturation, Value, or Opacity) [S5].
    4. Drag the new control points to adjust the notch position [S5].
- **Parameters**: `Steps`: Set to 4 to make a single notch, or 3 to make a single step [S5].
- **Usage Note**: Use white or gray notches on Saturation/Value curves if the data range contains the notch color in Hue to avoid confusion [S5].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of bins (typically 256) [S2, S3, unofficial].
- **Memory Complexity**: $O(N)$ bytes for the LUT (4 bytes per RGBA entry) [S1, S3, unofficial].
- **Performance**: Generation is negligible compared to rendering. Lookup during rendering is $O(1)$ via texture sampling [S3, unofficial].
- **Strengths**: Standardized, perceptually uniform colormaps (e.g., Viridis) improve data interpretation. Automated generation reduces manual tuning [S2, S3, unofficial].
- **Limitations**: Linear interpolation in RGB space can distort perceptual colormaps if not sampled densely [S4, unofficial].
- **When to Use**: Standard volume rendering visualization where color consistency is important [S2, S3, unofficial].
- **When Not to Use**: Not given in the sources.

## Background
Libraries like `cmap` and `tinycolormap` provide programmatic access to popular colormaps (Viridis, Jet, etc.) [S2, S3, unofficial]. VTK's `vtkColorTransferFunction` integrates these into a broader transfer function framework [S4, unofficial]. The concept of "notches" for highlighting specific values was documented in early visualization guides [S5].

## Sources
[S1] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] PeterC-DLS/webgl_volume_demo, https://github.com/PeterC-DLS/webgl_volume_demo, fetched 2026-10-27 (unofficial)
[S3] nihofm/volren: Simple OpenGL-based renderer for ..., https://github.com/nihofm/volren, fetched 2026-10-29 (unofficial)
[S4] stacy-zhang/voxel, https://github.com/stacy-zhang/voxel, fetched 2026-10-28 (unofficial)
[S5] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
