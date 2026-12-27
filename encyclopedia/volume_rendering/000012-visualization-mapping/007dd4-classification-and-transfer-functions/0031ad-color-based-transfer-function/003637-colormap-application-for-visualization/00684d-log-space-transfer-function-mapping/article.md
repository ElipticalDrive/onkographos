# Log-Space Transfer Function Mapping

Also called: Log-Scale Mapping for Transfer Functions, Map Control Points to Log Space, Volume Rendering with Custom Transfer Function

## Overview
Log-Space Transfer Function Mapping applies a logarithmic transformation to the data domain before mapping values to a colormap, preserving relative positions of control points across orders of magnitude [S2]. This method is distinct from linear transfer function mapping by compressing high dynamic range data, making it suitable for visualizing fields like density where values span several powers of ten [S1]. It builds on [Colormap Application for Visualization](7714-colormap-application-for-visualization.md).

## How it works
**Inputs:**
- A render source containing a transfer function object [S1].
- A target colormap identifier (e.g., "RdBu_r") [S1].
- A scale factor controlling the steepness of the transfer function (typical value: 30.0) [S1].
- Lower and upper bounds of the data range to map, specified as physical values (e.g., density in g/cm³) [S1].

**Outputs:**
- A transfer function configured with control points mapped in log10 space [S1, S2].
- A flag indicating whether the transfer function uses log or linear scaling [S2].

**Data Structures:**
- `transfer_function`: An object managing the mapping from data values to RGBA colors [S1].
- `RGBPoints`: A flattened list of tuples `(data-value, red, green, blue)` defining the color mapping, where color components are in [0.0, 1.0] [S2].
- `UseLogScale`: An integer flag (1 for log, 0 for linear) [S2].

**Steps:**
1. Retrieve the render source from the scene [S1].
2. Clear any existing transfer function configuration [S1].
3. Transform the physical lower and upper bounds to log10 space:
   $$ v_{\text{log}} = \log_{10}(v_{\text{physical}}) $$
   where $v_{\text{physical}}$ is the data value (e.g., density) [S1].
4. Map the log-transformed range to the specified colormap using a scale factor via `map_to_colormap` [S1].
5. Alternatively, for manual control point manipulation:
   a. Call `MapControlPointsToLogSpace()` to transform existing control points [S2].
   b. Set `UseLogScale = 1` to activate log-space interpolation [S2].
   c. To revert, call `MapControlPointsToLinearSpace()` and set `UseLogScale = 0` [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def apply_log_space_transfer_function(render_source, ds, lower_phys, upper_phys, scale, colormap):
    """
    Applies a log-space transfer function to a render source.
    
    Args:
        render_source: The volume rendering source object.
        ds: Dataset object (for unit conversion).
        lower_phys: Physical lower bound (float).
        upper_phys: Physical upper bound (float).
        scale: Float controlling steepness.
        colormap: String identifier for the colormap.
    """
    # Step 1: Clear existing transfer function configuration
    render_source.transfer_function.clear()
    
    # Step 2: Transform physical bounds to log10 space
    lower_log = np.log10(ds.quan(lower_phys, "g/cm**3"))
    upper_log = np.log10(ds.quan(upper_phys, "g/cm**3"))
    
    # Step 3: Map the log-transformed range to the colormap with the specified scale
    render_source.transfer_function.map_to_colormap(
        lower_log,
        upper_log,
        scale=scale,
        colormap=colormap
    )
```

**Edge Cases and Pitfalls:**
- **Zero or Negative Values:** Logarithms are undefined for zero and negative numbers [G]. The method requires strictly positive physical values [G].
- **Boundary Handling:** The mapping is linear in log space between the specified bounds [G]. Values outside this range are handled by the underlying transfer function implementation [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** When visualizing fields like density or pressure that span multiple orders of magnitude [S1].
- **When Not to Use:** Not given in the sources.

## Background
This method is used in scientific visualization tools like yt and ParaView to handle volumetric data with large dynamic ranges [S1, S2]. It allows users to map control points in a way that preserves relative positions across logarithmic scales [S2].

## Sources
[S1] Volume Rendering with Points, https://yt-project.org/doc/cookbook/complex_plots.html, fetched 2026-10-29
[S2] 2. Color maps and transfer functions — ParaView ..., https://cep.tacc.utexas.edu/user-guide/ReferenceManual/colorMapping.html, fetched 2026-10-29
