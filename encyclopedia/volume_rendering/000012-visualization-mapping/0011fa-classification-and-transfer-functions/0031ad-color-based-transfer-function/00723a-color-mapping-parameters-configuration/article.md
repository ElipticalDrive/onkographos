# Color Mapping Parameters Configuration

Also called: Advanced Color Map Properties

## Overview
Configures advanced properties of a color transfer function, including the color interpolation space, out-of-range color handling, NaN color/opacity, and discretization mode [S1].

## How it works
**Inputs:** Target array name, display object, and parameter values for interpolation space, range colors, NaN color/opacity, and discretization [G].
**Outputs:** Updated color transfer function state for the specified array [G].
**Data Structures:** Transfer function object storing scalar control points, an interpolation space identifier, boolean flags for below/above range colors, color/opacity values, and a discretization mode (smooth or fixed count) [S1]. Exact field layouts and bit packing are not given in the sources.
**Steps:**
1. Retrieve the color transfer function object for the target array using a lookup function that returns the configuration object [G].
2. Set the interpolation space to one of the supported models [S1].
3. If below/above range clamping is enabled, assign the corresponding color and opacity values [S1].
4. Assign the `NaN Color` and `NaN Opacity` for floating-point data [S1].
5. Configure the discretization mode and, if applicable, the number of discrete colors [S1].
6. Apply the configuration; note that changes do not retroactively affect transfer functions already instantiated [S1].
**Formulas:** Not given in the sources. Standard piecewise clamping and interpolation is applied [G].
**Parameters:**
1. **Color Interpolation Space**: `RGB`, `HSV`, `Lab`, `Diverging`, or `Lab/CIEDE2000` [S1].
2. **Use Below Range Color** / **Use Above Range Color**: Boolean flags enabling special colors for values outside the transfer function's scalar range [S1].
3. **NaN Color and Opacity**: RGBA values and opacity applied specifically to `NaN` entries in floating-point arrays [S1].
4. **Discretization**: Mode selector for smooth interpolation or quantization into a fixed number of colors [S1].
Typical values are not given in the sources [G].
**Edge Cases and Pitfalls:**
- **NaN Handling**: The `NaN Color and Opacity` setting applies to floating-point arrays containing `NaN` values [S1].
- **Instantiation Timing**: Configuration changes do not affect transfer functions that have already been set up; they must be applied before or during initial creation [S1].
- **Persistence**: Configuration settings are saved across sessions and persist after application restart [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ColorTransferFunction:
    def __init__(self):
        self.interpolation_space = "RGB"
        self.use_below_range_color = False
        self.below_range_color = (0.0, 0.0, 0.0)
        self.below_range_opacity = 1.0
        self.use_above_range_color = False
        self.above_range_color = (1.0, 1.0, 1.0)
        self.above_range_opacity = 1.0
        self.nan_color = (0.0, 0.0, 0.0, 0.0)
        self.nan_opacity = 0.0
        self.discretize = False
        self.number_of_colors = 0

def get_color_transfer_function(array_name, display, separate=False):
    # Simulates retrieving or creating the transfer function object for the array
    # The actual implementation depends on the visualization framework's internal registry [G]
    return ColorTransferFunction()

def configure_color_mapping(array_name, display, interpolation_space, use_below, below_color, below_opacity, use_above, above_color, above_opacity, nan_color, nan_opacity, discretize, num_colors):
    lut = get_color_transfer_function(array_name, display, separate=False)
    lut.interpolation_space = interpolation_space
    lut.use_below_range_color = use_below
    lut.below_range_color = below_color
    lut.below_range_opacity = below_opacity
    lut.use_above_range_color = use_above
    lut.above_range_color = above_color
    lut.above_range_opacity = above_opacity
    lut.nan_color = nan_color
    lut.nan_opacity = nan_opacity
    lut.discretize = discretize
    if discretize:
        lut.number_of_colors = num_colors
    return lut
```

## Subtopics

### Separate Color Map
A feature that forces the visualization system to use a color map uniquely associated with the array name and the active representation, rather than just the array name, allowing different representations of the same data array to have different color maps [S1]. To enable it, click the Separate Color Map button in the UI or set the `UseSeparateColorMap` property to `True` on the display object in Python [S1]. The Python interface supports this via `ColorBy(display, 'ArrayName', separate=True)` and retrieving the mapped function with `GetColorTransferFunction('ArrayName', display, separate=True)` [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Provides explicit control over interpolation space, out-of-bounds data, and NaN values [S1].
- **Limitations**: Changes do not retroactively affect transfer functions already instantiated [S1].
- **When to use**: When standard interpolation requires specific color spaces, or when explicit handling for out-of-range values and missing data is required [S1].

## Background
Documented in ParaView's user guide for color mapping and transfer functions [S1]. Configuration settings are persisted across application sessions [S1].

## Sources
[S1] 2. Color maps and transfer functions — ParaView ..., https://cep.tacc.utexas.edu/user-guide/ReferenceManual/colorMapping.html, fetched 2026-10-29
