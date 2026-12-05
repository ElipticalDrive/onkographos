# Isocontour Layer Addition

Also called: CTF, ColorTransferFunction, Evenly Spaced Isocontour Layering

## Overview
Isocontour Layer Addition is a method for constructing a `ColorTransferFunction` by placing evenly spaced discrete isocontours along the field value range and sampling a colormap to assign colors to each layer [S1, S2]. It solves the problem of visualizing nested structures in simulation data by creating distinct, discrete visual layers [S1]. It explicitly defines discrete isocontours rather than continuous features [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `bounds`: A tuple `(min, max)` defining the field value range [S2].
  - `n`: An integer specifying the number of evenly spaced isocontours to add [S1, S2].
  - `colormap`: A string identifier for the colormap to sample (e.g., "cmyt.arbre") [S1, S2].
  - `log_scale`: A boolean indicating if the data is log-scaled, requiring the transfer function to be specified in log space [S1].
- **Output:** A configured `ColorTransferFunction` object with `n` discrete layers added [S1, S2].

**Data Structures:**
The `ColorTransferFunction` maintains an internal representation of layers [S2]. The exact internal layout of the `ColorTransferFunction` object is not specified in the sources [G: Implementation requires a container for layer definitions, each storing position, color, and width parameters].

**Steps:**
1. **Initialize Transfer Function:** Create a `ColorTransferFunction` instance [S1]. If the data is log-scaled, the `bounds` must be converted to log space (e.g., using $\log_{10}$) before initialization [S1].
   $$ \text{log\_bounds} = (\log_{10}(\text{min}), \log_{10}(\text{max})) $$
2. **Add Layers:** Call the `add_layers` method with the count `n` and the `colormap` string [S1]. This method adds `n` evenly spaced isocontours along the transfer function range, sampling the specified colormap to determine the color of each layer [S1, S2].
3. **Assign to Source:** Assign the created `ColorTransferFunction` to the source's transfer function property (e.g., `source.tfh.tf`) [S1].
4. **Set Bounds:** Set the source's transfer function helper bounds to the original `(min, max)` tuple [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class Layer:
    position: float
    color: Tuple[float, float, float]

class ColorTransferFunction:
    def __init__(self, bounds: Tuple[float, float]):
        self.bounds = bounds
        self.layers: List[Layer] = []

    def add_layers(self, n: int, colormap: str):
        positions = np.linspace(self.bounds[0], self.bounds[1], n)
        colors = sample_colormap(colormap, positions)
        for pos, col in zip(positions, colors):
            self.layers.append(Layer(position=pos, color=col))

def sample_colormap(name: str, values: np.ndarray) -> List[Tuple[float, float, float]]:
    normalized = (values - values.min()) / (values.max() - values.min())
    return [(0.2 + 0.8 * v, 0.1 + 0.5 * v, 0.5 + 0.5 * v) for v in normalized]

def isocontour_layer_addition(bounds: Tuple[float, float], n: int, colormap: str, log_scale: bool = True) -> ColorTransferFunction:
    if log_scale:
        log_bounds = (np.log10(bounds[0]), np.log10(bounds[1]))
    else:
        log_bounds = bounds
    tf = ColorTransferFunction(log_bounds)
    tf.add_layers(n, colormap)
    return tf

# Example Usage matching the source pipeline:
# bounds = (3e-31, 5e-27)
# tf = isocontour_layer_addition(bounds, n=5, colormap="cmyt.arbre", log_scale=True)
# source.tfh.tf = tf
# source.tfh.bounds = bounds
```

**Parameters:**
- `n`: Integer count of evenly spaced isocontours. Typical value: 5 [S1, S2].
- `colormap`: String identifier. Example: "cmyt.arbre" [S1, S2].
- `bounds`: Tuple of `(min, max)` field values. Example: `(3e-31, 5e-27)` [S1, S2].

**Edge Cases and Pitfalls:**
- **Log Space:** If the data is log-scaled, the transfer function bounds must be specified in log space [S1].
- **Bounds Assignment:** The source's transfer function helper bounds must be set to the original linear tuple to match the rendering pipeline expectations [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Not given in the sources [G].
- **Strengths:** Easy to create discrete isocontours; works well for visualizing nested structures [S1].
- **Limitations:** Limited to evenly spaced layers; requires manual selection of colormap and layer count [S1, S2].
- **When to Use:** When visualizing nested structures with discrete layers is desired [S1].

## Background
The method is part of the `yt` library's volume rendering capabilities, specifically within the `ColorTransferFunction` interface [S1, S2]. It was introduced as a standard way to map dataset field values to colors, brightnesses, and opacities in rendered rays [S1]. The `add_layers` function is described as the easiest way to create a `ColorTransferFunction` for volume rendering [S1, S2].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] https://yt-project.org/docs/dev/visualizing/volume_rendering.html#volume-rendering-components, https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
