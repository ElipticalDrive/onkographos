# Color Transfer Function (CTF) Setup

Also called: applyCanvasCTFToActor

## Overview
Configures the color mapping for a volume rendering actor by defining RGB values for specific scalar ranges [S1, unofficial]. It differs from generic transfer function construction by explicitly mapping normalized color values to the scalar data range using linear interpolation [S1, unofficial].

## How it works
**Inputs:** `actor` (the volume rendering actor), `minPixel` (minimum scalar value of the volume data), `maxPixel` (maximum scalar value of the volume data), and `controlPoints` (array of objects with `color` as a hex string and `colorValue` as a normalized value in $[0, 1]$) [S1, unofficial].

**Outputs:** An updated `actor` with a configured color transfer function [S1, unofficial].

**Data Structures:** `controlPoint` objects containing `color` (string) and `colorValue` (float) [S1, unofficial].

**Steps:**
1. Retrieve the volume property from the actor [S1, unofficial].
2. Get or instantiate a `vtkColorTransferFunction` [S1, unofficial].
3. Clear any existing points in the transfer function [S1, unofficial].
4. For each `controlPoint` in `controlPoints`:
   a. Convert the hex `color` to normalized RGB components $(r, g, b)$ where each component is in $[0, 1]$ [G].
   b. Compute the scalar value $s$ using linear interpolation: $s = \text{minPixel} + \text{colorValue} \times (\text{maxPixel} - \text{minPixel})$ [S1, unofficial].
   c. Add the point to the transfer function using `addRGBPointLong(s, r, g, b, 0.5, 0)` with fixed opacity and opacity gradient parameters [S1, unofficial].
5. Assign the transfer function to the volume property using `property.setRGBTransferFunction(0, ctf)` [S1, unofficial].
6. Call `property.modified()` to notify the renderer [S1, unofficial].
7. If the actor has a mapper with input data, call `inputData.modified()` to force a render update [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class vtkColorTransferFunction:
    """Minimal self-contained implementation of the VTK transfer function API."""
    def __init__(self):
        self.points = []
    def removeAllPoints(self):
        self.points = []
    def addRGBPointLong(self, scalar, r, g, b, opacity, opacity_gradient):
        self.points.append((scalar, r, g, b, opacity, opacity_gradient))

def setup_ctf(actor, min_pixel, max_pixel, control_points):
    property = actor.getProperty()
    ctf = property.getRGBTransferFunction(0)
    if ctf is None:
        ctf = vtkColorTransferFunction()
    ctf.removeAllPoints()
    for cp in control_points:
        hex_color = cp['color']
        r = int(hex_color[1:3], 16) / 255.0
        g = int(hex_color[3:5], 16) / 255.0
        b = int(hex_color[5:7], 16) / 255.0
        color_value = cp['colorValue']
        scalar = min_pixel + color_value * (max_pixel - min_pixel)
        ctf.addRGBPointLong(scalar, r, g, b, 0.5, 0)
    property.setRGBTransferFunction(0, ctf)
    property.modified()
    if actor.getMapper() and actor.getMapper().getInputData():
        actor.getMapper().getInputData().modified()
```

**Parameters:** `minPixel` and `maxPixel` define the scalar range of the volume data, while `controlPoints` defines the color mappings [S1, unofficial].

**Edge Cases:** An empty `controlPoints` array results in a blank transfer function [G]. Hex color strings must be valid 6-character strings [G]. Values of `colorValue` outside $[0, 1]$ produce scalars outside the data range, potentially causing clipping [G].

## Subtopics

### Default Gaussian Transfer Function Construction
Generates a default volume rendering transfer function using Gaussian layers sampled from a colormap, with alpha scaling for contrast [S2, unofficial]. It creates a transfer function with 10 Gaussian layers, sampling colors from the 'nipy_spectral' colormap [S2, unofficial]. It scales the alpha channel ($y$) of the last Gaussian layer to enhance contrast using the formula $y_{\text{new}} = y_{\text{old}} \times 2 \times \text{factor}$ [S2, unofficial]. The scaling factor is calculated as $\text{factor} = \frac{N}{\sum y}$, where $N$ is the number of samples in the last layer's $y$-array and $\sum y$ is the sum of its $y$-values [S2, unofficial].

## Operating characteristics
Time and memory complexity are not given in the sources. Strengths include simple, explicit control over color mapping [S1, unofficial]. Limitations include the requirement for manual definition of control points [S1, unofficial]. It is used when specific colors need to be mapped to specific scalar ranges in a VTK-based volume renderer [S1, unofficial].

## Background
The method originated in the context of DICOM viewer applications using VTK.js and Cornerstone3D for volume rendering [S1, unofficial]. It is implemented in projects like `dicom-viewer` to allow users to adjust display parameters for medical imaging [S1, unofficial]. The Gaussian variant is associated with the `yt` project for scientific visualization [S2, unofficial].

## Sources
[S1] yuxi-ovo/dicom-viewer, https://github.com/yuxi-ovo/dicom-viewer, fetched 2026-10-27 (unofficial)
[S2] Volume rendering colormap is not directly exposed, https://github.com/yt-project/yt/issues/2804, fetched 2026-10-27 (unofficial)
