# Segmentation Overlay Rendering

Also called: Label Map Overlay, RGBA Segmentation Volume, Segmentation Alpha Blending

## Overview
Converts a 3D integer label map into a translucent RGBA overlay volume for compositing over a primary slice [S1, unofficial].

## How it works
**Inputs:**
- `label_map`: 3D integer array of shape $(X, Y, Z)$, where $0$ represents background [S1, unofficial].
- `label_color_map`: Mapping from label ID to RGB color values [S1, unofficial].
- `opacity`: Scalar float controlling translucency, typically $0.55$ [S1, unofficial].

**Outputs:**
- `overlay_volume`: 3D RGBA array of shape $(X, Y, Z, 4)$ with `uint8` dtype, prepared for attachment to a VTK image data structure [S1, unofficial].

**Data Structures:**
- `rgba`: 4D array of shape $(X, Y, Z, 4)$ initialized to zeros with `dtype=uint8` [S1, unofficial].
- `vtkImageData`: VTK object holding dimensions, spacing, origin, and scalar data [S1, unofficial].

**Steps:**
1. Initialize `rgba` array of shape $(X, Y, Z, 4)$ with `dtype=uint8` set to zero [S1, unofficial].
2. Iterate over unique labels $L$ from `label_map` where $l > 0$ [S1, unofficial].
3. For each label $l \in L$:
   a. Create a boolean mask $m = (\text{label\_map} == l)$ [S1, unofficial].
   b. Assign RGB values from `label_color_map` for $l$, scaled to $[0, 255]$ [S1, unofficial].
   c. Assign alpha value from `opacity` (typically $0.55$), scaled to $[0, 255]$ [S1, unofficial].
   d. Apply RGB and alpha to `rgba` at masked positions $m$ [S1, unofficial].
4. Flatten the `rgba` array in Fortran (column-major) order to create a 1D sequence [S1, unofficial].
5. Convert the flattened array to a VTK unsigned char array with 4 components [S1, unofficial].
6. Attach the scalar data to a `vtkImageData` object configured with the original dimensions, spacing, and origin [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import vtk

def numpy_to_vtk_array(flat_array):
    """Converts a flattened numpy array to a VTK unsigned char array with 4 components."""
    vtk_arr = vtk.vtkUnsignedCharArray()
    vtk_arr.SetNumberOfComponents(4)
    vtk_arr.SetNumberOfTuples(flat_array.size)
    vtk_arr.SetVoidArray(flat_array, flat_array.size, 1)
    return vtk_arr

def create_segmentation_overlay(label_map, label_color_map, opacity=0.55):
    shape = label_map.shape
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    unique_labels = np.unique(label_map[label_map > 0])
    for lid in unique_labels:
        mask = (label_map == lid)
        raw_color = label_color_map[lid]
        r, g, b = [int(c * 255) for c in raw_color]
        alpha = int(opacity * 255)
        rgba[mask, 0] = r
        rgba[mask, 1] = g
        rgba[mask, 2] = b
        rgba[mask, 3] = alpha
    rgba_flat = rgba.flatten(order='F')
    vtk_array = numpy_to_vtk_array(rgba_flat)
    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(shape)
    vtk_image.SetSpacing((1.0, 1.0, 1.0))
    vtk_image.SetOrigin((0.0, 0.0, 0.0))
    vtk_image.SetScalarTypeToUnsignedChar()
    vtk_image.SetNumberOfScalarComponents(4)
    vtk_image.SetNumberOfScalarPoints(rgba_flat.size)
    vtk_image.GetPointData().SetScalars(vtk_array)
    return vtk_image
```

**Parameters:**
- `opacity`: Default $0.55$ [S1, unofficial].
- `label_color_map`: Mapping from label ID to RGB values [S1, unofficial].

**Edge Cases:**
- Label $0$ is ignored as background [S1, unofficial].
- Alpha is scaled to integer $[0, 255]$ [S1, unofficial].
- RGB values are scaled to $[0, 255]$ [S1, unofficial].

## Subtopics

### [Statistical Volume Map Overlay](22572-statistical-volume-map-overlay.md)
Integrates statistical volume maps (VMP) into the ray-casting pipeline to visualize activated regions alongside underlying anatomical data. It differs from standard segmentation overlays by allowing map values to be rendered both outside and inside the anatomical volume with adjustable blending, rather than restricting the overlay to a binary or discrete label boundary.

### Intensity Rendering Overlay
An interactive plane rendered within the 3D endoscopic view to display original CT scan intensity values for manual surface analysis, moving with the camera [S2]. It renders a transparent border for depth impressions and a center area that cuts through the surface, displaying actual intensity values via an applied 1D transfer function [S2].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] Real-time Surface Analysis and Tagged Material Cleansing for Virtual Colonoscopy, https://doi.org/10.2312/vg/vg10/029-036, fetched 2026-10-30
