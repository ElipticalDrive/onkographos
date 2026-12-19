# Segmentation Overlay Rendering

Also called: Label Map Overlay, RGBA Segmentation Volume, Segmentation Alpha Blending

## Overview
Segmentation Overlay Rendering converts a 3D integer label map into a translucent RGBA volume for compositing over a primary slice [S1, unofficial]. It differs from its parent [translucent_categorical](6031-translucent-categorical.md) by pre-computing a static overlay volume rather than shading the first-hit voxel during ray traversal, allowing underlying anatomical data to remain visible through label boundaries [S1, unofficial].

## How it works
**Inputs:**
- `label_map`: 3D integer array of shape $(X, Y, Z)$, where $0$ represents background [S1, unofficial].
- `label_colors`: Mapping from label ID to RGB color values [S1, unofficial].
- `opacity`: Scalar float controlling translucency, typically $0.55$ [S1, unofficial].

**Outputs:**
- `overlay_volume`: 3D RGBA array of shape $(X, Y, Z, 4)$ with `uint8` dtype, prepared for attachment to a VTK image data structure [S1, unofficial].

**Data Structures:**
- `rgba`: 4D array of shape $(X, Y, Z, 4)$ initialized to zeros with `dtype=uint8` [S1, unofficial].
- `vtkImageData`: VTK object holding dimensions, spacing, origin, and scalar data [S1, unofficial].

**Steps:**
1. Initialize `rgba` array of shape $(X, Y, Z, 4)$ with `dtype=uint8` set to zero [S1, unofficial].
2. Identify unique labels $L = \{l_1, l_2, \dots, l_n\}$ from `label_map` where $l_i > 0$ [S1, unofficial].
3. For each label $l \in L$:
   a. Create a boolean mask $m = (\text{label\_map} == l)$ [S1, unofficial].
   b. Retrieve the RGB color $(R_l, G_l, B_l)$ for label $l$ and scale to $[0, 255]$ if necessary [S1, unofficial].
   c. Calculate the alpha value $\alpha_{\text{uint8}} = \lfloor \text{opacity} \times 255 \rfloor$ [S1, unofficial].
   d. Assign values to the overlay volume at masked positions: $\text{rgba}[m, 0] = R'$, $\text{rgba}[m, 1] = G'$, $\text{rgba}[m, 2] = B'$, $\text{rgba}[m, 3] = \alpha_{\text{uint8}}$ [S1, unofficial].
4. Flatten the `rgba` array in Fortran (column-major) order to create a 1D sequence [S1, unofficial].
5. Convert the flattened array to a VTK unsigned char array with 4 components using `numpy_support.numpy_to_vtk` [S1, unofficial].
6. Attach the scalar data to a `vtkImageData` object configured with the original dimensions, spacing, and origin [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from vtk.util.numpy_support import numpy_to_vtk
import vtk

def create_segmentation_overlay(label_map, label_colors, opacity=0.55):
    shape = label_map.shape
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    unique_labels = np.unique(label_map[label_map > 0])
    for lid in unique_labels:
        mask = (label_map == lid)
        raw_color = label_colors[lid]
        if np.max(raw_color) <= 1.0:
            r, g, b = [int(c * 255) for c in raw_color]
        else:
            r, g, b = [int(c) for c in raw_color]
        alpha = int(opacity * 255)
        rgba[mask, 0] = r
        rgba[mask, 1] = g
        rgba[mask, 2] = b
        rgba[mask, 3] = alpha
    rgba_flat = rgba.flatten(order='F')
    vtk_array = numpy_to_vtk(rgba_flat, deep=True)
    vtk_array.SetNumberOfComponents(4)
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
- `label_colors`: User-defined or default palette [S1, unofficial].

**Edge Cases:**
- Label $0$ is ignored as background [S1, unofficial].
- Alpha is truncated to integer $[0, 255]$ [S1, unofficial].
- Color scaling handles both normalized $[0, 1]$ and integer $[0, 255]$ inputs [S1, unofficial].

## Subtopics

### [Statistical Volume Map Overlay](22572-statistical-volume-map-overlay.md)
Statistical Volume Map Overlay integrates statistical volume maps (VMP) into the ray-casting pipeline to visualize activated regions (e.g., in brain imaging) alongside underlying anatomical data. It differs from standard segmentation overlays by allowing map values to be rendered both outside and inside the anatomical volume with adjustable blending, rather than restricting the overlay to a binary or discrete label boundary.

### Intensity Rendering Overlay
An interactive plane rendered within the 3D endoscopic view to display original CT scan intensity values for manual surface analysis, moving with the camera [S2]. It renders a transparent border for depth impressions and a center area that cuts through the surface, displaying actual intensity values via an applied 1D transfer function [S2].

## Operating characteristics
Not given in the sources.

## Background
This method is implemented in the MedViewer application, an open-source medical imaging viewer [S1, unofficial].

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] Real-time Surface Analysis and Tagged Material Cleansing for Virtual Colonoscopy, https://doi.org/10.2312/vg/vg10/029-036, fetched 2026-10-30
