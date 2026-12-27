# translucent_categorical

Also called: isosurface rendering for labels

## Overview
Translucent categorical is a volume rendering method for categorical label data that applies surface-based lighting to make labels appear as solid, shaded objects rather than flat translucent blocks [S2, unofficial]. It shares the fixed-step ray traversal logic of its parent, `iso_categorical`, but differs in shading by treating the label volume as a binary surface (iso threshold 0) and computing diffuse illumination based on estimated surface normals [S2, unofficial]. It is distinct from standard translucent rendering, which lacks lighting [S2, unofficial], and from [Segmented Dataset Rendering with Anatomical Feature Enhancement](6118-segmented-dataset-rendering-with-anatomical-feature-enhancem.md) [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D integer label map, cast into a float texture in the range $[0, 1]$ [S2, unofficial].
- Input: A background value (default 0) [S2, unofficial].
- Input: A threshold tolerance for float comparison (default $0.0001$) [S2, unofficial].
- Output: A rendered view where labels are colored via a colormap and shaded with diffuse lighting [S2, unofficial].

**Data Structures:**
- The label volume is stored as a float texture normalized to $[0, 1]$ [S2, unofficial].
- Uniforms: `u_threshold` (background level), `u_equality_threshold` (float comparison tolerance, default $0.0001$) [S2, unofficial].

**Steps:**
1. **Ray Traversal:** Cast rays through the volume using the traversal logic from `iso_categorical` [S1, unofficial]. The ray enters and leaves each voxel, and is shortened by a tiny margin at both ends to prevent rounding errors from reading neighboring voxels when a plane starts exactly on a voxel boundary [S1, unofficial].
2. **Surface Detection:** Treat the image as a binary image by checking if the sampled value differs from the background value [S2, unofficial].
   - If the background value is assumed to be 0, the check is `val > 0` [S2, unofficial].
   - For non-zero background values, use a tolerance-based comparison: $|\text{val} - \text{background\_value}| < \text{u\_equality\_threshold}$ [S2, unofficial].
3. **Normal Estimation:** Calculate the gradient of the binary image to estimate surface normals [S2, unofficial]. This is noted as difficult and prone to error, especially for small protruding blocks [S2, unofficial].
4. **Protrusion Hack:** Apply a heuristic to detect voxels that protrude into the background to correct incorrect diffusive illumination caused by bad normal estimation [S2, unofficial].
   - Pseudocode for the hack (Python-like adaptation of source logic):
     ```python
     n_dark_axes = 0
     if val1 < val0:
         if val2 < val0:
             n_dark_axes += 1
     # Illumination calculation continues with standard diffuse lighting [G]
     ```
     [S2, unofficial]
5. **Shading:** Compute diffuse lighting using the estimated normal and the light direction [S2, unofficial]. Specular illumination is excluded because bad normal estimation causes large sections of surfaces to have the same normal, resulting in unrealistic large reflectors [S2, unofficial].
6. **Color Mapping:** Map the label ID to a color using a colormap [S2, unofficial]. Interpolated values result in weird colors, so interpolation is avoided [S2, unofficial].

**Parameters:**
- `u_threshold`: Sets the background level (iso level) [S2, unofficial].
- `u_equality_threshold`: Float comparison tolerance, default $0.0001$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Interpolation:** Casting integer labels to float texture and interpolating results in weird colors [S2, unofficial].
- **Normal Estimation:** Bad normal estimation on binary images leads to dim diffusive lighting on edges of surfaces [S2, unofficial].
- **Non-zero Background:** Requires tolerance for float comparison [S2, unofficial].

## Subtopics

### [Segmentation Overlay Rendering](15607-segmentation-overlay-rendering.md)
Converts a 3D integer label map into a translucent RGBA overlay volume for compositing over a primary slice.

## Operating characteristics
- **Performance:** Frame time increases range from $1.1\times$ to $1.8\times$ compared to the previous implementation, depending on scene density and view angle [S1, unofficial].
- **Scaling:** The new cost does not depend on the step size, unlike the old cost which grew with $1/\text{step}$ [S1, unofficial]. Compared to the old implementation at step 0.4, the new method is as fast or faster ($0.66\times$ to $1.0\times$) [S1, unofficial].
- **Limitations:** Dense labels render in under 1 ms [S1, unofficial]. Empty space is not skipped, leading to higher costs in sparse volumes [S1, unofficial].

## Background
- **Origin:** Added to Napari in July 2021 by Kevin Yamauchi [S2, unofficial].
- **Purpose:** To add shading based on lighting to make labels look more like real surfaces [S2, unofficial].
- **Development:** Initially implemented with a hardcoded background value of 0, later generalized with `u_threshold` and `u_equality_threshold` [S2, unofficial].

## Sources
[S1] Fix sawtooth edges and depth of iso_categorical labels rendering, https://github.com/napari/napari/pull/9674, fetched 2026-10-25 (unofficial)
[S2] Add isosurface rendering to Labels, https://github.com/napari/napari/pull/3006, fetched 2026-10-26 (unofficial)
