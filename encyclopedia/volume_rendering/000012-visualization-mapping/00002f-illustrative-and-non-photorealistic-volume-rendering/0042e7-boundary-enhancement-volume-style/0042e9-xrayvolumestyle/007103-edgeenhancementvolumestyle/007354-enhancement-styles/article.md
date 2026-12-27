# Enhancement Styles
Also called: Cartoon, Edge Enhanced, Tone-mapped

## Overview
Enhancement Styles modify volume appearance by computing surface normals for voxels and applying lighting or color mapping to emphasize structural features [S1]. They differ from standard opacity mapping by using geometric orientation to drive visual properties, allowing for edge highlighting, stylized cartoon rendering, or physically-based shading [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume data (intensity values per voxel), viewpoint direction, and style-specific parameters (e.g., number of color steps for Cartoon, custom materials and lighting for Shaded) [S1].
*   **Output:** Rendered image with enhanced features based on the selected style [S1].

**Data Structures:**
*   **Surface Normal:** A 3D vector computed for each voxel based on local intensity gradients [S1]. Exact layouts, sizes, and bit packing are not given in the sources.
*   **View Direction:** A 3D vector pointing from the voxel to the camera [G].

**Method:**
The core mechanism involves computing surface normals and then applying a style-specific transformation based on the angle between the normal and the view direction [S1].

1.  **Compute Surface Normals:** For each voxel, compute the surface normal based on local intensity gradients [S1]. The normal is normalized [G]. If the gradient magnitude is zero, the normal is undefined or set to a default [G].
2.  **Calculate View Angle:** Determine the angle between the computed normal vector and the viewpoint direction [S1]. Voxels with normals closer to orthogonal to the view have an angle near $90^\circ$ [S1].
3.  **Apply Style-Specific Mapping:** The final color/opacity is determined by the selected Enhancement Style:
    *   **Edge/Boundary/Silhouette Styles:** Color voxels based on the angle between the computed normal vector and the viewpoint direction; voxels whose normals are closer to orthogonal to the view are highlighted [S1]. The exact mapping function is not specified in the sources [S1].
    *   **Cartoon Style:** Applies the same normal-based coloring as Edge/Boundary styles but quantizes the output into a user-specified number of discrete color steps [S1].
    *   **Tone-mapped Style:** Maps colors directly to intensity values instead of opacity values, functioning similarly to the default opacity map [S1].
    *   **Shaded Style:** Applies full custom materials, lighting models, and shadow calculations to the volume data [S1].

**Parameters:**
*   **Number of Color Steps:** Integer, user-specified, for Cartoon style [S1].
*   **Custom Materials, Lighting, and Shadows:** User-supplied parameters for Shaded style [S1].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** Voxels with constant intensity have zero gradient and thus no defined normal. A default normal must be assigned [G].
*   **Noise:** Intensity noise can lead to erratic normals. Smoothing or thresholding may be required [G].
*   **View Direction:** The view direction must be normalized for correct angle calculation [G].

## Operating characteristics
Not given in the sources.

## Background
Enhancement Styles are part of the X3D volume rendering capabilities, specifically designed to provide non-photorealistic and feature-emphasizing visualization techniques for medical and scientific data [S1]. They are often used in conjunction with IsoSurface Volumes to display isosurface contours at specific threshold values [S1].

## Sources
[S1] NEW PLATFORMS FOR HEALTH HYPERMEDIA, https://doi.org/10.48009/1_iis_2012_40-50, fetched 2026-10-29
