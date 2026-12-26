# Shading Lookup Table Computation

Also called: Internal texture format selection, vpShadeTable

## Overview
Shading Lookup Table Computation is the process of updating a 1D lookup table (LUT) to reflect current lighting, material, and view transformation parameters within a color index mode framework [S1, S2]. It solves the problem of enabling interactive manipulation of visual quantities during volume rendering by deferring the transformation from color indices to final color values to the rendering stage [S1, S3]. Unlike methods that bake shading into pre-computed LUT entries, this approach maintains a hierarchical decomposition of color indices that are dynamically transformed during compositing [S1, S3].

## How it works
The method operates within a **color index mode** framework, where the LUT maps scalar data values to intermediate indices or direct color components that are then transformed into final colors using the current shading model [S1, S3].

**Inputs and Outputs:**
*   **Inputs:** Current lighting parameters (ambient, diffuse, specular intensities, shininess), material properties, view transformation matrix, and the base transfer function mapping scalar values to extinction coefficients or color indices [S1, S2].
*   **Outputs:** Updated entries in the currently-defined color lookup table [S2].

**Data Structures:**
The lookup table is stored as a 1D array of 4-component vectors $(R, G, B, \alpha)$ in an interleaved format, as detailed in [Lookup Table Implementation](5347-lookup-table-implementation.md) [S1]. The data type and external format are specified during creation [S1].

**Steps:**
1.  **Initialize Parameters:** Set the lighting model and material properties (diffuse, specular, shininess) for the volume context [S2].
2.  **Define Transfer Function:** Establish the mapping from scalar values to color indices or extinction coefficients [S1, S2].
3.  **Compute Shading:** For each entry in the LUT, calculate the color and opacity based on the current lighting and view transformation [S2].
4.  **Store Results:** Populate the LUT array with the computed $(R, G, B, \alpha)$ values [S2].
5.  **Update on Change:** If lighting, material, or view parameters change, the LUT must be recomputed by calling the computation routine [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vpShadeTable(vpc):
    """
    Recomputes the color lookup table entries based on current lighting,
    material, and view transformation parameters.
    Must be called after parameter changes and before rendering routines.
    """
    # Retrieve current parameters from the volume context
    lighting = vpc.get_lighting_parameters()
    material = vpc.get_material_parameters()
    view_transform = vpc.get_view_transformation()
    delta_k = vpc.get_current_slice_distance()

    # Iterate over all LUT entries
    for i in range(vpc.get_lut_size()):
        # Get base color index or scalar value for this entry
        color_index = vpc.get_lut_index(i)

        # Compute extinction coefficient from color index
        extinction = vpc.get_extinction_map(color_index)

        # Compute opacity based on current slice distance
        alpha = 1.0 - math.exp(-extinction * delta_k)

        # [G] The sources do not specify the exact per-entry shading computation.
        # Standard implementation applies the current lighting/material/view transform
        # to the color index to produce RGB values.
        color = apply_current_shading_model(color_index, lighting, material, view_transform)

        # Store RGBA in LUT
        vpc.set_lut_entry(i, color.r, color.g, color.b, alpha)
```

**Parameters:**
*   **Color Index Mode:** The method assumes color index mode is active [S1].
*   **Slice Distance ($\Delta_k$):** The current sample slice distance between consecutive cutting planes, chosen with respect to the width of texture elements [S1].

**Edge Cases and Pitfalls:**
*   **Timing:** `vpShadeTable()` (or the equivalent computation routine) must be called after any changes to shading or viewing parameters, but *before* calling any rendering routines [S2]. Failure to do so results in stale shading in the LUT [S2].
*   **Opacity Correction:** When sample slice distances change (e.g., due to level-of-detail adjustments), opacity values stored in the color table must be corrected using the new distance $\Delta_k$ [S1].
*   **Boundary Errors:** Projection of adjoining voxels at boundaries between different resolution levels may result in erroneously drawn pixels; opacity correction by polygon clipping may be required [S1].

## Subtopics

### Color Index Mode with LUT
Color Index Mode with LUT is a variant where textures are stored as color indices that are transformed into color values using texture lookup tables, rather than storing pre-shaded color values directly [S3]. This approach is chosen over pre-shaded values because it allows for the interactive manipulation of visual quantities (such as lighting and material properties) during rendering [S3]. Pre-shaded values are often favored in practical applications for performance but lack this interactivity [S3].

### [Preintegration LUT Generation](3895-preintegration-lut-generation.md)
Preintegration LUT Generation is a technique that improves post-interpolative classification quality by pre-computing the integral of the transfer function over all possible pairs of scalar values across a slab. It addresses artifacts caused by discrete data interpolation before classification when rays traverse small transfer function windows with large step sizes. Unlike standard discrete sampling which requires high sampling rates for non-linear transfer functions, preintegration achieves comparable quality with significantly fewer samples (e.g., 128 slabs vs. 284 slices). It builds on Shading Lookup Table Computation by providing the specific analytical solution and table indexing strategy for linear profiles.

## Operating characteristics
*   **Strengths:** Enables interactive manipulation of visual quantities (lighting, materials) by deferring color transformation to the rendering stage [S1, S3].
*   **Limitations:** Relies on color index mode, which is less commonly favored in practical applications compared to pre-shaded values due to hardware pipeline preferences [S1, S3].
*   **When to use:** When dynamic lighting and material adjustments are required during rendering [S1, S3].
*   **When not to use:** When lighting/view parameters are static and maximum rendering performance is prioritized, making pre-shaded LUTs more suitable [S3].

## Background
The method originates from early volume rendering systems that utilized 3D textures and color index modes for hierarchical decomposition and level-of-detail rendering [S1]. It was formalized in the VolPack library, where `vpShadeTable` was introduced to manage the dynamic update of shading lookup tables based on user-defined lighting and material parameters [S2]. The approach was further discussed in the context of level-of-detail volume rendering via 3D textures, emphasizing the trade-off between interactivity and the practical preference for pre-shaded values [S1, S3].

## Sources
[S1] Level-of-Detail Volume Rendering via 3D Textures, https://www.semanticscholar.org/paper/05e7d88387ac7484397e329456535b0c8c665a16, fetched 2026-11-03
[S2] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S3] PDF Level-Of-Detail Volume Rendering via 3D Textures, https://publications.sci.utah.edu/publications/weiler00/IEEE-VolVis-2000.pdf, fetched 2026-10-27
