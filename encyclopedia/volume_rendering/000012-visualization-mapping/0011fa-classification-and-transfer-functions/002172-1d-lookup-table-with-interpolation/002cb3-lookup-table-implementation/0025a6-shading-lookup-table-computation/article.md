# Shading Lookup Table Computation

Also called: Internal texture format selection, vpShadeTable

## Overview
Shading Lookup Table Computation is the process of generating the color and opacity values for a 1D lookup table (LUT) based on current lighting, material, and view transformation parameters, rather than storing pre-shaded colors [S1, S3]. It solves the problem of enabling interactive manipulation of visual quantities (such as lighting direction or material properties) during volume rendering by deferring the shading calculation to the texture lookup stage [S1, S3]. Unlike methods that bake shading into the LUT entries, this approach stores color indices or raw scalar mappings and computes the final RGB/RGBA values dynamically during rendering [S1, S3].

## How it works
The method operates within a **color index mode** framework, where the LUT maps scalar data values to intermediate indices or direct color components that are then transformed into final colors using the current shading model [S1, S3].

**Inputs and Outputs:**
*   **Inputs:** Current lighting parameters (ambient, diffuse, specular intensities, shininess), material properties, view transformation matrix, and the base transfer function mapping scalar values to extinction coefficients or color indices [S1, S2].
*   **Outputs:** Updated entries in the currently-defined color lookup table [S2].

**Data Structures:**
The lookup table is stored as a 1D array of 4-component vectors $(R, G, B, \alpha)$ in an interleaved format, as detailed in [Lookup Table Implementation](5347-lookup-table-implementation.md). Each entry corresponds to a specific scalar value or color index from the volume data [S1].

**Steps:**
1.  **Initialize Parameters:** Set the lighting model and material properties (diffuse, specular, shininess) for the volume context [S2].
2.  **Define Transfer Function:** Establish the mapping from scalar values to color indices or extinction coefficients. For example, the opacity $\alpha_0$ for a color index $C_i$ and initial slice distance $\Delta_0$ is computed as:
    $$ \alpha_0 = 1 - e^{-\text{map}[C_i] \Delta_0} $$
    where $\text{map}[C_i]$ defines the mapping from color indices to extinction coefficients [S1].
3.  **Compute Shading:** For each entry in the LUT, calculate the color and opacity based on the current lighting and view transformation [S2].
4.  **Store Results:** Populate the LUT array with the computed $(R, G, B, \alpha)$ values [S2].
5.  **Update on Change:** If lighting, material, or view parameters change, the LUT must be recomputed by calling the computation routine [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_shading_lookup_table(vpc):
    """
    Recomputes the color lookup table entries based on current lighting,
    material, and view transformation parameters.
    """
    # VolPack constants
    VP_AMBIENT = 0
    VP_DIFFUSE = 1
    VP_SPECULAR = 2
    VP_SHINYNESS = 3
    VP_MATERIAL0 = 0

    # 1. Retrieve current shading parameters from context
    ambient_light = vpc.get_lighting(VP_AMBIENT)
    diffuse_light = vpc.get_lighting(VP_DIFFUSE)
    specular_light = vpc.get_lighting(VP_SPECULAR)
    shininess = vpc.get_material(VP_MATERIAL0, VP_SHINYNESS)
    view_transform = vpc.get_view_transformation()

    # 2. Iterate over all entries in the lookup table
    num_entries = vpc.get_lut_size()
    for i in range(num_entries):
        # 3. Get base color index or scalar value for this entry
        color_index = vpc.get_lut_index(i)

        # 4. Compute extinction coefficient from color index
        extinction = vpc.get_extinction_map(color_index)

        # 5. Compute opacity based on slice distance
        delta_0 = vpc.get_initial_slice_distance()
        alpha = 1.0 - math.exp(-extinction * delta_0)

        # 6. Compute RGB color based on shading model
        # [G] Assumes a surface normal is available per index for shading
        normal = vpc.get_normal_for_index(color_index)
        color = apply_phong_shading(
            normal, view_transform,
            ambient_light, diffuse_light, specular_light, shininess
        )

        # 7. Store RGBA in LUT
        vpc.set_lut_entry(i, color.r, color.g, color.b, alpha)

def apply_phong_shading(normal, view_transform, ambient, diffuse, specular, shininess):
    """Standard Phong shading model [G]."""
    light_dir = normalize(vec3(0.0, 1.0, 1.0))
    view_dir = normalize(vec3(0.0, 0.0, 1.0))
    half_dir = normalize(light_dir + view_dir)
    diff = max(dot(normal, light_dir), 0.0)
    spec = pow(max(dot(normal, half_dir), 0.0), shininess)
    return vec3(
        ambient.r + diffuse.r * diff + specular.r * spec,
        ambient.g + diffuse.g * diff + specular.g * spec,
        ambient.b + diffuse.b * diff + specular.b * spec
    )

def update_lut_if_needed(vpc):
    """
    Calls vpShadeTable after any changes to shading or viewing parameters.
    Must be called before rendering routines.
    """
    if vpc.shading_params_changed or vpc.view_params_changed:
        compute_shading_lookup_table(vpc)
        vpc.reset_change_flags()
```

**Parameters:**
*   **Color Index Mode:** The method assumes color index mode is active [S1].
*   **Slice Distance ($\Delta_0$):** The initial sample slice distance between consecutive cutting planes, chosen with respect to the width of texture elements [S1].

**Edge Cases and Pitfalls:**
*   **Timing:** `vpShadeTable()` (or the equivalent computation routine) must be called after any changes to shading or viewing parameters, but *before* calling any rendering routines [S2]. Failure to do so results in stale shading in the LUT [S2].
*   **Opacity Correction:** When sample slice distances change (e.g., due to level-of-detail adjustments), opacity values stored in the color table must be corrected using the new distance $\Delta_k$ [S1].
*   **Boundary Errors:** Projection of adjoining voxels at boundaries between different resolution levels may result in erroneously drawn pixels; opacity correction by polygon clipping may be required [S1].

## Subtopics

### Color Index Mode with LUT
Color Index Mode with LUT is a variant where textures are stored as color indices that are transformed into color values using texture lookup tables, rather than storing pre-shaded color values directly [S3]. This approach is chosen over pre-shaded values because it allows for the interactive manipulation of visual quantities (such as lighting and material properties) during rendering [S3]. Pre-shaded values are often favored in practical applications for performance but lack this interactivity [S3].

## Operating characteristics
*   **Strengths:** Enables real-time interactive manipulation of lighting and material properties without re-rendering the entire volume or recomputing complex shading per-voxel during ray casting [S1, S3].
*   **Limitations:** Requires color index mode, which may not be supported or efficient on all modern hardware pipelines compared to pre-shaded textures [S3].
*   **When to use:** When interactive lighting and material adjustments are required during volume rendering [S1, S3].
*   **When not to use:** When performance is critical and lighting/view parameters are static, in which case pre-shaded LUTs are preferred [S3].

## Background
The method originates from early volume rendering systems that utilized 3D textures and color index modes for hierarchical decomposition and level-of-detail rendering [S1]. It was formalized in the VolPack library, where `vpShadeTable` was introduced to manage the dynamic update of shading lookup tables based on user-defined lighting and material parameters [S2]. The approach was further discussed in the context of level-of-detail volume rendering via 3D textures, emphasizing the trade-off between interactivity and the practical preference for pre-shaded values [S1, S3].

## Sources
[S1] Level-of-Detail Volume Rendering via 3D Textures, https://www.semanticscholar.org/paper/05e7d88387ac7484397e329456535b0c8c665a16, fetched 2026-11-03
[S2] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S3] PDF Level-Of-Detail Volume Rendering via 3D Textures, https://publications.sci.utah.edu/publications/weiler00/IEEE-VolVis-2000.pdf, fetched 2026-10-27
