# Isosurface Depth Sorting and Compositing

Also called: Isosurface Compositing Order Correction

## Overview
Isosurface Depth Sorting and Compositing is a compositing step where isosurfaces detected between samples along a ray are sorted by depth and composited in depth-order to ensure correct visual representation [S1, unofficial]. It solves the problem of incorrect visual occlusion when isosurfaces are detected in arbitrary order during ray traversal, ensuring that the closest surface occludes those behind it [S1, unofficial].

## How it works
**Inputs:** A ray defined by origin and direction; a volume dataset containing scalar values; isosurface threshold values for one or more materials; sample spacing along the ray [G].
**Outputs:** A final pixel color and opacity representing the correctly ordered composite of all detected isosurfaces [G].

**Data Structures:**
*   `Surface`: A struct containing `depth` (float, distance from ray origin), `color` (vector3, RGB material color), and `opacity` (float, alpha value) [G].
*   `SurfaceList`: A dynamic list of `Surface` objects [G].

**Steps:**
1.  **Ray Traversal and Detection:** Cast the ray through the volume. For each sample interval, check if the scalar values cross the isosurface threshold(s) [S1, unofficial]. If a crossing is detected, calculate the precise intersection depth and create a `Surface` object with this depth and material properties, adding it to `SurfaceList` [G].
2.  **Sorting:** Sort `SurfaceList` in ascending order of `depth` [S1, unofficial]. This ensures the surface closest to the viewpoint is first [G].
3.  **Compositing:** Iterate through the sorted `SurfaceList` and composite surfaces in the sorted depth-order [S1, unofficial].
4.  **Final Output:** The resulting accumulated color and opacity are written to the pixel buffer [G].

**Formulas:**
Linear interpolation for intersection parameter $t$ between sample points $v_1$ at $t_1$ and $v_2$ at $t_2$ with threshold $T$:
$$ t = t_1 + \frac{T - v_1}{v_2 - v_1} (t_2 - t_1) $$
Front-to-back compositing for each surface:
$$ C_{out} = C_{in} + C_{surf} \cdot \alpha_{surf} \cdot (1 - \alpha_{in}) $$
$$ \alpha_{out} = \alpha_{in} + \alpha_{surf} \cdot (1 - \alpha_{in}) $$
where $C_{in}, \alpha_{in}$ are the accumulated color and opacity before the current surface, and $C_{surf}, \alpha_{surf}$ are the current surface's color and opacity [G].

**Parameters:**
*   Isosurface thresholds: Specific to the data (e.g., Hounsfield units for CT, arbitrary units for dose). Not given in the sources.
*   Sample spacing: Determined by volume resolution and ray length. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Arbitrary Detection Order:** Surfaces may be detected in any order (e.g., <1,2,3>) depending on traversal direction or data layout. They must be sorted by depth before compositing (e.g., to <2,1,3> if 2 is closest) [S1, unofficial].
*   **Multiple Surfaces Between Voxels:** If multiple surfaces lie between voxels, they must all be detected and sorted [S1, unofficial].
*   **Precision:** Depth calculation must be precise to avoid sorting errors in dense volumes. Not given in the sources.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def isosurface_depth_sorting_compositing(ray_origin, ray_direction, volume_samples, thresholds):
    surfaces = []
    # Step 1: Detect isosurfaces between samples along the ray
    for i in range(len(volume_samples) - 1):
        t1, t2 = float(i), float(i + 1)
        v1, v2 = volume_samples[i], volume_samples[i+1]
        for T in thresholds:
            if (v1 - T) * (v2 - T) < 0:
                t = t1 + (T - v1) / (v2 - v1) * (t2 - t1)
                surfaces.append({'depth': t, 'color': [0.0, 0.0, 0.0], 'opacity': 1.0})
    # Step 2: Sort detected surfaces in depth-order
    surfaces.sort(key=lambda s: s['depth'])
    # Step 3: Composite surfaces in the sorted depth-order
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    for surf in surfaces:
        weight = surf['opacity'] * (1.0 - acc_alpha)
        acc_color = [acc_color[i] + surf['color'][i] * weight for i in range(3)]
        acc_alpha += weight
    return acc_color, acc_alpha
```

## Subtopics

### Multimodal Data Compositing
A variant for merging anatomy and radiation dose volumes where dose isosurfaces are computed on-the-fly and composited with anatomy surfaces [S1, unofficial]. The dynamic nature of the dose volume complicates its display since precomputed gradients or shading values are not available, requiring on-the-fly gradient computation for surface shading [S1, unofficial]. Proper compositing must be ensured when multiple surfaces lie between voxels by computing each surface's distance from the viewpoint and sorting to establish the correct order [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Rendering high-resolution images on Pixel-Planes 5 took several seconds, requiring adaptive-progressive refinement to balance quality and speed [S1, unofficial].
*   **Strengths:** Correctly handles complex occlusion scenarios with multiple surfaces; supports multimodal data fusion [S1, unofficial].
*   **Limitations:** Sorting overhead increases with the number of surfaces; on-the-fly gradient computation for dose is expensive [S1, unofficial].
*   **When to Use:** When accurate occlusion of multiple isosurfaces is critical, especially in multimodal contexts like radiotherapy planning [S1, unofficial].
*   **When Not to Use:** When performance is paramount and approximate occlusion is acceptable, or when only the first surface is needed [G].

## Background
Used in the VISTA system for interactive multimodal volume visualization, specifically for radiotherapy planning (RTP) applications [S1, unofficial]. The method was incorporated to handle the dynamic nature of dose volumes where precomputed gradients were unavailable, ensuring proper compositing of anatomy and dose isosurfaces, especially when multiple surfaces lay between voxels [S1, unofficial].

## Sources
[S1] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
