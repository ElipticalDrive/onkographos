# Isosurface Depth Sorting and Compositing

Also called: Isosurface Compositing Order Correction

## Overview
This method ensures correct visual representation in volume rendering by detecting multiple isosurfaces along a ray, sorting them by depth, and compositing them in that specific order rather than the order of detection [S1, unofficial]. It solves the occlusion ambiguity inherent in sparse sampling where the traversal order of samples does not match the spatial depth order of the resulting surfaces [S1, unofficial].

## How it works
**Inputs:** A ray traversing a volume dataset; a set of isosurface threshold values; sample points along the ray [G].
**Outputs:** A final pixel color value [G].

**Data Structures:**
*   **Surface List:** A dynamic list or array storing detected isosurface instances. Each entry contains:
    *   `depth`: The distance from the ray origin to the intersection point (float).
    *   `color`: The computed color or shading value for that surface (vec3 or vec4) [G].
    *   `opacity`: The alpha value associated with the surface (float) [G].

**Steps:**
1.  **Detection:** Cast the ray through the volume. For each slab or sample interval, check for isosurface crossings. If a crossing is detected for any threshold, calculate the precise intersection depth and the surface color [S1, unofficial].
2.  **Collection:** Add each detected surface instance to the Surface List. Detection order follows ray traversal (e.g., sample indices 1, 2, 3), which may not correspond to spatial depth order [S1, unofficial].
3.  **Sorting:** Sort the Surface List by the `depth` field in ascending order (closest to furthest) [S1, unofficial].
4.  **Compositing:** Composite the sorted surfaces using standard front-to-back alpha compositing [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def isosurface_sort_and_composite(ray_origin, ray_direction, volume, thresholds):
    surfaces = []
    t = 0.0
    step = volume.spacing
    prev_val = volume.sample(ray_origin + ray_direction * t)
    
    while t < volume.max_depth:
        t += step
        curr_val = volume.sample(ray_origin + ray_direction * t)
        for thresh in thresholds:
            if (prev_val < thresh and curr_val >= thresh) or (prev_val >= thresh and curr_val < thresh):
                depth = t - step * (curr_val - thresh) / (curr_val - prev_val)
                color = compute_shading(ray_origin, ray_direction, depth, volume)
                surfaces.append({'depth': depth, 'color': color, 'opacity': 1.0})
        prev_val = curr_val
        
    surfaces.sort(key=lambda s: s['depth'])
    
    acc_color = vec3(0.0)
    acc_alpha = 0.0
    for s in surfaces:
        alpha = s['opacity']
        acc_color = acc_color + s['color'] * alpha * (1.0 - acc_alpha)
        acc_alpha = acc_alpha + alpha * (1.0 - acc_alpha)
        
    return acc_color
```

**Parameters:**
*   Isosurface thresholds: Variable levels depending on the data modality (e.g., anatomy vs. radiation dose) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Multiple Surfaces per Voxel:** When multiple surfaces lie between voxels, they must be composited in depth-order, not detection order [S1, unofficial].
*   **Arbitrary Detection Order:** Surfaces detected in arbitrary order must be sorted by distance from viewpoint before compositing to prevent visual artifacts [S1, unofficial].
*   **On-the-fly Gradients:** For dynamic data like radiation dose, gradients for shading must be computed on-the-fly as precomputed values are not available [S1, unofficial].

## Subtopics

### Multimodal Data Compositing
A variant used for merging anatomy and radiation dose volumes [S1, unofficial]. It computes dose isosurfaces on-the-fly (since dose volumes are dynamic and lack precomputed gradients) and composites them with anatomy surfaces [S1, unofficial]. If surfaces are detected in `<1,2,3>`-order, they are composited in `<2,1,3>`-order (assuming 2 is closest) [S1, unofficial]. When multiple surfaces lie between voxels, they must be composited in depth-order, not detection order [S1, unofficial].

## Operating characteristics
*   **Performance:** Rendering high-resolution images can take several seconds on hardware like Pixel-Planes 5, necessitating adaptive-progressive refinement to balance quality and speed [S1, unofficial].
*   **Strengths:** Correctly handles complex occlusion scenarios with multiple intersecting surfaces; supports multimodal data fusion [S1, unofficial].
*   **Limitations:** Computationally expensive due to sorting and on-the-fly gradient calculation [S1, unofficial].

## Background
This method was developed for the VISTA system, an interactive multimodal volume visualization tool for Radiation Therapy Planning (RTP) [S1, unofficial]. It addresses the core requirement of visualizing merged anatomy and radiation dose volumes, where the dynamic nature of dose data prevents precomputation [S1, unofficial]. The system utilized a dedicated compositor to combine partial images from different ray casting groups into the final pixel values [S1, unofficial].

## Sources
[S1] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
