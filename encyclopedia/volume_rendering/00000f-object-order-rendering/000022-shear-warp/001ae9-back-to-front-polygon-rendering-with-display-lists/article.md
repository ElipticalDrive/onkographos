# Back-to-front polygon rendering with display lists

Also called: Back-to-Front Sorting, Display list based back-to-front rendering, Polygon Sorting for Transparency, Six-display-list back-to-front rendering

## Overview
This method solves the transparency ordering problem in volume rendering by ensuring parallel polygons are composited in correct depth order to satisfy linear alpha blending requirements [S1, unofficial][S2, book]. It uses software-based sorting of polygons from back to front, combined with six pre-cached display lists selected by the dominant axis and sign of the view vector [S1, unofficial][S2, book].

## How it works
**Inputs:** A set of polygons representing volume slices or isosurfaces; a view direction vector $v_o$ [S1, unofficial][S2, book].
**Outputs:** A correctly composited image buffer [S2, book].

**Data Structures:**
*   **Display Lists:** Six distinct lists are pre-computed and cached, two for each principal axis (±X, ±Y, ±Z) [S1, unofficial].
*   **Polygon List:** A temporary list containing all polygons from all actors in the scene [S2, book].

**Steps:**
1.  **Pre-computation:** Generate six display lists, each caching geometry and rendering commands for a specific viewing direction along one of the three principal axes [S1, unofficial].
2.  **View Analysis:** Determine the principal viewing axis by finding the component of the view vector $v_o$ with the largest absolute value, and record its sign [S1, unofficial].
3.  **List Selection:** Select the corresponding pre-computed display list based on the identified axis and sign [S1, unofficial].
4.  **Collection:** Collect all polygons from all actors involved in the scene [S2, book].
5.  **Sorting:** Sort the collected polygons from back to front based on their depth ($z$-value) relative to the current view [S2, book].
6.  **Rendering:** Render the sorted polygons in order, ensuring actor-specific properties (e.g., specular power) are correctly set for each individual polygon during the mixed-actor render pass [S2, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_display_lists(polygons, view_direction, display_lists):
    # 1. Determine principal axis and sign
    abs_x = abs(view_direction.x)
    abs_y = abs(view_direction.y)
    abs_z = abs(view_direction.z)

    if abs_x >= abs_y and abs_x >= abs_z:
        axis = 'x'
        sign = 1 if view_direction.x > 0 else -1
    elif abs_y >= abs_x and abs_y >= abs_z:
        axis = 'y'
        sign = 1 if view_direction.y > 0 else -1
    else:
        axis = 'z'
        sign = 1 if view_direction.z > 0 else -1

    # 2. Retrieve pre-cached display list
    dl_key = (axis, sign)
    if dl_key not in display_lists:
        raise ValueError("Display list not pre-computed for this orientation")

    # 3. Sort polygons back-to-front based on depth/z-value
    def polygon_depth(poly):
        return (poly.centroid.x * view_direction.x +
                poly.centroid.y * view_direction.y +
                poly.centroid.z * view_direction.z)

    sorted_polys = sorted(polygons, key=polygon_depth, reverse=True)

    # 4. Render with correct properties
    for poly in sorted_polys:
        # Set actor-specific material and lighting state [G]
        material = get_actor_material(poly.actor_id)
        set_render_state(material)
        # Issue draw calls for the polygon geometry [G]
        upload_and_draw(poly.vertices, poly.indices)

def get_actor_material(actor_id):
    # Not given in the sources; standard graphics pipeline operation [G]
    pass

def set_render_state(material):
    # Not given in the sources; standard graphics pipeline operation [G]
    pass

def upload_and_draw(vertices, indices):
    # Not given in the sources; standard graphics pipeline operation [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Edge-on Views:** The six-display-list approach restricts valid viewing orientations to those where one axis dominates. Polygons are never viewed exactly edge-on, which limits the range of valid oblique viewing angles [S1, unofficial].
*   **Property Mixing:** Sorting polygons from different actors requires careful management of rendering states (e.g., lighting parameters) per polygon, as these are typically set per-actor in standard pipelines [S2, book].

## Operating characteristics
*   **Time Complexity:** Requires additional computational overhead due to software-based sorting of polygons [S2, book].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Ensures correct linear alpha blending for transparency; display lists reduce geometry transmission overhead for repeated views [S1, unofficial].
*   **Limitations:** The six-display-list approach restricts valid viewing orientations to those where one axis dominates, avoiding edge-on views but limiting oblique angle coverage [S1, unofficial]. Software sorting adds computational overhead [S2, book].

## Background
This method was developed as a software-based solution to handle transparency in volume visualization systems, notably within the SIV (Scientific Image Visualization) system [S1, unofficial]. It addresses the limitations of standard hardware rasterization pipelines, which typically render front-to-back and cause incorrect compositing for transparent surfaces [S2, book].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
