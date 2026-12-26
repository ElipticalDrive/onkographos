# Old Polygon List Reuse

Also called: Polygon List Caching for Viewpoint Changes

## Overview
Old Polygon List Reuse is a temporal optimization for slice-based volume rendering that reduces perceived latency when the viewpoint changes by reusing geometric primitives from the previous frame [S1, unofficial]. It solves the delay inherent in regenerating slice intersections from scratch by displaying a transformed approximation immediately while the accurate list is computed in the background [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** The previous frame's polygon list $P_{old}$, the current camera parameters, and the volume dataset.
*   **Output:** A rendered image. Initially a quick approximation from $P_{old}$, replaced by a high-quality image from the newly generated list $P_{new}$ once ready [S1, unofficial].

**Data Structures:**
*   **Polygon List ($P$):** A sequence of polygons representing slice intersections. Each polygon stores vertex coordinates and rendering attributes (e.g., color, opacity) [G].

**Steps:**
1.  **Detect Viewpoint Change:** Compare the current camera parameters with those used to generate $P_{old}$. If unchanged, render $P_{old}$ normally [G].
2.  **Transform Old Polygons:** Compute the relative transformation $T$ between the old and new viewpoints. Apply $T$ to all vertices in $P_{old}$ to produce $P_{approx}$ [S1, unofficial].
3.  **Render Approximation:** Rasterize $P_{approx}$ to display an immediate, lower-quality image [S1, unofficial].
4.  **Generate New List:** Compute the accurate polygon list $P_{new}$ for the new viewpoint in the background using the standard slice-based algorithm [S1, unofficial].
5.  **Swap:** Once $P_{new}$ is ready, replace $P_{approx}$ with $P_{new}$ and render the final image [S1, unofficial].

**Formulas:**
*   Vertex transformation: $v_{new} = T \cdot v_{old}$, where $T$ is the relative transformation matrix combining rotation and scaling, and $v_{old}$, $v_{new}$ are vertex coordinates [S1, unofficial].

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **First Frame:** If $P_{old}$ is empty, the method falls back to standard generation [G].
*   **Large Camera Movements:** The rotation and scaling approximation [S1, unofficial] degrades in accuracy for significant translations or complex motions, resulting in a lower-quality initial image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_polygon_reuse(camera, volume, previous_polygons):
    # Step 1: Check if viewpoint changed
    if camera.is_same_as(previous_polygons.camera):
        return rasterize(previous_polygons, camera)

    # Step 2: Transform old polygons
    relative_transform = camera.get_relative_transform(previous_polygons.camera)
    approx_polygons = []
    for poly in previous_polygons:
        new_verts = [relative_transform @ v for v in poly.vertices]
        approx_polygons.append(Polygon(new_verts, poly.attributes))

    # Step 3: Render lower-quality image immediately
    display(rasterize(approx_polygons, camera))

    # Step 4: Generate new polygon list in background
    # Standard slice-based volume rasterization algorithm [G]
    new_polygons = None

    # Step 5: Replace with high-quality image
    if new_polygons is not None:
        display(rasterize(new_polygons, camera))
    return new_polygons

def rasterize(polygons, camera):
    # Standard graphics pipeline rasterization
    return screen_buffer

class Polygon:
    def __init__(self, vertices, attributes):
        self.vertices = vertices
        self.attributes = attributes
```

## Subtopics

### Ray Segment List Reuse
An optimization where ray segment lists generated from rasterizing occupancy geometry are reused in subsequent frames if the view has not moved [S2, unofficial]. If the view is unchanged, rasterization is disabled and the existing lists are reused directly [S2, unofficial]. If the view changes, the occupancy geometry is rasterized again to generate new lists [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces perceived latency by displaying a transformed approximation immediately, while full regeneration proceeds in the background [S1, unofficial]. Exact complexity depends on the underlying slice-based algorithm [G].
*   **Memory Complexity:** Requires storing the previous polygon list alongside the new one during the transition period, effectively doubling polygon memory usage temporarily [G].
*   **Strengths:** Provides immediate visual feedback during camera movement, improving interactivity [S1, unofficial].
*   **Limitations:** The initial image is lower-quality and relies on a rotation and scaling approximation that may not accurately represent complex camera motions [S1, unofficial]. Specific to slice-based rendering methods that explicitly generate polygon lists [S1, unofficial].

## Background
The method was introduced in the context of slice-based volume rendering algorithms, where volume rasters are resampled with cut planes to generate polygon lists for each view [S1, unofficial]. It addresses the inefficiency of discarding the old polygon list upon viewpoint changes, a common practice in earlier implementations [S1, unofficial]. The approach leverages temporal coherence by reusing geometric primitives across frames [S1, unofficial].

## Sources
[S1] PDF Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
[S2] PDF SparseLeap: Efficient Empty Space Skipping for Large-Scale Volume Rendering, https://www.sci-hub.box/storage/zero/6681/482449ab92bcc66c68577f58130a1037/hadwiger2018.pdf, fetched 2026-11-05 (unofficial)
