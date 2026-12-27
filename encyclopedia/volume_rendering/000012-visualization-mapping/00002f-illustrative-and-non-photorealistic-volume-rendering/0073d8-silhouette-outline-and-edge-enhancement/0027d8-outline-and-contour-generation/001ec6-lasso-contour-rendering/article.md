# Lasso Contour Rendering
## Overview
Lasso Contour Rendering is an interactive non-photorealistic technique where users manually define regions of interest via a free-form selection tool, rendered as a contour overlay on volumetric data [G]. It isolates specific features by combining user-guided spatial selection with contour visualization, differing from algorithmic edge extraction methods like [Object Contour NPR](787-object-contour-npr.md) and [Image Space Outline Generation](788-image-space-outline-generation.md) [G].
## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset; a user-drawn 2D lasso path (sequence of screen-space coordinates); current camera view parameters [G].
*   **Output:** A rendered image containing the volume visualization with an overlaid contour representing the selected region [G].
**Data Structures:**
*   **Lasso Path:** A list of 2D points $(u_i, v_i)$ defining the curve drawn by the user in screen space [G].
*   **Drawing State:** A boolean flag indicating whether the user is actively drawing the lasso [G].
**Steps:**
1.  Check if the drawing state is active and the lasso path contains coordinates [G].
2.  If active, acquire the current sequence of screen-space coordinates [G].
3.  Render the base volume to an offscreen buffer using the current camera parameters [G].
4.  Map the lasso path to the rendering coordinate system and draw the contour overlay onto the offscreen buffer [G].
5.  Composite the final image by reading from the offscreen buffer [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_lasso_contour(volume_data, camera, lasso_path, is_drawing_active):
    # 1. Check drawing state and path validity
    if not is_drawing_active or not lasso_path:
        return render_volume(volume_data, camera)
    # 2. Render volume to offscreen buffer
    offscreen_buffer = render_volume_to_buffer(volume_data, camera)
    # 3. Draw contour overlay onto the buffer
    draw_contour_on_buffer(offscreen_buffer, lasso_path, camera.projection_matrix)
    return offscreen_buffer

def render_volume(volume_data, camera):
    # Standard volume raycasting/compositing implementation [G]
    return allocate_texture_buffer(volume_data, camera)

def render_volume_to_buffer(volume_data, camera):
    # Allocates framebuffer and executes volume rendering pass [G]
    return allocate_texture_buffer(volume_data, camera)

def draw_contour_on_buffer(buffer, path, projection_matrix):
    # Maps screen-space path to buffer coordinates and rasterizes stroke [G]
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i + 1]
        draw_line_on_texture(buffer, p1, p2)
```
**Edge Cases and Pitfalls:**
*   **Precision:** Screen-space coordinates must be accurately mapped to the rendering buffer to ensure alignment with volume features [G].
*   **State Management:** Transitions between drawing and finished states must be handled to prevent rendering incomplete paths [G].
*   **Performance:** Real-time interaction requires efficient path data handling to maintain frame rates [G].
## Subtopics

### Flow Contours
A technique for visualizing flow data where contours reveal flow structures, particularly because flow data often lacks high gradients and boundaries are not the primary concern [S2]. It is chosen when the goal is to identify critical points, shocks, vortices, sinks, sources, and separation lines in turbulent flows [S2]. It differs from standard boundary-based contours by focusing on structural features rather than density edges [S2]. Implementation involves using a transfer function widget based on a sine function to control the frequency and amplitude of the contours [S2]. Additionally, silhouettes (projected 2D gradients) are often applied to remove visual clutter and highlight major structures [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Dependent on path length and compositing pipeline [G].
*   **Memory Complexity:** Not given in the sources. Low, storing only the current path and pipeline state [G].
*   **Strengths:** Provides precise user control over highlighted features; effective for interactive exploration [G].
*   **Limitations:** Requires user interaction; not suitable for automated batch processing or static visualization without manual input [G].
*   **When to use:** Interactive medical or scientific visualization where the user needs to isolate specific regions [G].
*   **When not to use:** Automated analysis or non-interactive presentations [G].
## Background
The technique builds on volume illustration principles, particularly flow visualization methods that use contours and silhouettes to convey structures where gradients are low [S2]. Modern implementations leverage graphics APIs like WebGPU for high-performance interactive rendering [G].
## Sources
[S1] dongeronimo/webgpu_volume_renderer_demo, https://github.com/dongeronimo/webgpu_volume_renderer_demo, fetched 2026-10-29 (unofficial)
[S2] Volume illustration for medicine and flows, https://doi.org/10.1145/1185657.1185694, fetched 2026-10-28
