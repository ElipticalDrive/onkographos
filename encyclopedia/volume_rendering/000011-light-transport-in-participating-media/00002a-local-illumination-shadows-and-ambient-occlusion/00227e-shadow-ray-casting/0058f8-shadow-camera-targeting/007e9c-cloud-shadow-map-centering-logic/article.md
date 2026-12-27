# Cloud Shadow Map Centering Logic

## Overview
This method positions a cloud shadow map relative to the camera and sun to keep the ground beneath the camera covered by the shadow sampling window, handling transitions when the camera crosses the cloud layer's bottom boundary [S1, unofficial]. It differs from generic shadow targeting by switching centering modes based on the camera's height relative to the cloud layer, while anchoring shadow content to world coordinates to maintain continuity across the boundary switch [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera position ($P_c$), sun direction vector ($L$), cloud layer bottom height ($H_{bottom}$), ground plane datum height ($H_{datum}$), and shadow map resolution ($CLOUD\_SHADOW\_SIZE$) [S1, unofficial].
*   **Outputs:** The 2D center coordinates of the shadow map in world space, defining the sampled region [S1, unofficial].

**Data Structures**
The shadow map is stored as a view image within `view_targets` [S1, unofficial].
*   **Layout:** A square texture of dimensions $CLOUD\_SHADOW\_SIZE \times CLOUD\_SHADOW\_SIZE$ [S1, unofficial].
*   **Memory Footprint:** $CLOUD\_SHADOW\_SIZE^2 \times 2$ bytes per view [S1, unofficial].
*   **Lifetime:** Allocated on the first frame the view casts a shadow; released when the view is destroyed or its images are reallocated (e.g., on resize) [S1, unofficial].

**Algorithm Steps**
1.  **Determine Camera Mode:** Compare the camera's vertical position ($P_c.y$) against the cloud layer's bottom height ($H_{bottom}$) [S1, unofficial]. If the camera is below the ground datum ($H_{datum}$), treat it as at or above the layer's bottom to prevent extreme window offsets at low sun angles [S1, unofficial].
2.  **Calculate Center Point ($C_{center}$):**
    *   **Mode A (Camera at or above $H_{bottom}$):** Center the map on the point where the datum under the camera intersects the sun direction ray [S1, unofficial]. This is the projection of $P_c$ onto the datum along $L$:
        $$ t = \frac{H_{datum} - P_c.y}{L.y} $$
        $$ C_{center} = (P_c.x + t \cdot L.x, H_{datum}, P_c.z + t \cdot L.z) $$
    *   **Mode B (Camera below $H_{bottom}$):** Center the map on the camera's own footprint on the datum:
        $$ C_{center} = (P_c.x, H_{datum}, P_c.z) $$
3.  **Handle Boundary Crossing:** When the camera crosses $H_{bottom}$, the centering logic switches abruptly, causing the window to step [S1, unofficial]. The shadow content is anchored to world coordinates so that receivers spanning the boundary read consistent values [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_cloud_shadow_center(camera_pos, sun_direction, cloud_layer_bottom, datum_height):
    # camera_pos: (x, y, z)
    # sun_direction: (x, y, z)
    # Returns: (x, y, z) center on datum plane
    is_above_layer = camera_pos[1] >= cloud_layer_bottom
    if camera_pos[1] < datum_height:
        is_above_layer = True
    if is_above_layer:
        ly = sun_direction[1]
        if abs(ly) < 1e-6:
            # Sun parallel to ground; fallback to footprint to keep map bounded [G]
            center = (camera_pos[0], datum_height, camera_pos[2])
        else:
            t = (datum_height - camera_pos[1]) / ly
            center = (camera_pos[0] + t * sun_direction[0], datum_height, camera_pos[2] + t * sun_direction[2])
    else:
        center = (camera_pos[0], datum_height, camera_pos[2])
    return center
```

**Parameters**
*   `CLOUD_SHADOW_SIZE`: The dimension of the square shadow map [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases and Pitfalls**
*   **Sun Parallel to Ground:** If $L.y \approx 0$, the intersection for Mode A is undefined [G]. The implementation falls back to the footprint center to keep the map bounded [G].
*   **Boundary Stepping:** The abrupt switch between modes causes the shadow map window to step in world space [S1, unofficial]. Anchoring content to world coordinates ensures visual continuity for samples near the boundary [S1, unofficial].
*   **Camera Below Datum:** A camera below the datum (e.g., a reflected mirror view) would otherwise place the window up to 50 km from the ground at low sun angles [S1, unofficial]. The logic treats such cameras as above the layer to center on the datum footprint instead [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frame per view, requiring basic vector arithmetic and a conditional check [G].
*   **Memory Complexity:** $O(V)$ where $V$ is the number of active views casting shadows, with each view consuming $CLOUD\_SHADOW\_SIZE^2 \times 2$ bytes [S1, unofficial].
*   **Strengths:** Guarantees the ground beneath the camera remains within the shadow sampling window regardless of camera height or sun elevation [S1, unofficial]. World-anchored content prevents shadow popping during boundary transitions [S1, unofficial].
*   **Limitations:** The centering mode switch causes an abrupt positional step in the shadow map window relative to the camera [S1, unofficial].
*   **When to Use:** Use for cloud shadow rendering where camera height varies relative to cloud layers and stable ground coverage is required [S1, unofficial].

## Background
This method was introduced in the c3d.c3l engine's cloud shadowing subsystem in October 2026 by fesoliveira014 [S1, unofficial]. It addresses the need for stable shadow mapping in volumetric cloud rendering, where the camera's vertical position relative to the cloud layer dictates the required shadow map coverage [S1, unofficial].

## Sources
[S1] Sky: shadow the sun by the cloud layer, https://github.com/fesoliveira014/c3d.c3l/pull/465, fetched 2026-11-04 (unofficial)
