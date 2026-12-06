# Splat Point Raycasting with Pixel Distance Threshold

Also called: Pixel Distance Threshold Splat Picking

## Overview
A method to identify 3D points from a splat mesh that are close to a camera ray by using a pixel-distance threshold in screen space rather than strict geometric intersection, thereby handling the discrete nature of splats [S1, unofficial]. It differs from strict ray-splat intersection by projecting splat centers to screen space and comparing their Euclidean distance to the cursor, allowing for efficient sub-frame latency picking [S1, unofficial].

## How it works
**Inputs:** Mouse client coordinates (`mouseClientX`, `mouseClientY`), viewport dimensions (`width`, `height`, `left`, `top`), a pre-constructed view-projection matrix (`viewProj`), and a list of active splat points with their 3D positions [S1, unofficial].
**Outputs:** The 3D position of the closest splat point to the mouse cursor [S1, unofficial].

**Data Structures:**
*   `SplatPoint`: Contains `position` (vec3), `pixelDist` (float), and `cameraDist` (float) [S1, unofficial].
*   `IntersectionList`: A list of `SplatPoint` objects that pass the initial pixel distance threshold [S1, unofficial].

**Numbered Steps:**
1.  **Convert Mouse Coordinates:** Transform mouse client coordinates to Normalized Device Coordinates (NDC) and then to pixel coordinates for distance calculation [S1, unofficial].
    *   `mouse.x = ((mouseClientX - left) / width) * 2 - 1` [S1, unofficial]
    *   `mouse.y = ((top - mouseClientY) / height) * 2 + 1` [S1, unofficial]
    *   `mousePixelX = ((mouse.x + 1) / 2) * width` [S1, unofficial]
    *   `mousePixelY = ((1 - mouse.y) / 2) * height` [S1, unofficial]
2.  **Construct View-Projection Matrix:** Combine the camera's projection matrix and world inverse matrix [S1, unofficial].
    *   `viewProj = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse)` [S1, unofficial]
3.  **Iterate and Project:** For each active splat point [S1, unofficial]:
    *   Transform the point by the meta matrix if present [S1, unofficial].
    *   Project the point to screen space using `viewProj` [S1, unofficial].
    *   Calculate the Euclidean distance in pixels (`pixelDist`) between the projected point and the mouse cursor [S1, unofficial].
    *   If `pixelDist <= MinPixelDistance`, add the point to the `IntersectionList` with its `cameraDist` (distance from camera) and `pixelDist` [S1, unofficial].
4.  **Sort by Depth:** Sort `IntersectionList` by `cameraDist` in ascending order [S1, unofficial].
5.  **Filter Candidates:** Keep only candidates within `DistanceThreshold` (0.01) of the closest point's `cameraDist`, limiting the list to the top `MaxCandidates` (20) [S1, unofficial].
6.  **Select Closest:** Sort the filtered candidates by `pixelDist` in ascending order and return the position of the first candidate [S1, unofficial].

**Parameters:**
*   `MinPixelDistance`: The maximum distance in screen pixels between the projected splat center and the mouse cursor for a splat to be considered a hit. Typical value: 5 [S1, unofficial].
*   `MaxCandidates`: The maximum number of candidates to keep after filtering. Typical value: 20 [S1, unofficial].
*   `DistanceThreshold`: The 3D distance threshold for filtering candidates. Typical value: 0.01 [S1, unofficial].

**Edge Cases and Pitfalls:**
When processing splat data stored as a dictionary of chunks, check if the ray distance to the chunk center is `<= 1.4143` before iterating through points in that chunk to optimize performance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_point_ray_casting(mouse_client_x, mouse_client_y, width, height, left, top, view_proj, splat_points, min_pixel_distance=5.0, distance_threshold=0.01, max_candidates=20):
    # Step 1: Convert mouse coordinates to NDC and pixel space [S1, unofficial]
    mouse_x_ndc = ((mouse_client_x - left) / width) * 2 - 1
    mouse_y_ndc = ((top - mouse_client_y) / height) * 2 + 1
    mouse_pixel_x = ((mouse_x_ndc + 1) / 2) * width
    mouse_pixel_y = ((1 - mouse_y_ndc) / 2) * height

    intersections = []

    # Step 3: Iterate and project [S1, unofficial]
    for point in splat_points:
        # Transform point by meta matrix if present [S1, unofficial]
        transformed_pos = point.position
        if point.has_meta_matrix:
            # Standard 4x4 matrix-vector multiplication [G]
            m = point.meta_matrix
            w = transformed_pos.x * m[3] + transformed_pos.y * m[7] + transformed_pos.z * m[11] + m[15]
            transformed_pos = (
                (transformed_pos.x * m[0] + transformed_pos.y * m[4] + transformed_pos.z * m[8] + m[12]) / w,
                (transformed_pos.x * m[1] + transformed_pos.y * m[5] + transformed_pos.z * m[9] + m[13]) / w,
                (transformed_pos.x * m[2] + transformed_pos.y * m[6] + transformed_pos.z * m[10] + m[14]) / w
            )

        # Project to screen space using viewProj [S1, unofficial]
        m = view_proj
        w = transformed_pos[0] * m[3] + transformed_pos[1] * m[7] + transformed_pos[2] * m[11] + m[15]
        projected_x = (transformed_pos[0] * m[0] + transformed_pos[1] * m[4] + transformed_pos[2] * m[8] + m[12]) / w
        projected_y = (transformed_pos[0] * m[1] + transformed_pos[1] * m[5] + transformed_pos[2] * m[9] + m[13]) / w

        # Calculate Euclidean distance in pixels [S1, unofficial]
        pixel_dist = ((projected_x - mouse_pixel_x) ** 2 + (projected_y - mouse_pixel_y) ** 2) ** 0.5

        if pixel_dist <= min_pixel_distance:
            # 3D distance from camera [G]
            camera_dist = (transformed_pos[0] ** 2 + transformed_pos[1] ** 2 + transformed_pos[2] ** 2) ** 0.5
            intersections.append({
                'position': transformed_pos,
                'pixel_dist': pixel_dist,
                'camera_dist': camera_dist
            })

    # Step 4: Sort by depth (ascending) [S1, unofficial]
    intersections.sort(key=lambda x: x['camera_dist'])

    # Step 5: Filter candidates [S1, unofficial]
    if not intersections:
        return None
    closest_camera_dist = intersections[0]['camera_dist']
    filtered = []
    for item in intersections:
        if item['camera_dist'] <= closest_camera_dist + distance_threshold:
            filtered.append(item)
            if len(filtered) >= max_candidates:
                break

    # Step 6: Select closest [S1, unofficial]
    filtered.sort(key=lambda x: x['pixel_dist'])
    return filtered[0]['position'] if filtered else None
```

## Subtopics

## Operating characteristics

## Background
Originated in the Reall3dViewer project for efficient splat picking [S1, unofficial].

## Sources
[S1] reall3d-com/Reall3dViewer, https://github.com/reall3d-com/Reall3dViewer, fetched 2026-10-27 (unofficial)
