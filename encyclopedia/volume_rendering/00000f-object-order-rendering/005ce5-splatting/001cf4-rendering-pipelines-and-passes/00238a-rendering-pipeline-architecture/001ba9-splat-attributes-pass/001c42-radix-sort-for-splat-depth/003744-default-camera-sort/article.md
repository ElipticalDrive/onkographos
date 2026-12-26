# Default Camera Sort

Also called: Back-to-front sort, Splat Painter's Sort, sort splats for the scene camera by default

## Overview
Default Camera Sort is a compositing technique for oriented Gaussian ellipses (splats) that sorts them back-to-front relative to a camera viewpoint to ensure correct translucent blending [S2, unofficial]. It replaces the previous default sort source to guarantee correct back-to-front processing order for rendering passes [S1, unofficial]. Unlike earlier implementations that required an explicit `cameraPositionProvider` and suffered from view-independent loading order, the default behavior now automatically sorts splats for the scene camera, eliminating manual camera position tracking for standard orbiting [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A cloud of Gaussian splats (each defined by position, rotation, scale, and color) and a camera viewpoint.
- Output: A sorted list of splat indices ordered from furthest to nearest relative to the camera.

**Data Structures:**
The splat cloud is stored as an array of structures containing:
- `position`: 3D vector $(x, y, z)$ in world space.
- `rotation`: Quaternion or rotation matrix defining orientation.
- `scale`: 3D vector defining axis lengths.
- `color`: RGB or RGBA values.

**Steps:**
1. **Determine Camera Position:** If `cameraPositionProvider` is provided, invoke it to retrieve the current camera position $C$. If `cameraPositionProvider` is null (the default), use the scene camera's current position $C$ [S2, unofficial].
2. **Compute Distances:** For each splat $i$ with center position $P_i$, compute the Euclidean distance to the camera:
   $$ d_i = \| P_i - C \| $$
   where $P_i$ is the splat center and $C$ is the camera position [S2, unofficial].
3. **Sort Splats:** Sort the splats in descending order of distance $d_i$ (furthest first) [S1, unofficial].
4. **Render:** Iterate through the sorted list and render each splat using back-to-front alpha blending [S2, unofficial].

**Parameters:**
- `cameraPositionProvider`: A lambda returning a `Position` object representing the camera's world position. If null, the scene camera is used. If provided, it enables the back-to-front painter's sort for that specific viewpoint [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Orbiting Artifacts:** In older versions where `cameraPositionProvider` was required, omitting it left the compositing order as loaded, causing visual popping artifacts when orbiting [S2, unofficial].
- **Performance:** Sorting is performed on a background thread to avoid blocking the main rendering loop [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def default_camera_sort(splat_cloud, camera_position_provider=None, scene_camera_position=None):
    # Step 1: Determine camera position
    if camera_position_provider is not None:
        camera_pos = camera_position_provider()
    elif scene_camera_position is not None:
        camera_pos = scene_camera_position
    else:
        # [G] Fallback to origin if neither provider nor scene camera position is supplied
        camera_pos = (0.0, 0.0, 0.0)
    
    # Step 2: Compute distances
    splat_distances = []
    for i, splat in enumerate(splat_cloud):
        dx = splat.position[0] - camera_pos[0]
        dy = splat.position[1] - camera_pos[1]
        dz = splat.position[2] - camera_pos[2]
        # Squared distance is sufficient for sorting and avoids square root
        distance_sq = dx*dx + dy*dy + dz*dz
        splat_distances.append((distance_sq, i))
    
    # Step 3: Sort splats by distance (descending: furthest first)
    splat_distances.sort(key=lambda x: x[0], reverse=True)
    
    # Step 4: Return sorted indices
    return [index for _, index in splat_distances]
```

## Subtopics

### [Camera Distance Sorting](16312-camera-distance-sorting.md)
Camera Distance Sorting orders visible meshes by their proximity to the camera. It replaces default sorting sources to ensure correct back-to-front processing order for rendering passes.

### Painter's Algorithm Depth Sorting
Computes distance as the average of vertex distances to the player: `total += player.viewFrom.distance(v)` over all vertices, then `distance = total / this.vertexes.length` [S3, unofficial]. Sorts descending: if `this.distance < p.distance` return 1, else if `p.distance < this.distance` return -1, else 0 [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \log N)$ for sorting $N$ splats, where $N$ is the number of splats [G]. Distance computation is $O(N)$ [G].
- **Memory Complexity:** $O(N)$ to store distances and sorted indices [G].
- **Performance:** Sorting is performed on a background thread to avoid blocking the main rendering loop [S2, unofficial].
- **Strengths:** Ensures correct translucent blending for Gaussian splats and eliminates popping artifacts when orbiting the camera by automatically updating the sort order [S2, unofficial].
- **Limitations:** Requires recomputing distances and resorting whenever the camera moves [G].
- **When to Use:** When rendering Gaussian splats with translucent blending and the camera position changes frequently [G].
- **When Not to Use:** When the camera is static, or when performance is critical and sorting overhead is unacceptable [G].

## Background
Default Camera Sort was introduced to fix visual popping artifacts caused by view-independent loading order in Gaussian splat rendering [S2, unofficial]. It was part of a series of improvements including SPZ v4 reader support and iOS SplatNode updates [S1, unofficial]. The change removes the most likely AI-generated bug associated with the previous default sort source [S1, unofficial].

## Sources
[S1] Explore: Gaussian splatting, OpenUSD, AI world generation, volumetric video — study, https://github.com/sceneview/sceneview/issues/4023, fetched 2026-10-27 (unofficial)
[S2] feat(sceneview): sort splats for the scene camera by default and add …, https://github.com/sceneview/sceneview/commit/e7e8fd42c0b46c8e9c62db902f6bb1e60474006f, fetched 2026-10-30 (unofficial)
[S3] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
