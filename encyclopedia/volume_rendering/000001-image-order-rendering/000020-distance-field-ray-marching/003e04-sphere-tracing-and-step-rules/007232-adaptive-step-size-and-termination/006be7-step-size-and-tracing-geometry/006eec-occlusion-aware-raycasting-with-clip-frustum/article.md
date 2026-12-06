# Occlusion-Aware Raycasting with Clip Frustum

Also called: simpleRaycastLodDepthOcclusion

## Overview
Occlusion-Aware Raycasting with Clip Frustum is an optimization for volume rendering that reduces overdraw by culling rays that are fully occluded by foreground geometry and clipping the ray segment to the nearest occluding surface [S1, unofficial]. It extends standard EA-raycasting by incorporating an occlusion map and a scene depth map to determine valid ray intervals, thereby avoiding expensive volume sampling in empty or blocked regions [S1, unofficial].

## How it works
This method operates in a fragment shader context, building upon the ray initialization and marching logic of the parent method [Step Size and Tracing Geometry](20976-step-size-and-tracing-geometry.md) [S1, unofficial]. It requires additional input textures to perform occlusion testing and depth clipping before or during the raymarching loop [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `passUV`: The current fragment's normalized texture coordinates (vec2).
*   `uvwStart`: The ray start point in texture space (vec4), where `.a` is the linearized view Z depth.
*   `uvwEnd`: The ray end point in texture space (vec4), where `.a` is the linearized view Z depth.
*   `occlusion_map`: A `sampler2D` storing occlusion data.
*   `scene_depth_map`: A `sampler2D` storing linearized scene depth.
*   `occlusion_clip_frustum_front`: A `sampler2D` storing front clipping plane data.
*   `uViewToTexture`: A 4x4 matrix transforming view-space coordinates to texture space.
*   `step_size`: The base step size for the marching loop [G].

**Outputs:**
*   `fragFirstHit`: The result of the raycast, specifically the first hit distance or depth.
*   `gl_FragDepth`: The depth value written to the depth buffer.

### Data Structures
The method relies on three additional 2D textures bound to sampler units:
1.  `occlusion_map`: Stores occlusion values per pixel [S1, unofficial].
2.  `scene_depth_map`: Stores linearized depth values per pixel [S1, unofficial].
3.  `occlusion_clip_frustum_front`: Stores front clipping plane information [S1, unofficial].

### Steps
1.  **Sample Occlusion Clip Frustum Front**: If `occlusion_clip_frustum_front` is provided, sample it using `passUV` to get `clipFrustumFront` [S1, unofficial].
2.  **Transform Clip Frustum Front**: Convert the sampled `clipFrustumFront` from clip space to texture space using the view-to-texture matrix [S1, unofficial].
3.  **Sample Occlusion Map**: Sample `occlusion_map` at `passUV` to get `uvwOcclusion` [S1, unofficial].
4.  **Check Occlusion**: If `uvwOcclusion.x < 1.0`, the pixel is considered occluded, and the ray is culled or terminated early [S1, unofficial].
5.  **Sample Scene Depth**: If `scene_depth_map` is provided, sample it to get `scene_depth`, which must be in linearized view Z [S1, unofficial].
6.  **Clip Ray End**: Compare `scene_depth` with the current ray end depth `uvwEnd.a` [S1, unofficial]. If `scene_depth < uvwEnd.a`, the ray is clipped by the scene geometry [S1, unofficial]. Compute the new end depth as `endDepth = max(scene_depth, uvwStart.a)` [S1, unofficial]. Transform the new end depth to texture space via `uvwEnd = uViewToTexture * getViewCoord(vec3(passUV, endDepth))` and update `uvwEnd.a = endDepth` [S1, unofficial].
7.  **Ray Marching**: Proceed with the standard raymarching loop from the parent method using the potentially clipped `uvwStart` and `uvwEnd` [S1, unofficial].
8.  **Output Depth**: Set `gl_FragDepth` and `fragFirstHit` based on `raycastResult.firstHit` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def occlusion_aware_ray_cast(passUV, uvwStart, uvwEnd, uViewToTexture,
                             occlusion_map=None, scene_depth_map=None,
                             occlusion_clip_frustum_front=None, step_size=0.01):
    # Step 1 & 2: Sample and transform occlusion clip frustum front
    if occlusion_clip_frustum_front is not None:
        clipFrustumFront = texture(occlusion_clip_frustum_front, passUV)
        clipFrustumFront.rgb = (uViewToTexture * getViewCoord(vec3(passUV, clipFrustumFront.a))).xyz

    # Step 3 & 4: Sample and check occlusion map
    uvwOcclusion = texture(occlusion_map, passUV)
    if uvwOcclusion.x < 1.0:
        # Ray is fully occluded by foreground geometry [S1, unofficial]
        return fragFirstHit=0.0, gl_FragDepth=uvwEnd.a

    # Step 5 & 6: Sample scene depth and clip ray end
    if scene_depth_map is not None:
        scene_depth = texture(scene_depth_map, passUV).x
        if scene_depth < uvwEnd.a:
            endDepth = max(scene_depth, uvwStart.a)
            uvwEnd = uViewToTexture * getViewCoord(vec3(passUV, endDepth))
            uvwEnd.a = endDepth

    # Step 7: Ray marching (inherited from parent method)
    # Advances t from uvwStart.a to uvwEnd.a using step_size, sampling volume data
    raycastResult = rayMarch(uvwStart, uvwEnd, step_size)

    # Step 8: Output
    fragFirstHit = raycastResult.firstHit
    gl_FragDepth = raycastResult.firstHit
    return fragFirstHit, gl_FragDepth

def getViewCoord(view_pos):
    return vec4(view_pos, 1.0) [G]

def texture(sampler, uv):
    return sampler.sample(uv) [G]
```

### Parameters and Edge Cases
*   **Coordinate Space Consistency**: The scene depth check requires `scene_depth` and `uvwStart.a`/`uvwEnd.a` to be in the same coordinate space, specifically linearized view Z [S1, unofficial]. Failure to linearize depth will result in incorrect clipping [S1, unofficial].
*   **Occlusion Value Interpretation**: The check `uvwOcclusion.x < 1.0` assumes that a value of `1.0` indicates no occlusion [S1, unofficial]. Values less than 1.0 indicate occlusion [S1, unofficial].
*   **Clipping Logic**: The clipping uses `max(scene_depth, uvwStart.a)` to ensure the ray end is not clipped behind the ray start, preventing invalid ray segments [S1, unofficial].

## Operating characteristics
*   **Performance**: Reduces overdraw by skipping volume sampling in occluded regions [S1, unofficial]. The cost is the additional texture lookups for occlusion and depth maps [S1, unofficial].
*   **Memory**: Requires storage for `occlusion_map`, `scene_depth_map`, and `occlusion_clip_frustum_front` [S1, unofficial].
*   **Limitations**: Requires a pre-pass or concurrent generation of occlusion and depth maps [S1, unofficial]. Accuracy depends on the resolution and precision of these maps [S1, unofficial].

## Background
This method originates from an unofficial implementation of volume rendering techniques [S1, unofficial]. It is designed to optimize raycasting in contexts where performance is critical.

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
