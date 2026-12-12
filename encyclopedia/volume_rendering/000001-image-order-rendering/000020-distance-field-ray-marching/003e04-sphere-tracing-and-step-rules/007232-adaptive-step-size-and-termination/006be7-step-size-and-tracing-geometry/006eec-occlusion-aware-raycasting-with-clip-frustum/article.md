# Occlusion-Aware Raycasting with Clip Frustum

Also called: simpleRaycastLodDepthOcclusion

## Overview
This method extends EA-raycasting by utilizing an occlusion map and a scene depth map to cull rays that are fully occluded by foreground geometry and to clip the ray's start and end points to those occluding surfaces [S1, unofficial]. It distinguishes itself from sibling methods like [Non-Linear Sphere Tracing](4079-non-linear-sphere-tracing.md) and [Cone Tracing](5679-cone-tracing.md) by relying on pre-computed 2D depth and occlusion buffers rather than local geometric derivatives or cone approximations for early termination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (derived from screen coordinates), volume texture, transfer function, `occlusion_map`, `scene_depth_map`, `occlusion_clip_frustum_front`, `uvwStart.a` (initial depth bound), `camera_origin`, `camera_direction`, `max_steps`, `epsilon`, and `step_size` [S1, unofficial][G].
*   **Outputs:** Final color, `fragFirstHit` (boolean), and `gl_FragDepth` [S1, unofficial].

**Data Structures:**
*   `occlusion_map`: `sampler2D`. Stores occlusion values per pixel [S1, unofficial].
*   `scene_depth_map`: `sampler2D`. Stores linearized view-space depth of scene geometry [S1, unofficial].
*   `occlusion_clip_frustum_front`: `sampler2D`. Stores clip-space depth information for the frustum front plane [S1, unofficial].
*   `passUV`: The current fragment's texture coordinates [S1, unofficial].
*   `uViewToTexture`: A $4 \times 4$ matrix transforming view-space coordinates to texture space [S1, unofficial].

**Numbered Steps:**
1.  **Sample Occlusion Clip Frustum Front:** If `OCCLUSION_MAP` is defined, sample the front clip frustum texture:
    $$ \text{clipFrustumFront} = \text{texture}(\text{occlusion\_clip\_frustum\_front}, \text{passUV}) $$
2.  **Transform to Texture Space:** Convert the clip-space depth to texture space coordinates:
    $$ \text{clipFrustumFront.rgb} = (\text{uViewToTexture} \times \text{getViewCoord}(\text{vec3}(\text{passUV}, \text{clipFrustumFront.a}))).\text{xyz} $$
    *Note: `getViewCoord` converts NDC to view space [G].*
3.  **Sample Occlusion Map:** Retrieve the occlusion value for the current pixel:
    $$ \text{uvwOcclusion} = \text{texture}(\text{occlusion\_map}, \text{passUV}) $$
4.  **Check Full Occlusion:** If `uvwOcclusion.x < 1.0`, the ray is fully occluded by foreground geometry. Terminate raycasting immediately and return a transparent value [S1, unofficial].
    *   *Pitfall:* The condition assumes `1.0` indicates **no** occlusion [S1, unofficial].
5.  **Sample Scene Depth:** If `SCENE_DEPTH` is defined, sample the linearized depth of the scene geometry:
    $$ \text{scene\_depth} = \text{texture}(\text{scene\_depth\_map}, \text{passUV}).x $$
6.  **Clip Ray End:** Compare the scene depth against the ray's current end parameter (`uvwEnd.a`). If the scene geometry is closer than the ray's intended end point, clip the ray end to the scene depth:
    $$ \text{endDepth} = \max(\text{scene\_depth}, \text{uvwStart.a}) $$
    $$ \text{uvwEnd} = \text{uViewToTexture} \times \text{getViewCoord}(\text{vec3}(\text{passUV}, \text{endDepth})) $$
    $$ \text{uvwEnd.a} = \text{endDepth} $$
    *   *Pitfall:* `scene_depth` and `uvwStart.a`/`uvwEnd.a` must be in the same coordinate space (linearized view Z) [S1, unofficial].
7.  **Ray Marching:** Perform the standard volume raymarching loop using the clipped `uvwStart` and `uvwEnd` parameters [S1, unofficial].
8.  **Output:** Set `fragFirstHit` based on `raycastResult.firstHit` and write `gl_FragDepth` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def occlusion_aware_ray_cast(passUV, uViewToTexture, scene_func, max_steps, epsilon, step_size, uvwStart_a, camera_origin, camera_direction):
    """
    Raycasting with occlusion culling and depth clipping.
    
    Args:
        passUV (vec2): Fragment texture coordinates.
        uViewToTexture (mat4): Matrix transforming view coords to texture space.
        scene_func (function): Evaluates volume density/SDF at point p.
        max_steps (int): Maximum iterations.
        epsilon (float): Convergence threshold.
        step_size (float): Base step size for marching.
        uvwStart_a (float): Initial depth bound in linearized view Z.
        camera_origin (vec3): Ray origin.
        camera_direction (vec3): Normalized ray direction.
        
    Returns:
        tuple: (color: vec4, hit: bool, depth: float)
    """
    # 1. Sample Occlusion Clip Frustum Front
    clipFrustumFront = texture2D("occlusion_clip_frustum_front", passUV)

    # 2. Transform to Texture Space
    # getViewCoord converts NDC to view space [G]
    ndc_coord = vec3(passUV.x * 2.0 - 1.0, passUV.y * 2.0 - 1.0, clipFrustumFront.a)
    view_coord = ndc_to_view(ndc_coord)
    clipFrustumFront_rgb = (uViewToTexture * vec4(view_coord, 1.0)).xyz

    # 3. Sample Occlusion Map
    uvwOcclusion = texture2D("occlusion_map", passUV)

    # 4. Check Full Occlusion
    # 1.0 indicates no occlusion; values < 1.0 indicate occlusion [S1, unofficial]
    if uvwOcclusion.x < 1.0:
        return vec4(0.0, 0.0, 0.0, 0.0), False, 0.0

    # 5. Sample Scene Depth
    scene_depth = texture2D("scene_depth_map", passUV).x

    # 6. Clip Ray End
    # scene_depth and uvwStart.a/uvwEnd.a must be in linearized view Z [S1, unofficial]
    endDepth = max(scene_depth, uvwStart_a)

    # Transform clipped end depth back to texture space
    endViewCoord = vec3(passUV.x * 2.0 - 1.0, passUV.y * 2.0 - 1.0, endDepth)
    endViewCoord = ndc_to_view(endViewCoord)
    uvwEnd = uViewToTexture * vec4(endViewCoord, 1.0)
    uvwEnd_a = endDepth

    # 7. Ray Marching Loop
    # t represents depth along the view direction, bounded by uvwStart.a and uvwEnd.a [S1, unofficial]
    t = uvwStart_a
    hit = False
    final_color = vec4(0.0)

    for i in range(max_steps):
        if t > uvwEnd_a:
            break
        # Convert depth t to 3D position p
        p = camera_origin + camera_direction * (t / camera_direction.z)
        val = scene_func(p)
        if abs(val) < epsilon:
            hit = True
            break
        step = max(1e-6, min(1.0, abs(val)))
        t += step

    # 8. Output
    return final_color, hit, t
```

**Edge Cases and Pitfalls:**
*   *Coordinate Space Mismatch:* `scene_depth` and `uvwStart.a`/`uvwEnd.a` must both be linearized view Z values; otherwise, clipping produces incorrect bounds [S1, unofficial].
*   *Occlusion Threshold:* The check `uvwOcclusion.x < 1.0` assumes `1.0` means fully transparent/unoccluded; values below `1.0` trigger immediate termination [S1, unofficial].
*   *Division by Zero:* Converting depth $t$ to distance requires dividing by `camera_direction.z`; rays parallel to the view plane must be handled or clamped [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of steps within the clipped frustum; the occlusion check is $O(1)$ per pixel [S1, unofficial].
*   **Memory Complexity:** Requires storage for `occlusion_map`, `scene_depth_map`, and `occlusion_clip_frustum_front` [S1, unofficial].
*   **Performance:** Significantly reduces computation for rays that hit foreground geometry, as they are culled before volume evaluation [S1, unofficial].
*   **Strengths:** Effective for scenes with complex foreground geometry overlapping volumes [S1, unofficial].
*   **Limitations:** Requires pre-pass rendering to generate depth and occlusion maps; precision issues may arise if depth maps are not linearized consistently [S1, unofficial].

## Background
This method is an extension of EA-raycasting that uses occlusion and scene depth maps to cull rays and clip ray start/end points [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
