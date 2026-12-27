# Double-sided Depth Rendering
## Overview
Double-sided depth rendering generates a complete depth map for a mesh by rendering front-facing and back-facing geometry separately and combining the results [S1, unofficial]. It solves the problem of missing depth information for occluded or back-facing surfaces that standard single-pass rendering culls [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A mesh and camera configuration [G].
- Output: A single depth map image where each pixel contains the minimum positive depth value from any surface intersection [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1. Render depth maps for the original mesh orientation [S1, unofficial].
2. Swap face indices $[1, 2]$ to flip normals [S1, unofficial].
3. Render depth maps for the flipped mesh [S1, unofficial].
4. Restore original face order [S1, unofficial].
5. For each pixel, take the minimum positive depth from either render [S1, unofficial].

**Formulas:**
The sources specify a procedural combination rule rather than a closed-form equation [S1, unofficial]. Let $D_{front}(u,v)$ and $D_{back}(u,v)$ be the depth values at pixel $(u,v)$ from the first and second renders, respectively. The combination proceeds in two steps:
1. $D(u,v) = \begin{cases} D_{front}(u,v) & \text{if } D_{front}(u,v) > 0 \\ D_{back}(u,v) & \text{otherwise} \end{cases}$
2. $D(u,v) = \begin{cases} D_{back}(u,v) & \text{if } D_{back}(u,v) > 0 \land D_{back}(u,v) < D(u,v) \\ D(u,v) & \text{otherwise} \end{cases}$

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
- **Culling Flags:** Some rendering APIs (e.g., `pyrender`) may ignore `no_culling` flags for depth buffers, requiring explicit double-sided rendering as described [S1, unofficial].
- **Precision and Boundaries:** Not given in the sources.
- **Degenerate Input:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def double_sided_depth_rendering(depth_map_1, depth_map_2):
    # Rasterization step is standard [G].
    # depth_map_1 and depth_map_2 are 2D arrays of shape (H, W)
    
    # Step 5: Combine using the exact two-step logic from the sources [S1, unofficial]
    # Initialize with depth_map_1 where > 0, else depth_map_2
    depth_map = [[d1 if d1 > 0 else d2 for d1, d2 in zip(row1, row2)] 
                 for row1, row2 in zip(depth_map_1, depth_map_2)]
    
    # Update where depth_map_2 is positive and strictly smaller
    for r in range(len(depth_map)):
        for c in range(len(depth_map[r])):
            d2 = depth_map_2[r][c]
            if d2 > 0 and d2 < depth_map[r][c]:
                depth_map[r][c] = d2
    return depth_map
```

## Subtopics

### Thickness Computation via Additive Depth Blending
Computes the thickness of a non-convex object by summing the depths of all front-facing and back-facing intersections per pixel and subtracting them [S2, unofficial]. This solves the limitation of simple back-minus-front depth difference, which fails for non-convex geometry with multiple ray intersections [S2, unofficial]. It avoids depth peeling by using additive blending to accumulate depths, which is simpler and faster for thickness estimation [S2, unofficial]. Originally found in the NVIDIA Fog Volume SDK sample [S2, unofficial].

**Steps:**
1. Enable additive blending for the depth buffer writes [S2, unofficial].
2. Render the scene's front-facing polygons first [S2, unofficial].
3. Render the scene's back-facing polygons second [S2, unofficial].
4. Read the accumulated depth buffer values per pixel and compute thickness as $(\sum \text{front-face depths}) - (\sum \text{back-face depths})$ [S2, unofficial].

## Operating characteristics
- **Strengths:** Captures complete geometry for non-convex meshes where single-pass culling fails [S1, unofficial]. The additive blending variant avoids the complexity of depth peeling for thickness estimation [S2, unofficial].
- **Limitations:** Requires two separate rendering passes per view [S1, unofficial]. Does not resolve multiple internal intersections per ray without the additive blending variant [S2, unofficial].
- **When to use:** When complete depth coverage is required for non-convex meshes, or when computing thickness for participating media [S1, unofficial][S2, unofficial].

## Background
The technique of rendering front and back faces separately to capture complete geometry is a standard workaround in computer graphics when hardware culling is too aggressive or when specific depth information for occluded surfaces is needed [S1, unofficial]. The specific application of this method for thickness computation via additive blending was shared by Thorsten Scheuerman and originally found in the NVIDIA Fog Volume SDK sample [S2, unofficial]. The use of double-sided rendering for depth maps in the context of neural rendering pipelines (e.g., DN-Splatter) addresses the failure of standard culling flags in certain libraries like `pyrender` [S1, unofficial].

## Sources
[S1] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
[S2] May | 2007 | Level of Detail, https://levelofdetail.wordpress.com/2007/05/, fetched 2026-10-30 (unofficial)
