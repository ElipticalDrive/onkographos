# Double-sided Depth Rendering


## Overview
Double-sided depth rendering generates a complete depth map for a mesh by rendering front-facing and back-facing geometry separately and combining the results [S1, unofficial]. It solves the problem of missing depth information for occluded or back-facing surfaces that standard single-pass rendering culls [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A triangle mesh defined by vertex positions and face indices [S1, unofficial].
- Output: A single depth map image where each pixel contains the minimum positive depth value from any surface intersection [S1, unofficial].

**Data Structures:**
- `vertices`: Array of 3D coordinates $(x, y, z)$ [S1, unofficial].
- `faces`: Array of integer indices $[i, j, k]$ defining triangles [S1, unofficial].
- `depth_map`: 2D array of floating-point values, initialized to infinity or zero [S1, unofficial].

**Steps:**
1. Render depth maps for the original mesh orientation [S1, unofficial].
2. Swap face indices $[1, 2]$ to flip normals [S1, unofficial].
3. Render depth maps for the flipped mesh [S1, unofficial].
4. Restore original face order [S1, unofficial].
5. For each pixel, take the minimum positive depth from either render [S1, unofficial].

**Formula:**
For a pixel at coordinate $(u, v)$:
$$ D(u, v) = \min(D_{front}(u, v), D_{back}(u, v)) $$
where $D_{front}$ and $D_{back}$ are treated as infinity if no intersection occurred [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def double_sided_depth_rendering(vertices, faces, rasterize):
    # Step 1: Render depth maps for the original mesh orientation
    depth_map_1 = rasterize(vertices, faces)
    
    # Step 2: Swap face indices [1, 2] to flip normals
    flipped_faces = [[f[1], f[0], f[2]] for f in faces]
    
    # Step 3: Render depth maps for the flipped mesh
    depth_map_2 = rasterize(vertices, flipped_faces)
    
    # Step 4: Restore original face order
    # faces = original_faces
    
    # Step 5: For each pixel, take the minimum positive depth from either render
    height, width = len(depth_map_1), len(depth_map_1[0])
    depth_map = [[0.0] * width for _ in range(height)]
    for r in range(height):
        for c in range(width):
            d1 = depth_map_1[r][c]
            d2 = depth_map_2[r][c]
            # Equivalent to: depth_map = np.where(d1 > 0, d1, d2)
            if d1 > 0:
                depth_map[r][c] = d1
            else:
                depth_map[r][c] = d2
            # Equivalent to: depth_map = np.where((d2 > 0) & (d2 < depth_map), d2, depth_map)
            if d2 > 0 and d2 < depth_map[r][c]:
                depth_map[r][c] = d2
    return depth_map

def rasterize(vertices, faces):
    # Standard rasterization: project vertices, iterate triangles,
    # write minimum positive depth to depth buffer per pixel.
    Not given in the sources.
```

**Edge Cases and Pitfalls:**
- **Culling Flags:** Some rendering APIs (e.g., `pyrender`) may ignore `no_culling` flags for depth buffers, requiring explicit double-sided rendering as described [S1, unofficial].
- **Precision:** Not given in the sources.
- **Degenerate Input:** Not given in the sources.

## Subtopics

### Thickness Computation via Additive Depth Blending
Computes the thickness of a non-convex object by summing the depths of all front-facing and back-facing intersections per pixel and subtracting them [S2, unofficial]. This solves the limitation of simple back-minus-front depth difference, which fails for non-convex geometry with multiple ray intersections [S2, unofficial]. It avoids depth peeling by using additive blending to accumulate depths, which is simpler and faster for thickness estimation [S2, unofficial]. Originally found in the NVIDIA Fog Volume SDK sample [S2, unofficial].

**Steps:**
1. Enable additive blending for the depth buffer writes [S2, unofficial].
2. Render the scene's front-facing polygons first [S2, unofficial].
3. Render the scene's back-facing polygons second [S2, unofficial].
4. Read the accumulated depth buffer values per pixel and compute thickness as $(\sum \text{front-face depths}) - (\sum \text{back-face depths})$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Handles non-convex geometry correctly where single-pass culling fails [S1, unofficial]. Simple to implement [S2, unofficial].
- **Limitations:** Does not handle self-occlusion within a single ray path beyond the first/last intersection unless additive blending is used for thickness [S2, unofficial]. Performance is halved due to two passes [S1, unofficial].
- **When to use:** When complete depth coverage is required for non-convex meshes, or when computing thickness for participating media [S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
The technique of rendering front and back faces separately to capture complete geometry is a standard workaround in computer graphics when hardware culling is too aggressive or when specific depth information for occluded surfaces is needed [S1, unofficial]. The specific application of this method for thickness computation via additive blending was shared by Thorsten Scheuerman and originally found in the NVIDIA Fog Volume SDK sample [S2, unofficial]. The use of double-sided rendering for depth maps in the context of neural rendering pipelines (e.g., DN-Splatter) addresses the failure of standard culling flags in certain libraries like `pyrender` [S1, unofficial].

## Sources
[S1] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
[S2] May | 2007 | Level of Detail, https://levelofdetail.wordpress.com/2007/05/, fetched 2026-10-30 (unofficial)
