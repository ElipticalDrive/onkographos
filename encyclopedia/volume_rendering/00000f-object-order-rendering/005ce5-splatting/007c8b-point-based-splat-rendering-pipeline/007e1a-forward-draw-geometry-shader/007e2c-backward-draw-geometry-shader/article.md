# Backward Draw Geometry Shader

Also called: BackwardDraw.geom

## Overview
The Backward Draw Geometry Shader transforms pre-sorted splat points into screen-space quads for a backward rendering pass, utilizing pre-sorted indices to maintain depth order [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A single point per invocation with `instanceID` in location 0 [S1, unofficial].
*   **Output:** A triangle strip with 4 vertices [S1, unofficial].
*   **Output Attributes:**
    *   `color` (vec3, location 0) [S1, unofficial].
    *   `conic` (vec3, location 1) [S1, unofficial].
    *   `mean2D` (vec2, location 2) [S1, unofficial].
    *   `opacity` (float, location 3) [S1, unofficial].
    *   `sortIdx` (uint, location 4) [S1, unofficial].
    *   `quadPos` (noperspective vec2, location 5) [S1, unofficial].

**Data Structures**
*   `bSortPayloads`: A `std430` readonly buffer at binding `SBUF_SORT_PAYLOADS_BINDING` containing an array of `uint` indices [S1, unofficial].

**Steps**
1.  Retrieve the sort index by mapping the input `instanceID` to `orderIdx` and looking up the payload:
    $$ \text{sortIdx} = \text{gSortPayloads}[\text{orderIdx}] $$ [S1, unofficial].
2.  Load the splat view and quad data using the `sortIdx`:
    $$ \text{splatView} = \text{loadSplatView}(\text{sortIdx}) $$
    $$ \text{splatQuad} = \text{loadSplatQuad}(\text{sortIdx}) $$ [S1, unofficial].
3.  Clamp color to 1.0 if `PIXEL_T_FORMAT` is `FORMAT_UNORM8` or `FORMAT_UNORM16` [S1, unofficial].
4.  Calculate the quad bound size based on opacity:
    $$ \text{quadBound} = \text{opacity2quadBound}(\text{splatView.geom.opacity}) $$ [S1, unofficial].
5.  Load the camera and transform splat geometry to clip space:
    *   `meanClip` from `mean2D` [S1, unofficial].
    *   `axisClip1` from `axis1` [S1, unofficial].
    *   `axisClip2` from `axis2` [S1, unofficial].
6.  Loop over 4 vertices (`VERT_NUM`), setting output attributes and computing clip position:
    $$ \text{gl\_Position} = \text{vec4}(\text{meanClip} + \text{axisClip1} \times \text{gOut.quadPos.x} + \text{axisClip2} \times \text{gOut.quadPos.y}, 0, 1) $$ [S1, unofficial].
    where `gOut.quadPos = kVerts[i] * quadBound` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: instanceID (uint)
# Globals: gSortPayloads (list of uint), splat_views (list of dict), splat_quads (list of dict), camera (dict), PIXEL_T_FORMAT (str)
# Constants: VERT_NUM = 4, kVerts = [(-1, -1), (1, -1), (1, 1), (-1, 1)]

def opacity2quad_bound(opacity):
    # Maps opacity to screen-space quad bound size [G]
    return opacity

def transform_to_clip_space(vec2d, camera):
    # Projects 2D splat coordinates to clip space using camera projection matrix [G]
    return (vec2d[0], vec2d[1], 0.0)

def backward_draw_geometry_shader(instanceID):
    orderIdx = instanceID
    sortIdx = gSortPayloads[orderIdx]
    
    splatView = splat_views[sortIdx]
    splatQuad = splat_quads[sortIdx]
    
    color = splatView["color"]
    if PIXEL_T_FORMAT in ("FORMAT_UNORM8", "FORMAT_UNORM16"):
        color = min(color, 1.0)
        
    quadBound = opacity2quad_bound(splatView["geom"]["opacity"])
    
    meanClip = transform_to_clip_space(splatView["mean2D"], camera)
    axisClip1 = transform_to_clip_space(splatView["axis1"], camera)
    axisClip2 = transform_to_clip_space(splatView["axis2"], camera)
    
    output_vertices = []
    for i in range(VERT_NUM):
        quadPos = (kVerts[i][0] * quadBound, kVerts[i][1] * quadBound)
        gl_Position = (
            meanClip[0] + axisClip1[0] * quadPos[0] + axisClip2[0] * quadPos[1],
            meanClip[1] + axisClip1[1] * quadPos[0] + axisClip2[1] * quadPos[1],
            0.0,
            1.0
        )
        output_vertices.append({
            "color": color,
            "conic": splatView["conic"],
            "mean2D": splatView["mean2D"],
            "opacity": splatView["geom"]["opacity"],
            "sortIdx": sortIdx,
            "quadPos": quadPos
        })
    return output_vertices
```

**Parameters and Edge Cases**
*   `VERT_NUM`: Number of vertices in the quad (typically 4) [S1, unofficial].
*   `kVerts`: Normalized coordinates for the quad vertices [S1, unofficial].
*   **Precision:** Clamping color to 1.0 is required for `FORMAT_UNORM8` and `FORMAT_UNORM16` to prevent overflow [S1, unofficial].
*   **Boundaries:** The quad bound size is dynamically calculated based on opacity, affecting the screen-space extent of the splat [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Backward Draw Geometry Shader is implemented in the VkDiffGaussianRasterizer project [S1, unofficial].

## Sources
[S1] AdamYuan/VkDiffGaussianRasterizer, https://github.com/AdamYuan/VkDiffGaussianRasterizer, fetched 2026-11-05 (unofficial)
