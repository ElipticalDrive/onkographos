# 3D Polygon Clipping and Edge Coverage

Also called: Edge coverage clipping, Perspective-correct polygon clipping

## Overview
This method clips a content rectangle to a box and near plane to return a 3–5 vertex polygon for perspective-correct texture interpolation [S1, unofficial]. It differs from standard rasterization by computing analytic edge coverage and bounding UV coordinates within the source content rectangle even when the polygon is pushed out for coverage calculation [S1, unofficial]. It builds on [Frustum Clipping (Sutherland-Hodgman)](25038-frustum-clipping-sutherland-hodgman.md) [G].

## How it works
**Inputs:** A 3D quad defined in local space, its transformation matrix, the view frustum planes, and the near plane threshold ($w \ge 1/256$) [S1, unofficial].
**Outputs:** A list of 3 to 5 vertices (or empty if the polygon is edge-on), where each vertex contains canvas position, local point, texture coordinate ($u, v$), and depth ($w$) [S1, unofficial].

**Data Structures:**
The vertex structure (`drawn_vertex`) contains:
- `canvas_point`: 2D screen coordinates.
- `local_point`: 3D local coordinates.
- `uv`: 2D texture coordinates.
- `w`: Depth value for perspective division.
- `uv_bounds`: 2D bounding box of the *unpushed* polygon's UVs (used for clamping) [S1, unofficial].

**Steps:**
1. **Edge-On Check:** Calculate the plane's unit normal $\mathbf{n}$ [S1, unofficial]. If $|n_z| < 10^{-6}$, return empty [S1, unofficial]. This prevents degenerate slivers when a canvas-sized item is rotated exactly 90 degrees, which would otherwise cause precision issues where `unplace` returns no valid inverse map [S1, unofficial].
2. **Clipping:** Clip the content rectangle against the view frustum box and the near plane ($w \ge 1/256$) in the local frame [S1, unofficial]. This yields a polygon with 3 to 5 vertices [S1, unofficial].
3. **Vertex Construction:** For each vertex of the clipped polygon: Calculate the clip position as $(ndc \cdot w, 0, w)$ to ensure perspective-correct interpolation of texture coordinates [S1, unofficial]. Store the original (unpushed) UV bounds in the vertex's `uv_bounds` field [S1, unofficial].
4. **Edge Coverage Calculation:** Push the polygon vertices out by one pixel using the inverse map (`unplace`) to generate fringe vertices [S1, unofficial]. Calculate the signed distance $d$ from the fragment to the edge [S1, unofficial]. Compute coverage as $\text{clamp}(d + 0.5, 0, 1)$ [S1, unofficial].
5. **UV Clamping:** When sampling the texture, clamp the UV coordinates to the `uv_bounds` stored in the vertex [S1, unofficial]. This prevents extrapolation past the crop or fill clip boundaries for pushed-out fringe pixels [S1, unofficial]. Use the unclamped UV's gradients for anisotropic filtering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def draw_3d_polygon(quad_vertices, transform_matrix, frustum_planes, near_plane_w=1/256):
    # Step 1: Edge-on check
    e1 = quad_vertices[1].pos - quad_vertices[0].pos
    e2 = quad_vertices[2].pos - quad_vertices[0].pos
    normal = normalize(cross(e1, e2))
    if abs(normal.z) < 1e-6:
        return []

    # Step 2: Clip against frustum and near plane
    near_plane = {'n': vec3(0, 0, -1), 'd': -near_plane_w}
    clipped = clip_convex_polygon(quad_vertices, frustum_planes + [near_plane])
    if not clipped:
        return []

    result_vertices = []
    for v in clipped:
        # Step 3: Construct vertex
        ndc = perspective_divide(transform_matrix @ vec4(v.pos, 1.0))
        w = ndc.w
        clip_pos = vec3(ndc.x * w, 0.0, w)
        uv_bounds = compute_uv_bounds(quad_vertices)

        result_vertices.append({
            'canvas_point': ndc.xy,
            'local_point': v.pos,
            'uv': v.uv,
            'w': w,
            'uv_bounds': uv_bounds,
            'clip_pos': clip_pos
        })
    return result_vertices

def compute_uv_bounds(vertices):
    us = [v.uv.x for v in vertices]
    vs = [v.uv.y for v in vertices]
    return {'min': vec2(min(us), min(vs)), 'max': vec2(max(us), max(vs))}

def clip_convex_polygon(poly, planes):
    output = poly
    for plane in planes:
        input = output
        output = []
        for i in range(len(input)):
            curr = input[i]
            next_v = input[(i + 1) % len(input)]
            curr_inside = dot(curr.pos, plane['n']) >= plane['d']
            next_inside = dot(next_v.pos, plane['n']) >= plane['d']
            if curr_inside:
                output.append(curr)
            if curr_inside != next_inside:
                t = (plane['d'] - dot(curr.pos, plane['n'])) / dot(next_v.pos - curr.pos, plane['n'])
                output.append(interpolate(curr, next_v, t))
    return output if output else []

def interpolate(a, b, t):
    return {**a, 'pos': a.pos + t * (b.pos - a.pos), 'uv': a.uv + t * (b.uv - a.uv)}

def sample_texture(vertex, fragment_uv, grad_u, grad_v):
    # Step 5: Clamp UV to prevent extrapolation
    clamped_uv = clamp(fragment_uv, vertex['uv_bounds']['min'], vertex['uv_bounds']['max'])
    # Sample with implicit derivatives (unclamped gradients)
    color = texture_sample_grad(clamped_uv, grad_u, grad_v)
    return color

def compute_edge_coverage(fragment_pos, pushed_vertices):
    # Step 4: Calculate signed distance d from fragment to edge
    # Push polygon out by one pixel via unplace (inverse projection)
    d = signed_distance_to_edge(fragment_pos, pushed_vertices)
    return clamp(d + 0.5, 0, 1)
```

**Parameters:**
- Near plane threshold: $1/256$ [S1, unofficial].
- Edge coverage bias: $0.5$ in the clamp function [S1, unofficial].
- Edge-on threshold: $10^{-6}$ for $|n_z|$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision Slivers:** In f32, a quarter turn leaves a sliver whose area grows with the item, causing a canvas-sized item turned exactly 90 degrees to return a polygon thousands of pixels tall while `unplace` returned none [S1, unofficial].
- **UV Extrapolation:** A pushed-out fringe pixel extrapolated its UV past the crop or fill clip [S1, unofficial].
- **Derivative Shortening:** Derivatives are taken across a 2x2 quad, so an inside pixel sharing a quad with a clamped fringe pixel also gets a shortened derivative (about one row along a 3D item's edge) [S1, unofficial].
- **Anisotropic Filtering Loss:** Lavapipe filters `textureSampleGrad` isotropically, losing anisotropy (scenario C score 18 instead of 6.2) [S1, unofficial].
- **2D Items:** 2D items keep their quad with $w = 1$ and no edge lines [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** A cropped item's edge metric was 7.4 with the clamp and 9.3 without, with a limit of 8 [S1, unofficial].
- **Strengths:** Perspective-correct interpolation, accurate edge coverage, handles UV bounding correctly [S1, unofficial].
- **Limitations:** Dependent on hardware's anisotropic filtering support; precision issues with extreme rotations if not checked [S1, unofficial].

## Background
This method was developed as part of the JStream project, specifically in the context of X1 part 1 and part 2 of the rendering system [S1, unofficial]. It addresses the need for accurate 3D polygon rendering with perspective-correct texture mapping and edge anti-aliasing [S1, unofficial]. The implementation includes fixes for edge-on detection, UV clamping, and derivative handling to ensure visual correctness across various scenarios [S1, unofficial].

## Sources
[S1] fix(render): build 3D mip chains from the crop, and rebuild them once per change, https://github.com/jeffmhopkins/JStream/pull/687, fetched 2026-11-08 (unofficial)
