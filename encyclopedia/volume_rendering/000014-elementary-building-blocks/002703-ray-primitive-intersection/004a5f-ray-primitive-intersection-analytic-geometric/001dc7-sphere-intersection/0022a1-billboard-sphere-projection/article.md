# Billboard Sphere Projection

Also called: Spherical Contribution Factor Rendering, Billboard Sphere Rendering with Depth Offset, Billboard with depth adjustment, Point sprite sphere

## Overview
Billboard Sphere Projection renders 3D volumetric points as 2D billboards (quads) that simulate spherical geometry and depth via fragment shader calculations [S1, unofficial]. It solves the problem of rendering point-based volumetric data without requiring expensive ray-marching or pre-sorted depth buffers by computing a spherical contribution factor and adjusting per-fragment depth [S1, unofficial]. Unlike [Sphere Intersection](1620-sphere-intersection.md), which intersects rays with geometric primitives, this method projects a flat quad and reconstructs the sphere's appearance and occlusion properties in screen space [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D points, each defined by a center position, a base color, and a radius [S1, unofficial].
*   **Outputs:** A 2D image where each point appears as a lit sphere with correct occlusion relative to other spheres [S1, unofficial].

**Data Structures:**
The vertex data is stored in three buffers [S1, unofficial]:
1.  `center_positions_buffer`: `ARRAY_BUFFER`, containing 3 floats (`vec3`) per vertex representing the sphere center $(x, y, z)$ [S1, unofficial].
2.  `color_data_buffer`: `ARRAY_BUFFER`, containing 3 floats (`vec3`) per vertex representing the base color $(r, g, b)$ [S1, unofficial].
3.  `relative_corner_positions_buffer`: `ARRAY_BUFFER`, containing 2 floats (`vec2`) per vertex representing the four corners of the billboard quad $(u, v)$ [S1, unofficial].

**Parameters:**
*   `uSphereRadius`: A uniform float controlling the radius of the rendered spheres [S1, unofficial].
*   `showQuad`: A boolean flag to optionally render the underlying quad or discard edge fragments [S2, unofficial].

**Algorithm Steps:**

1.  **Vertex Shader Processing:**
    For each vertex of the billboard quad:
    a.  Transform the vertex position using the view and projection matrices [S1, unofficial].
    b.  Apply an offset based on the billboard size and the vertex's relative corner position [S1, unofficial].
    c.  Compute `vTexCoord` by normalizing the offset `aOffset` [S1, unofficial].
    d.  Compute `vDepth` as the normalized z-depth of the transformed vertex [S1, unofficial].

2.  **Fragment Shader Processing:**
    For each fragment covered by the billboard:
    a.  Calculate the normalized radial distance from the center:
        $$ \text{normed\_rad} = \|\text{vTexCoord}\| \times 2.0 $$
        [S1, unofficial]
    b.  **Discard Check:** If $\text{normed\_rad} > 1.0$, discard the fragment (set color to black and depth to 1.0) [S1, unofficial].
    c.  **Spherical Contribution:** Calculate the spherical contribution factor:
        $$ \text{sphereContrib} = \text{normed\_rad} $$
        $$ \text{sphereContrib} = \sqrt{\max(0, 1 - \text{sphereContrib}^2)} $$
        [S2, unofficial]
    d.  **Depth Adjustment:** Calculate the normalized depth offset to simulate the sphere's curvature:
        $$ \text{normalized\_depth\_offset} = \sqrt{1.0 - \text{normed\_rad}^2} $$
        [S1, unofficial]
        Compute the normal vector using `vTexCoord` and `normalized_depth_offset` [S1, unofficial]. Use `gl_FragDepth` to set the fragment's depth based on the center depth and this offset, ensuring correct occlusion between overlapping spheres without pre-sorting [S1, unofficial].
    e.  **Lighting:**
        Define a light direction: $\vec{L} = \text{normalize}(-1.0, 1.0, 1.0)$ [S1, unofficial].
        Calculate light intensity:
        $$ \text{lightIntensity} = \text{dot}(\vec{L}, \text{normal}) $$
        [S1, unofficial]
        Output color:
        $$ \text{color} = \text{vColor} \times (0.5 + \text{lightIntensity}) $$
        [S1, unofficial]
    f.  **Quad Display (Optional):** If `showQuad` is true, set color to `vec4(sphereContrib)` and discard fragments if texture coordinates are near edges ($< 0.01$ or $> 0.99$) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(x, y, z): return (x, y, z)
def vec4(x, y, z, w): return (x, y, z, w)
def length(v): return math.sqrt(sum(c*c for c in v))
def normalize(v):
    l = length(v)
    return tuple(c/l for c in v) if l > 0 else v
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def max_val(a, b): return a if a > b else b
def vec4_from_float(f): return (f, f, f, f)

def vertex_shader(a_position, a_offset, a_color, view_matrix, projection_matrix):
    # Transform position using projection and view matrices
    clip_pos = vec4(1.0, 1.0, 1.0, 1.0) # Placeholder for actual matrix multiplication
    # Add offset for billboard size
    view_pos = vec4(a_position[0] + a_offset[0], a_position[1] + a_offset[1], a_position[2], 1.0)
    # Compute vTexCoord by normalizing aOffset
    v_tex_coord = normalize(a_offset)
    # Compute vDepth as normalized z-depth
    v_depth = clip_pos[2] / clip_pos[3]
    return v_tex_coord, v_depth, a_color, a_position

def fragment_shader(v_tex_coord, v_depth, a_color, center_pos, u_sphere_radius, show_quad):
    # Calculate normalized radial distance from center
    normed_rad = length(v_tex_coord) * 2.0
    
    # Discard if outside unit circle
    if normed_rad > 1.0:
        return vec4(0.0, 0.0, 0.0, 0.0), 1.0
    
    # Calculate spherical contribution factor
    sphere_contrib = normed_rad
    sphere_contrib = math.sqrt(max_val(0.0, 1.0 - sphere_contrib * sphere_contrib))
    
    # Calculate depth offset for correct occlusion
    normalized_depth_offset = math.sqrt(1.0 - normed_rad * normed_rad)
    
    # Compute normal vector from vTexCoord and depth offset
    normal = normalize(vec3(v_tex_coord[0], v_tex_coord[1], normalized_depth_offset))
    
    # Lighting
    light_dir = normalize(vec3(-1.0, 1.0, 1.0))
    light_intensity = dot(light_dir, normal)
    out_color = tuple(c * (0.5 + light_intensity) for c in a_color)
    
    # Adjust depth per fragment for correct occlusion without pre-sorting
    frag_depth = v_depth - normalized_depth_offset
    
    # Optional quad display logic
    if show_quad:
        out_color = vec4_from_float(sphere_contrib)
        if v_tex_coord[0] < 0.01 or v_tex_coord[0] > 0.99 or v_tex_coord[1] < 0.01 or v_tex_coord[1] > 0.99:
            return out_color, frag_depth
        return out_color, frag_depth
        
    return out_color, frag_depth
```

**Pitfalls:**
*   Depth sorting: The method relies on `gl_FragDepth` to adjust depth per fragment, which allows correct occlusion between overlapping spheres without requiring pre-sorting [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** Not given in the sources. [G]
*   **Strengths:** Correct occlusion between overlapping spheres without pre-sorting via per-fragment depth adjustment [S1, unofficial].
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
Billboard Sphere Projection is an unofficial technique documented in GitHub repositories for volumetric display and cloud rendering [S1, unofficial][S2, unofficial]. It is used for efficient visualization of 3D points as volumetric entities without the overhead of ray tracing [S1, unofficial][S2, unofficial]. The method leverages standard OpenGL fragment shader capabilities to simulate 3D shape and depth [S1, unofficial][S2, unofficial].

## Sources
[S1] JeremyIV/volumetric-display, https://github.com/JeremyIV/volumetric-display, fetched 2026-10-26 (unofficial)
[S2] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
