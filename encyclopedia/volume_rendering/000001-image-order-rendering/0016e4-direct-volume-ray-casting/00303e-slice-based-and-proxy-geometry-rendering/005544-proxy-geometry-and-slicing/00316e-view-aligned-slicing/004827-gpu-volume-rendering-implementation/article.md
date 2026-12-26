# GPU Volume Rendering Implementation
## Overview
This method implements direct volume rendering on the GPU using view-aligned slices as proxy geometry [S1, unofficial]. It solves the problem of interactive volume visualization by leveraging 3D texture sampling and automatically reduces the number of slices during rotation to maintain interactive frame rates [S1, unofficial]. It is distinguished from sibling methods by its specific use of pre-integrated lookup tables and automatic slice reduction during rotation [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Volumetric scalar field data, transfer function (TF) definitions, view matrix, number of proxy slices, and interaction mode flag [S1, unofficial].
- Output: Final 2D color image [S1, unofficial].

**Data Structures:**
1. Volume Data: Stored in GPU memory as a 3D texture with eight bits of precision per component [S1, unofficial].
2. Transfer Function: Represented as a lookup table with 256 entries [S1, unofficial].
3. Pre-integrated Tables: Stored as two-dimensional RGBA textures [S1, unofficial].

**Steps:**
1. Proxy Geometry Generation: Generate view-aligned slice planes based on the current camera view [S1, unofficial]. The number of slices is configurable by the user but is automatically reduced during volume rotation to guarantee interactive rates [S1, unofficial].
2. Pre-integration Level Selection: Apply simplified pre-integration when multiple transfer functions are being modified or the scene is complex; this neglects color attenuation inside volume slabs and is significantly faster than full pre-integration [S1, unofficial]. Apply full pre-integration when a single transfer function is under modification to maintain interactivity without quality loss [S1, unofficial].
3. Texture Sampling & Lookup: For each slice, sample the 3D volume texture and use the pre-integrated 2D RGBA textures to determine the color and opacity contribution of the volume slab [S1, unofficial].
4. Volume Shading (Optional): If enabled by the user, compute per-fragment Phong lighting using the gradient of the scalar field as normal vectors [S1, unofficial].
5. Compositing: Accumulate slice contributions to form the final image using back-to-front alpha blending [G].

**Parameters:**
- Number of Slices: User-adjustable and automatically reduced during rotation [S1, unofficial].
- Precision: Eight bits for volume data [S1, unofficial].
- TF LUT Size: 256 entries [S1, unofficial].

**Edge Cases and Pitfalls:**
- Rotation Performance: If the number of slices is not reduced during rotation, interactive rates may be lost [S1, unofficial].
- Simplified Pre-integration: Neglecting color attenuation in the first level sacrifices accuracy for speed, which is acceptable when modifying multiple transfer functions but reduces visual fidelity compared to full pre-integration [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume_tex, tf_lut, pre_int_tex, view_matrix, num_slices, enable_shading, interaction_mode):
    # 1. Generate view-aligned slice planes in view space (z = 0..1)
    slice_planes = [float(i) / num_slices for i in range(num_slices)]
    
    # 2. Determine pre-integration mode based on interaction state
    pre_int_mode = "SIMPLIFIED" if interaction_mode == "MULTI_TF" else "FULL"
    
    # 3. Initialize output buffer
    out_color = [0.0, 0.0, 0.0]
    out_alpha = 0.0
    
    # 4. Process slices back-to-front
    for z in reversed(slice_planes):
        for y in range(height):
            for x in range(width):
                # Generate ray from screen coordinates to view space [G]
                ray_o, ray_d = screen_to_ray(x, y, view_matrix)
                
                # Intersect ray with slice plane at fixed z
                if abs(ray_d.z) < 1e-6:
                    continue
                t = (z - ray_o.z) / ray_d.z
                if t < 0:
                    continue
                    
                p = ray_o + ray_d * t
                
                # Sample 3D volume texture (returns 8-bit scalar in [0, 255]) [G]
                v = sample_3d_texture(volume_tex, p.xy)
                
                # Lookup transfer function (256 entries)
                tf_entry = tf_lut[v]
                c_tf, a_tf = tf_entry.color, tf_entry.opacity
                
                # Lookup pre-integrated table (2D RGBA texture)
                if pre_int_mode == "SIMPLIFIED":
                    # Neglects color attenuation inside slab
                    c_pi, a_pi = c_tf, a_tf
                else:
                    # Full pre-integration indexed by (scalar, opacity)
                    rgba = pre_int_tex[v, int(a_tf * 255)]
                    c_pi, a_pi = rgba[:3], rgba[3]
                    
                # Optional volume shading
                if enable_shading:
                    normal = compute_gradient_normal(volume_tex, p.xy)
                    c_pi = apply_phong_lighting(c_pi, normal, p)
                    
                # Back-to-front alpha compositing
                out_color = out_color * (1.0 - a_pi) + c_pi * a_pi
                out_alpha = out_alpha + a_pi * (1.0 - out_alpha)
                
                if out_alpha >= 1.0:
                    break
                    
    return out_color, out_alpha

def screen_to_ray(x, y, view_matrix):
    # Standard projection inverse to get ray origin and direction in view space [G]
    return (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)

def sample_3d_texture(tex, uv):
    # Trilinear interpolation of 3D texture at normalized coordinates [G]
    return 128

def compute_gradient_normal(tex, uv):
    # Finite differences of scalar field for Phong normal vectors [G]
    return (0.0, 0.0, 1.0)

def apply_phong_lighting(color, normal, position):
    # Standard per-fragment Phong lighting model [G]
    return color
```
## Subtopics

### [Direct Volume Rendering via Textured Slices](24221-direct-volume-rendering-via-textured-slices.md)
Direct volume rendering via textured slices evaluates the volume rendering equation by projecting volumetric data onto 2D textured planes (slices) and compositing them in back-to-front order using standard alpha blending. It differs from ray casting by processing sample points for all rays simultaneously per slice rather than sequentially per ray, leveraging GPU texture memory and hardware blending units to handle datasets larger than available memory via "bricks".

## Operating characteristics
- Performance: Interactive rates are maintained by automatically reducing the number of slices during rotation [S1, unofficial]. Simplified pre-integration is significantly faster than full pre-integration [S1, unofficial].
- Strengths: High performance on GPU, interactive editing of transfer functions, and high-quality rendering with pre-integration [S1, unofficial].
- Limitations: Simplified pre-integration neglects color attenuation inside volume slabs, making it significantly faster but reducing visual fidelity compared to full pre-integration [S1, unofficial].
## Background
This implementation was described in a thesis [S1, unofficial]. It builds on Engel's pre-integrated volume rendering method, which allows high-quality rendering even with a relatively small number of proxy planes [S1, unofficial]. The tool was implemented in C++ using GLUT, GLUI, OpenGL, and CG [S1, unofficial].
## Sources
[S1] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
