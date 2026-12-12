# GPU Volume Rendering Implementation
## Overview
This method implements direct volume rendering on the GPU using view-aligned slices as proxy geometry [S1, unofficial]. It solves the problem of interactive volume visualization by leveraging 3D texture sampling and hardware blending, differing from ray casting by processing sample points for all rays simultaneously per slice rather than sequentially per ray [S1, unofficial]. It is distinguished from sibling methods by its specific use of pre-integrated lookup tables and automatic slice reduction during rotation to maintain interactive frame rates [S1, unofficial].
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
5. Compositing: Composite the slice contributions in back-to-front order using standard alpha blending [S1, unofficial].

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
def render_volume(volume_texture_3d, tf_lut, pre_integrated_tables, view_matrix, num_slices, enable_shading, interaction_mode):
    # 1. Generate view-aligned slices based on camera view
    slices = generate_view_aligned_slices(view_matrix, num_slices)
    
    # 2. Determine pre-integration level based on interaction state
    pre_int_mode = "SIMPLIFIED" if interaction_mode == "MULTI_TF" else "FULL"
    
    # 3. Initialize framebuffer
    framebuffer = [0.0, 0.0, 0.0, 0.0]
    
    # 4. Process slices back-to-front
    for slice in slices:
        # Sample volume and lookup pre-integrated values
        color, opacity = sample_slice_and_lookup(
            volume_texture_3d, 
            tf_lut, 
            pre_integrated_tables, 
            slice, 
            pre_int_mode
        )
        
        # 5. Apply volume shading if enabled
        if enable_shading:
            normal = compute_gradient_normal(volume_texture_3d, slice)
            color = apply_phong_lighting(color, normal, slice.position)
            
        # 6. Composite into framebuffer
        framebuffer = alpha_blend(framebuffer, color, opacity)
        
    return framebuffer

def generate_view_aligned_slices(view_matrix, num_slices):
    # Returns slice planes aligned to the view direction; exact math depends on camera projection
    return [{"position": (0.0, 0.0, float(i) / num_slices), "normal": (0.0, 0.0, 1.0)} for i in range(num_slices)]

def sample_slice_and_lookup(vol_tex, tf_lut, pre_int_tex, slice, mode):
    # Intersect ray with slice plane to get UV coordinates
    uv = (0.5, 0.5)
    
    # Sample 3D volume texture
    density = vol_tex[uv]
    
    # Map density to color/opacity using TF LUT
    tf_entry = tf_lut[density]
    
    if mode == "SIMPLIFIED":
        # Simplified pre-integration: neglect color attenuation inside slabs
        color = tf_entry["color"]
        opacity = tf_entry["opacity"]
    else:
        # Full pre-integration: use 2D RGBA texture encoding slab integral
        rgba = pre_int_tex[density, tf_entry["opacity"]]
        color = rgba[:3]
        opacity = rgba[3]
        
    return color, opacity

def compute_gradient_normal(vol_tex, slice):
    # Compute gradient of scalar field at slice position for normal vectors
    return (0.0, 0.0, 1.0)

def apply_phong_lighting(color, normal, position):
    # Apply per-fragment Phong lighting model
    return color

def alpha_blend(back, front_color, front_opacity):
    # Standard alpha blending
    return [back[i] * (1.0 - front_opacity) + front_color[i] * front_opacity for i in range(4)]
```
## Subtopics

### [Direct Volume Rendering via Textured Slices](24221-direct-volume-rendering-via-textured-slices.md)
Direct volume rendering via textured slices evaluates the volume rendering equation by projecting volumetric data onto 2D textured planes (slices) and compositing them in back-to-front order using standard alpha blending. It differs from ray casting by processing sample points for all rays simultaneously per slice rather than sequentially per ray, leveraging GPU texture memory and hardware blending units to handle datasets larger than available memory via "bricks".

## Operating characteristics
- Performance: Interactive rates are maintained by automatically reducing the number of slices during rotation [S1, unofficial]. Simplified pre-integration is significantly faster than full pre-integration [S1, unofficial].
- Strengths: High performance on GPU, interactive editing of transfer functions, and high-quality rendering with pre-integration [S1, unofficial].
- Limitations: Eight-bit precision limits dynamic range, and simplified pre-integration sacrifices accuracy for speed [S1, unofficial].
## Background
This implementation was described in a thesis [S1, unofficial]. It builds on Engel's pre-integrated volume rendering method, which allows high-quality rendering even with a relatively small number of proxy planes [S1, unofficial]. The tool was implemented in C++ using GLUT, GLUI, OpenGL, and CG [S1, unofficial].
## Sources
[S1] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
