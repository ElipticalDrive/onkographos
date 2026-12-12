# View-Aligned Slicing

Also called: 3D-Texture Based Slicing, View-Aligned 3D Texture Slicing, View-Aligned Proxy Geometry Sampling, View-Aligned Slice Rendering

## Overview
View-aligned slicing is a direct volume rendering technique that decomposes a 3D volume into a series of 2D proxy geometry primitives (typically quads or triangles) aligned with the view direction [S2, S3, S4, unofficial]. It solves the problem of efficient GPU-based volume rendering by avoiding per-ray intersection calculations, instead relying on fixed texture coordinates assigned to slice vertices to sample a 3D texture [S1, unofficial]. It is distinguished from its siblings [Texture-Based Volume Rendering](4707-texture-based-volume-rendering.md) and [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by its explicit generation of view-aligned geometry per frame, which ensures consistent sampling distances relative to the camera, unlike object-aligned methods that suffer from inconsistent sampling and stack swapping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volume data (voxel grid), camera position (eye), model-view matrix, resolution (sample rate), and transfer function [S2, S3, S4, unofficial].
*   **Outputs:** A 2D image with accumulated color and alpha via back-to-front blending [S1, unofficial].

**Data Structures:**
*   **Volume Texture (`tex3D`):** 3D texture bound to `GL_TEXTURE0` [S3, unofficial]. Format: `GL_RGBA32F`. Dimensions: `rawinf->res.x`, `rawinf->res.y`, `rawinf->res.z`. Wrap mode: `GL_CLAMP_TO_BORDER` (to avoid artifacts from texture coordinate transformation) [S4, unofficial]. Filter: `GL_NEAREST` [S3, unofficial].
*   **Transfer Function (`tex1D`):** 1D texture bound to `GL_TEXTURE1` [S3, unofficial]. Format: `GL_RGBA32F`. Size: 256. Wrap mode: `GL_CLAMP`. Filter: `GL_LINEAR` [S3, unofficial].
*   **Vertex Buffer (`a_position`):** A `Float32Array` containing flat vertex coordinates `[x, y, z]` for all slices concatenated together [S2, unofficial].
*   **Offset Array (`offsets_length`):** An array of tuples `[offset, length]` where `offset` is the byte offset in the vertex buffer and `length` is the number of vertices in that slice [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Load 3D volume data into `tex3D` [S4, unofficial].
    *   Load transfer function into `tex1D` [S3, unofficial].
    *   Define volume bounds: $x_{bound} = \text{inf} \to \text{res}.x$, $y_{bound} = \text{inf} \to \text{res}.y$, $z_{bound} = \text{inf} \to \text{res}.z$ [S3, unofficial].
    *   Define the 8 corners of the volume bounding box in local coordinates: `corner[8][3]` with values $\{-x_{bound}/2, -y_{bound}/2, -z_{bound}/2\}$ to $\{x_{bound}/2, y_{bound}/2, z_{bound}/2\}$ [S3, unofficial].
    *   Calculate distance $d$ from eye to origin along view normal: $d = \text{mtx}[2] \cdot \text{eyePos}[0] + \text{mtx}[6] \cdot \text{eyePos}[1] + \text{mtx}[10] \cdot \text{eyePos}[2]$ [S3, unofficial].
    *   Find `furthest` and `nearest` intersection distances by iterating over 8 corners: $\text{distance} = |-\text{mtx}[2] \cdot \text{corner}[i][0] - \text{mtx}[6] \cdot \text{corner}[i][1] - \text{mtx}[10] \cdot \text{corner}[i][2] + d|$ [S3, unofficial].
    *   Calculate step size: $\delta D = (\text{furthest} - \text{nearest}) / \text{sampleRate}$ [S3, unofficial].
    *   Calculate billboard size: $\text{size} = 2 \cdot \sqrt{\text{inf} \to \text{res}.x^2 + \text{inf} \to \text{res}.y^2 + \text{inf} \to \text{res}.z^2}$ [S3, unofficial].

2.  **Geometry Generation (per frame):**
    *   Intersect slicing planes with the volume bounding box [S1, unofficial].
    *   Sort the resulting vertices in counter-clockwise order [S1, unofficial].
    *   Construct a polygon primitive from the centroid as a triangle fan [S1, unofficial].
    *   Loop from $i = \text{furthest}$ down to $\text{nearest}$ with step $\delta D$:
        *   Calculate billboard center: $\text{billboardCenter}[x] = \text{eyePos}[x] + i \cdot (-\text{mtx}[3 \cdot x])$ for $x=0,1,2$ (using `mtx[2]`, `mtx[6]`, `mtx[10]` per source matrix layout) [S3, unofficial].
        *   Call `DrawBillboard` with center, matrix, size, resolution, and ratio [S3, unofficial].
    *   *Alternative Implementation Note:* Some implementations generate `this.numberOfSlices * 2` slices during initialization and `this.numberOfSlices` during the draw pass, using a `generateViewAlignedSlices` function that takes slice count, `lookAtMatrix`, and `translationMatrix` to obtain vertex data and offset/length pairs [S2, unofficial].

3.  **Rendering:**
    *   Enable blending: `glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);` [S3, unofficial].
    *   Disable culling to handle potential back-facing slices: `glDisable(GL_CULL_FACE);` [S2, unofficial].
    *   Bind the vertex buffer and enable the vertex attribute array for `a_position` [S2, unofficial].
    *   Iterate through the `offsets` array, where each element is `[offset, length]`:
        *   Set the vertex pointer for each slice with size 3, type `gl.FLOAT`, normalized false, stride 0, and offset calculated as `offset * 4` (for Float32 byte alignment) [S2, unofficial].
        *   Draw each slice individually using `gl.drawArrays` with `gl.TRIANGLES` [S2, unofficial].
    *   Re-enable culling: `glEnable(GL_CULL_FACE);` [S2, unofficial].
    *   Read the results from the frame buffer [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard OpenGL constants for reference
SRC_ALPHA = 1
ONE_MINUS_SRC_ALPHA = 771
TEXTURE_3D = 35866
TEXTURE_1D = 3553
ARRAY_BUFFER = 34962
FLOAT = 5126
TRIANGLES = 4

def enable_blending():
    pass # glEnable(GL_BLEND)

def set_blend_func(src, dst):
    pass # glBlendFunc(src, dst)

def disable_culling():
    pass # glDisable(GL_CULL_FACE)

def enable_culling():
    pass # glEnable(GL_CULL_FACE)

def bind_texture(unit, target, texture_id):
    pass # glActiveTexture(unit); glBindTexture(target, texture_id)

def bind_buffer(target, buffer_id):
    pass # glBindBuffer(target, buffer_id)

def enable_vertex_attrib(loc):
    pass # glEnableVertexAttribArray(loc)

def disable_vertex_attrib(loc):
    pass # glDisableVertexAttribArray(loc)

def set_vertex_attrib(loc, size, type, normalized, stride, offset):
    pass # glVertexAttribPointer(loc, size, type, normalized, stride, offset)

def draw_arrays(primitive_type, start, count):
    pass # glDrawArrays(primitive_type, start, count)

def generate_slice_geometry(centroid, size):
    """Generates a triangle fan for a slice centered at centroid with given size.
    Implements the triangle fan construction and index wrapping rule [S1, S2, unofficial]."""
    vertices = [centroid[0], centroid[1], centroid[2]]
    half_size = size / 2.0
    corners = [
        [centroid[0] - half_size, centroid[1] - half_size, centroid[2]],
        [centroid[0] + half_size, centroid[1] - half_size, centroid[2]],
        [centroid[0] + half_size, centroid[1] + half_size, centroid[2]],
        [centroid[0] - half_size, centroid[1] + half_size, centroid[2]]
    ]
    for corner in corners:
        vertices.extend(corner)
    return vertices

def view_aligned_slicing(eye_pos, mtx, sample_rate, volume_res, volume_corners):
    """
    Generates view-aligned slices and prepares them for rendering.
    mtx: 4x4 model-view matrix flattened to a list. Indices 2, 6, 10 correspond to the view direction components.
    """
    # 1. Calculate Intersection Bounds
    d = mtx[2] * eye_pos[0] + mtx[6] * eye_pos[1] + mtx[10] * eye_pos[2]
    
    furthest = -float('inf')
    nearest = float('inf')
    
    for corner in volume_corners:
        distance = abs(-mtx[2] * corner[0] - mtx[6] * corner[1] - mtx[10] * corner[2] + d)
        if distance > furthest:
            furthest = distance
        if distance < nearest:
            nearest = distance
            
    delta_d = (furthest - nearest) / sample_rate
    size = 2 * math.sqrt(volume_res[0]**2 + volume_res[1]**2 + volume_res[2]**2)
    
    # 2. Generate Geometry
    vertices = []
    offsets = []
    current_offset = 0
    
    i = furthest
    while i >= nearest:
        # Calculate billboard center using source formula
        billboard_center = [
            eye_pos[0] + i * (-mtx[2]),
            eye_pos[1] + i * (-mtx[6]),
            eye_pos[2] + i * (-mtx[10])
        ]
        
        slice_vertices = generate_slice_geometry(billboard_center, size)
        
        num_vertices = len(slice_vertices) // 3
        vertices.extend(slice_vertices)
        offsets.append((current_offset, num_vertices))
        current_offset += num_vertices
        
        i -= delta_d
        
    return vertices, offsets

def render_view_aligned_slices(vertices, offsets, program, tex3d, tex1d):
    """
    Renders the generated view-aligned slices using explicit state operations.
    """
    # 1. Setup Blending
    enable_blending()
    set_blend_func(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
    disable_culling()
    
    # 2. Bind Textures
    bind_texture(0, TEXTURE_3D, tex3d)
    bind_texture(1, TEXTURE_1D, tex1d)
    
    # 3. Bind and Draw Geometry
    vertex_buffer = list(vertices) # Simulates buffer creation
    bind_buffer(ARRAY_BUFFER, vertex_buffer)
    
    loc = 0 # Simulates get_attrib_location(program, "a_position")
    enable_vertex_attrib(loc)
    
    for offset, length in offsets:
        set_vertex_attrib(loc, 3, FLOAT, False, 0, offset * 4)
        draw_arrays(TRIANGLES, 0, length)
        
    disable_vertex_attrib(loc)
    enable_culling()
```

**Parameters:**
*   `numberOfSlices`: The base number of slices used for rendering. Initialization may generate double this amount, while the draw pass uses the base amount [S2, S4, unofficial].
*   `sampleRate`: The number of slices to divide the volume into, determining the sampling rate [S4, unofficial].
*   `nearClip`: Near plane of the orthographic projection, default 200.0 [S3, unofficial].
*   `farClip`: Far plane of the orthographic projection, default 600.0 [S3, unofficial].
*   `viewBound`: Half-width of the orthographic projection box, default 50, adjustable by keys 'z' (multiply by 0.9) and 'x' (multiply by 10/9) [S3, unofficial].
*   `boundary`: Integer flag passed to shader, default 0, toggled by keys '1' (0) and '2' (1) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Texture Coordinate Artifacts:** The 3D texture must use `GL_CLAMP_TO_BORDER` clamping mode to avoid artifacts due to transformation of texture coordinates [S4, unofficial].
*   **Index Wrapping:** When constructing triangles from slice vertices, the index for the third vertex wraps around to index 1 if `k + 1` exceeds the array length to ensure closed polygons [S2, unofficial].
*   **View Alignment:** The line or plane must be view-aligned to ensure samples can be read from the frame buffer [S5].
*   **Geometry Regeneration:** Unlike standard ray casting which samples the volume texture directly, this method decomposes the volume into explicit geometry (triangles) that are rasterized, requiring regeneration of geometry when the view changes [S2, unofficial].

## Subtopics

### [Object-Aligned Slicing](6531-object-aligned-slicing.md)
Object-Aligned Slicing is a proxy geometry method for direct volume rendering that renders 3D voxel data by projecting pre-defined planar slices aligned with the world axes. It solves the problem of efficient GPU-based volume rendering by avoiding per-ray intersection calculations, instead relying on fixed texture coordinates assigned to slice vertices. It is distinguished from its parent [View-Aligned Slicing](6530-view-aligned-slicing.md) by its simplicity and speed, but suffers from higher memory consumption and visual artifacts due to inconsistent sampling distances and stack swapping.

### [VoxelBlur Depth-of-Field Volume Rendering](10657-voxelblur-depth-of-field-volume-rendering.md)
VoxelBlur is an interactive direct volume rendering method that provides a depth-of-field effect by selectively blurring voxels based on their distance from a predefined focus plane, simulating real-world camera lens systems. It extends the view-aligned slicing technique by splitting the rendering pipeline into front-to-back and back-to-front passes, each maintaining an intermediate buffer where blur is applied during compositing. Unlike standard back-to-front blending which relies on native GPU blending, VoxelBlur uses custom shader-based blending to enable the blur effect, allowing users to enhance depth perception and separate focus from context.

### [GPU Volume Rendering Implementation](12188-gpu-volume-rendering-implementation.md)
This method implements direct volume rendering on the GPU using view-aligned slices as proxy geometry. It solves the problem of interactive volume visualization by leveraging 3D texture sampling and hardware blending, differing from ray casting by processing sample points for all rays simultaneously per slice rather than sequentially per ray. It is distinguished from sibling methods by its specific use of pre-integrated lookup tables and automatic slice reduction during rotation to maintain interactive frame rates.

### Arbitrary Slicing
Arbitrary Slicing uses a plane as proxy geometry to sample arbitrary planes for removing depth complexity and exploring volumes [S5]. The strategy involves view-aligning the slicing plane and rendering it to the back buffer, then displaying the result either in a separate viewport or as a textured polygon in object space [S5]. To ensure samples can be read from the frame buffer, the line or plane must be view-aligned [S5].

### Ray-to-Gravity-Center (R-GC) Volume Slicing
R-GC is a volume slicing strategy where parallel cutting planes are oriented perpendicular to the straight line connecting the point of reflection to the gravity center of the volume domain, used to generate Layered Polygonal Area Lights (LPALs) [S6]. Compared to Ray-of-Regular-Reflection (R-RR) slicing, R-GC ensures LPALs face properly to the point of reflection regardless of the regular reflection direction, whereas R-RR fails to capture the upper part of reflected appearance when the R-RR is apart from the volume [S6].

### View-Aligned Slicing via LookAt Rotation
This technique aligns a group of volume slices as a single object to face the camera by rotating the parent group to look at the camera position [S7, unofficial]. It involves grouping all slice meshes into a single parent Object3D (e.g., named 'volume') and calling the `lookAt` method on the parent group, passing the camera's position, to rotate the entire group so the slices face the camera [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Scales with the number of slices and resolution. Higher sample rates improve quality but increase rendering time and memory usage [S4, unofficial].
*   **Strengths:** Consistent sampling distance relative to the camera, avoiding artifacts associated with object-aligned slicing [S1, unofficial]. Efficient use of GPU hardware for rasterization and blending [S1, unofficial].
*   **Limitations:** Requires geometry regeneration on view change, which can be slower than texture-based methods for static views [S2, unofficial]. More memory efficient than object-aligned methods, as it avoids storing fixed large slice stacks and only generates necessary geometry per frame [S1, unofficial].
*   **When to Use:** Interactive volume visualization where view changes are frequent and consistent sampling is critical [S1, unofficial].
*   **When Not to Use:** Static volume visualization where texture-based methods might be more efficient, or when memory is severely constrained [S1, unofficial].

## Background
View-aligned slicing originated as a method to leverage GPU rasterization hardware for volume rendering, avoiding the complexity of ray casting on the GPU [S1, unofficial]. It is commonly used in scientific visualization and medical imaging for interactive exploration of 3D datasets [S3, unofficial]. The technique is a variant of proxy geometry rendering, where the volume is approximated by a set of 2D primitives [S5].

## Sources
[S1] GPU volume rendering, http://www.slideserve.com/hilliard/volume-rendering-using-graphics-hardware, fetched 2026-10-26 (unofficial)
[S2] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S3] extrovert7986/Scientific-visualization-Slicing-volume-rendering, https://github.com/extrovert7986/Scientific-visualization-Slicing-volume-rendering, fetched 2026-10-26 (unofficial)
[S4] abhishektrip/SliceBasedVolumeRendering, https://github.com/abhishektrip/SliceBasedVolumeRendering, fetched 2026-10-27 (unofficial)
[S5] Integrating Dynamic Deformations into Interactive Volume Visualization, https://doi.org/10.2312/vissym.eurovis06.219-226, fetched 2026-10-31
[S6] Real‐time Indirect Illumination of Emissive Inhomogeneous Volumes using Layered Polygonal Area Lights, https://doi.org/10.1111/cgf.13851, fetched 2026-10-26
[S7] THREE.js - How to view-align slices in volume rendering?, https://stackoverflow.com/questions/14232298/three-js-how-to-view-align-slices-in-volume-rendering, fetched 2026-10-26 (unofficial)
