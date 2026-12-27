# 2D Texture-Based Volume Rendering

Also called: 2D Texture Mapping (Multi-View Slicing), 2D Texture Slicing, 2D Texture Volume Rendering, Multi-View Slicing, VR Basado en Texturas 2D, Volume Rendering with Texture Slicing

## Overview
2D Texture-Based Volume Rendering is an image-order direct volume rendering (DVR) method that decomposes a 3D scalar field into a stack of 2D texture slices aligned with the object's coordinate axes (X, Y, or Z) [S1, S5, S7, unofficial]. It solves the problem of rendering volumetric data on hardware lacking native 3D texture support by projecting these object-aligned slices onto the image plane and compositing them back-to-front using alpha blending [S6, unofficial][S20]. Unlike 3D texture mapping, which uses view-aligned slices and trilinear interpolation, this method relies on bilinear interpolation within fixed object-aligned planes, trading mathematical accuracy for compatibility with older graphics hardware and reduced memory footprint per frame [S7, S8, unofficial]. It is distinguished from its sibling [Palette Texture Volume Rendering](6502-palette-texture-volume-rendering.md) by storing optical properties directly in the texture RGBA channels rather than using a palette index [S8, unofficial], and from [Cabral Texture Mapping](7257-cabral-texture-mapping.md) by using object-aligned slices instead of view-aligned sheared slices [S8, unofficial][S20].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset of dimensions $X \times Y \times Z$ [S1, S7, unofficial].
*   **Output:** A 2D image buffer (framebuffer) containing the composited volume [S1, S7, unofficial].

**Data Structures:**
The method requires three stacks of 2D textures, one for each major axis [S5, unofficial][S25].
*   **Texture Stack X:** Contains $X$ textures, each of size $Y \times Z$. Texture $i$ stores the slice at $x=i$ [S16, unofficial][S25].
*   **Texture Stack Y:** Contains $Y$ textures, each of size $X \times Z$. Texture $j$ stores the slice at $y=j$ [S16, unofficial][S25].
*   **Texture Stack Z:** Contains $Z$ textures, each of size $X \times Y$. Texture $k$ stores the slice at $z=k$ [S16, unofficial][S25].
*   **Texel Format:** Each 2D texture uses an internal RGBA format. The RGB components store the emission coefficient $I_{emit}$, and the Alpha component stores the inverse absorption coefficient $(1 - \vartheta_k)$ [S8, unofficial].
*   **Proxy Geometry:** For each slice, a polygon (typically a quad or triangle fan) is generated representing the intersection of the slicing plane with the volume's bounding box [S5, S14, unofficial].

**Parameters:**
*   **Slicing Axis:** One of X, Y, or Z, selected dynamically per frame [S13, unofficial][S30].
*   **Number of Slices ($N$):** Typically matches the texel dimensions of the volume data cube (e.g., $N=Z$ for Z-aligned slices) [S21, S22].
*   **Opacity Correction:** An optional flag to scale slice alpha based on the Euclidean distance between slices along the viewing ray to prevent brightness artifacts [S5, S11, unofficial]. Default is OFF [S11, unofficial].

**Steps:**

1.  **Preprocessing (Offline/Init):**
    *   Decompose the 3D volume into three sets of 2D textures, one set perpendicular to each major axis [S20, S23].
    *   For each voxel $(x,y,z)$ with scalar value $v$, compute the emission $I_{emit}$ and absorption $\vartheta$ using a transfer function. Store $I_{emit}$ in RGB and $(1-\vartheta)$ in Alpha of the corresponding 2D texture [S8, unofficial].
    *   Generate proxy geometry for all slices. Vertices are computed by intersecting the slicing planes with the volume bounding box [S5, S14, unofficial].

2.  **View Selection (Per Frame):**
    *   Extract the rotation from the current ModelView matrix [S8, unofficial].
    *   Transform the initial viewing direction vector $\vec{v}_{view} = \{0.0, 0.0, -1.0\}$ by the rotation matrix [S8, unofficial].
    *   Find the component with the maximum absolute value in $\vec{v}_{view}$ [S8, unofficial].
    *   Select the texture stack whose normal is most parallel to the viewing direction (i.e., the stack perpendicular to the dominant axis). If the dominant component is X, select Stack X; if Y, Stack Y; if Z, Stack Z [S8, unofficial][S15][S22].
    *   Determine rendering order: If the camera moves in the positive direction of the selected axis, render slices from back to front (highest index to lowest); otherwise, reverse [S16, unofficial].

3.  **Rendering Loop:**
    *   Disable depth testing to allow correct blending of back-to-front planes [S31, unofficial].
    *   Enable blending with `GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA` [S8, unofficial].
    *   For each slice $i$ in the selected stack (in back-to-front order):
        *   Bind the 2D texture corresponding to slice $i$ [S16, unofficial].
        *   Apply the current ModelView matrix to position the proxy geometry. The geometry represents the slice plane [S8, unofficial].
        *   If **Opacity Correction** is enabled, scale the slice alpha to account for variable spacing along the viewing ray, shifting the visual effect from density-based to sharpness-based [S5, S11, unofficial].
        *   Rasterize the proxy geometry. The graphics hardware performs bilinear interpolation on the 2D texture [S8, unofficial].
        *   The fragment shader/compositing stage blends the sampled color $C_{src}$ and alpha $A_{src}$ into the destination:
            $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
            $$ A_{dest} = A_{src} + A_{dest} \cdot (1 - A_{src}) $$
            (Note: Standard OpenGL alpha blending updates color and alpha simultaneously [S8, unofficial]).

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
SRC_ALPHA = 1
ONE_MINUS_SRC_ALPHA = 2

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

def extract_rotation(matrix):
    # Returns the upper-left 3x3 rotation submatrix
    return [row[:3] for row in matrix[:3]]

def mat_vec_multiply(mat, vec):
    # Standard 3x3 matrix-vector multiplication
    return Vec3(
        mat[0][0]*vec.x + mat[0][1]*vec.y + mat[0][2]*vec.z,
        mat[1][0]*vec.x + mat[1][1]*vec.y + mat[1][2]*vec.z,
        mat[2][0]*vec.x + mat[2][1]*vec.y + mat[2][2]*vec.z
    )

def compute_slice_geometry(axis, index, volume_dims):
    # [G] Computes the 4 vertices of the quad where the slicing plane intersects the volume bounds
    return [(0,0), (1,0), (1,1), (0,1)] # Simplified UV/vertex representation

def gl_disable_depth_test():
    pass # Disables depth buffer writes and comparisons

def gl_enable_blending(src_factor, dst_factor):
    pass # Configures the fragment shader's alpha blending equation

def gl_bind_texture(tex):
    pass # Binds a 2D texture to the active texture unit

def gl_draw_geometry(geometry):
    pass # Rasterizes the proxy polygon, triggering bilinear interpolation

def render_2d_texture_volume(volume_dims, textures, modelview_matrix, opacity_correction=False):
    # volume_dims: tuple (X, Y, Z)
    # textures: dict {'X': [tex0, ...], 'Y': [...], 'Z': [...]}
    
    # 1. Select Axis
    rotation = extract_rotation(modelview_matrix)
    view_dir = Vec3(0.0, 0.0, -1.0)
    transformed_dir = mat_vec_multiply(rotation, view_dir)
    
    abs_x, abs_y, abs_z = abs(transformed_dir.x), abs(transformed_dir.y), abs(transformed_dir.z)
    
    if abs_x >= abs_y and abs_x >= abs_z:
        axis = 'X'
        step = 1 if transformed_dir.x > 0 else -1
        start = 0 if transformed_dir.x > 0 else volume_dims[0] - 1
        end = volume_dims[0] if transformed_dir.x > 0 else -1
    elif abs_y >= abs_x and abs_y >= abs_z:
        axis = 'Y'
        step = 1 if transformed_dir.y > 0 else -1
        start = 0 if transformed_dir.y > 0 else volume_dims[1] - 1
        end = volume_dims[1] if transformed_dir.y > 0 else -1
    else:
        axis = 'Z'
        step = 1 if transformed_dir.z > 0 else -1
        start = 0 if transformed_dir.z > 0 else volume_dims[2] - 1
        end = volume_dims[2] if transformed_dir.z > 0 else -1
        
    # 2. Render
    gl_disable_depth_test()
    gl_enable_blending(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
    
    slices = textures[axis]
    for i in range(start, end, step):
        gl_bind_texture(slices[i])
        geometry = compute_slice_geometry(axis, i, volume_dims)
        gl_draw_geometry(geometry)
```

**Edge Cases and Pitfalls:**
*   **Stack Switching:** When the viewing direction crosses the ±45° threshold relative to the slice normals, the method switches stacks. This causes sudden jumps in image quality and sampling position artifacts [S1, S5, S8, unofficial].
*   **Bilinear Interpolation:** The method uses bilinear interpolation, which ignores the third dimension. This leads to severe artifacts, especially when zooming in, as it fails to capture variations between slices [S7, S24, unofficial].
*   **Edge-on Slices:** If the view is close to 45° from the slice normal, the viewer sees through the slice edges, causing holes or artifacts [S5, unofficial][S20].
*   **Memory Usage:** Requires storing three full copies of the volume data in texture memory (or main memory if uploading per frame), which limits the maximum volume size [S8, unofficial][S25].

## Subtopics

### [Novel Sampling Scheme for Slice Based Volume Rendering](953-novel-sampling-scheme-for-slice-based-volume-rendering.md)
A variant that generates proxy geometry using multiple object-aligned 2D texture stacks clipped by planes extending from the front-facing edges of the volume's bounding box. It renders multiple clipped stacks simultaneously to eliminate stack-switching and jagged boundary artifacts. It approximates uniform ray-casting sampling better than spherical shells while avoiding their geometry overhead.

### [Multi-Texture Interpolation](2089-multi-texture-interpolation.md)
A technique that enables real trilinear interpolation for 2D texture-based rendering by computing intermediate slices on the fly using multi-texture hardware combiners. It solves artifacts from fixed object-aligned slices by blending two adjacent 2D texture slices, adding a third interpolation dimension without 3D texture support. It builds on 2D Texture-Based Volume Rendering by adding interpolation.

### [Slice-Based Volume Rendering with HSV Transfer Function](4329-slice-based-volume-rendering-with-hsv-transfer-function.md)
A GPU-accelerated technique that renders volumetric data by projecting 2D slices and blending them back-to-front, but maps scalar values to color using a Hue-Saturation-Value (HSV) transfer function. It differs from standard 2D texture mapping by using a texture array (sprite sheet) to simulate 3D trilinear filtering and computing color in HSV space rather than pre-baked 1D RGB lookup.

### SGI Octane2 Volume Rendering Pipeline
A specific hardware implementation for the SGI Octane2 using 3D pixel textures via `glDrawPixels()` or `glCopyPixels()` to handle multi-dimensional transfer functions and shading [S32]. It renders slices from the VGH data volume, pixel textures them, renders a 'Shade' slice, modulates it with the classified slice, and blends into the framebuffer [S32]. It requires a scratch/auxiliary buffer because pixel texture does not occur directly on a per-fragment basis [S32].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of slices $N$ and the image resolution, independent of scene complexity (object-order) [S12, S14, unofficial].
*   **Memory Complexity:** Requires $3 \times X \times Y \times Z$ texels if all three stacks are stored in GPU memory [S8, unofficial][S25].
*   **Performance:** Can achieve interactive frame rates (e.g., 30Hz) for small volumes (up to $256^3$) on consumer 3D hardware [S6, unofficial]. Performance improves significantly with subsampling (e.g., factor of 2 in all dimensions yields 8x speedup) [S31, unofficial].
*   **Strengths:** Compatible with older graphics hardware lacking 3D texture support; high rendering speed due to hardware-accelerated bilinear interpolation and rasterization [S5, S8, unofficial].
*   **Limitations:** Lower image quality due to bilinear interpolation (no spatial interpolation in the third dimension); aliasing artifacts at slice edges; visible artifacts when switching between texture stacks; limited by GPU memory for large datasets [S7, S8, S24, unofficial].
*   **When to Use:** Legacy hardware, real-time applications where 3D textures are unavailable, or when memory bandwidth is a bottleneck for 3D texture uploads [S6, unofficial][S21].
*   **When Not to Use:** High-quality offline rendering, large datasets exceeding GPU memory, or when smooth interpolation in all three dimensions is required [S7, S24, unofficial].

## Background
The method was pioneered by Cabral et al. in 1994, who demonstrated that the texture capabilities of graphics boards could be used directly for rendering volumetric data sets [S3][S2, unofficial]. It was one of the first hardware-accelerated volume rendering techniques [S3]. Engel et al. later improved the quality by proposing pre-integrated volume rendering, splitting the numerical integration into scalar field sampling and transfer function lookup [S3][S8, unofficial]. The approach is a hybrid of backward projection (generating slices) and forward projection (blending into the frame buffer) [S2, unofficial][S3]. It is widely used in medical rendering applications due to its balance of speed and compatibility [S1, unofficial].

## Sources
[S1] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S2] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S3] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S4] Real-Time Volume Graphics [03] GPU-Based Volume Rendering Real-Time Volume Graphics [03] GPU-Based Volume Rendering. Volume Rendering. Image order approach:. Data Set. Image Plane. Eye. For each pixel, https://www.slideserve.com/risa/real-time-volume-graphics-03-gpu-based-volume-rendering, fetched 2026-10-25 (unofficial)
[S5] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S6] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S7] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S8] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S9] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
[S10] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S11] cvc::volslice: port VolumeRover2's view-aligned slice volume renderer, https://github.com/transfix/libcvc/pull/332, fetched 2026-10-26 (unofficial)
[S12] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S13] Volume Rendering in OpenGL using 2D textures, https://stackoverflow.com/questions/44370174/volume-rendering-in-opengl-using-2d-textures, fetched 2026-10-27 (unofficial)
[S14] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S15] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S16] ragmar/VolumeRender, https://github.com/ragmar/VolumeRender, fetched 2026-10-27 (unofficial)
[S17] SREESUBBARAYUDU/Parallel_Volume_Rendering, https://github.com/SREESUBBARAYUDU/Parallel_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S18] overhaul88/Parallel_Volume_Rendering, https://github.com/overhaul88/Parallel_Volume_Rendering, fetched 2026-10-27 (unofficial)
[S19] Fast volume rendering using a shear-warp factorisation ... - ResearchGate, https://www.researchgate.net/publication/243763776_Fast_volume_rendering_using_a_shear-warp_factorisation_of_the_viewing_transform, fetched 2026-10-27 (abstract only, unofficial)
[S20] 13.3 2D Texture Volume, https://www.opengl.org/archives/resources/code/samples/advanced/advanced97/notes/node182.html, fetched 2026-10-27
[S21] 13.3 2D Texture Volume, https://web.tecgraf.puc-rio.br/~ismael/Cursos/Cidade_CG/labs/OpenGL/OpenGL_siggraph1998/node227.html, fetched 2026-10-27
[S22] 16.2.3 2D Texture Volume, http://bluevoid.com/opengl/sig00/advanced00/notes/node309.html, fetched 2026-10-27
[S23] 16.2.3 2D Texture Volume, https://www.opengl.org/archives/resources/code/samples/sig99/advanced99/notes/node300.html, fetched 2026-10-27
[S24] Interactive Volume Rendering On PC Hardware (PDF), http://gd.tuwien.ac.at/visual/OpenQVis/Publ.2000.5.pdf, fetched 2026-10-27 (unofficial)
[S25] Interactive Volume Rendering on Standard PC Graphics ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28
[S26] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S27] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S28] GPU-Based Large-Scale Scientific Visualization, https://johanna-b.github.io/LargeSciVis2018/slides/LargeScaleVisualization_Architectures.pdf, fetched 2026-10-29 (unofficial)
[S29] Texture Mapping Based Volume Rendering, https://www.ciroduran.com/files/Tesis.pdf, fetched 2026-10-29 (unofficial)
[S30] NodeVolumeTextureRender (MIPAV API Documentation), https://mipav.cit.nih.gov/documentation/api/gov/nih/mipav/view/renderer/J3D/surfaceview/NodeVolumeTextureRender.html, fetched 2026-10-30
[S31] Hardware accelerated volume rendering, https://paulbourke.net/miscellaneous/glvol/index.html, fetched 2026-10-30 (unofficial)
[S32] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
