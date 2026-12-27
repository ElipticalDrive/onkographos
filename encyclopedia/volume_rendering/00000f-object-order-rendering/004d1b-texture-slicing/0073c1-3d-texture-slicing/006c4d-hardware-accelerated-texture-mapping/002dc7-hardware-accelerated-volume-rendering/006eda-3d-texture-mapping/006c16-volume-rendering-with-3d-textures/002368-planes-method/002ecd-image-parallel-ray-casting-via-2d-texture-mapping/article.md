# Image-Parallel Ray Casting via 2D Texture Mapping

Also called: 2D Texture Slicing, 2D Texture Volume Rendering, Volume Rendering with 2D Textures, 2D Texture-Mapped Volume Rendering, 2D Texture Mapping Volume Rendering, Volume Rendering with Texture Slicing, VR Basado en Texturas 2D

## Overview
Image-Parallel Ray Casting via 2D Texture Mapping is an early GPU volume rendering approach that replaces trilinear interpolation with bilinear interpolation by storing the volume as a stack of 2D textures [S1][S4, unofficial][S9]. It solves the problem of rendering volumetric data on hardware lacking native 3D texture support by projecting parallel slices of the dataset onto the image plane and compositing them using hardware alpha-blending [S2][S9]. It differs from its parent, the [Planes Method](3027-planes-method.md), which uses 3D textures, by requiring three full copies of the volume data (one for each axis) to maintain interactivity, and from [Texture-Mapped Volume Rendering with CPU Shading](3423-texture-mapped-volume-rendering-with-cpu-shading.md) by relying on hardware for the core resampling and compositing steps [S2][S3, unofficial][S8, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset $V$ of dimensions $W \times H \times D$ (width, height, depth).
*   **Output:** A 2D image frame buffer.

**Data Structures:**
The volume is stored in GPU memory as three separate stacks of 2D textures, one stack for each major axis (X, Y, Z) [S4, unofficial][S8, unofficial]. Each stack contains the slices for one orientation [S6, unofficial].
*   **Texture Format:** Typically 8-bit luminance (`GL_LUMINANCE`) or 8-bit indexed color for palette-based transfer functions [S5][S7, unofficial].
*   **Texture Parameters:**
    *   Wrap mode: `GL_CLAMP` [S7, unofficial].
    *   Filter: `GL_LINEAR` (bilinear interpolation) [S7, unofficial].
*   **Geometry:** Proxy geometry consists of quads (rectangles) aligned with the chosen base plane. Vertices are typically normalized to $[-1, 1]$ in X and Y, with Z determined by the slice index [S7, unofficial].

**Algorithm Steps:**
1.  **Volume Preparation:** Store three copies of the volume data in texture memory, partitioned into slices perpendicular to each of the three principal axes [S2][S8, unofficial]. If memory is constrained, textures can be paged in/out, but this incurs a performance penalty [S5].
2.  **View Direction Analysis:** Determine the "base plane" by computing the angle between the viewing direction vector $\vec{v}$ and the three volume axes [S8, unofficial]. Select the axis with the minimum angle (i.e., the axis most parallel to the viewing direction, meaning the slices perpendicular to it are most parallel to the image plane) [S8, unofficial].
3.  **Tie-breaking:** If the angles are equal (e.g., at 45 degrees), an arbitrary choice is made [S8, unofficial].
4.  **Slice Selection:** Select the texture stack corresponding to the chosen base plane [S6, unofficial][S11, book].
5.  **Rendering Loop (Back-to-Front or Front-to-Back):** Iterate through the selected slices in depth order (typically back-to-front for standard alpha blending) [S9][S11, book]. For each slice $i$:
    a.  **Bind Texture:** Bind the 2D texture corresponding to slice $i$ [S7, unofficial].
    b.  **Generate Geometry:** Create a quad representing the slice [S8, unofficial].
    c.  **Rasterization:** The graphics hardware rasterizes the quad [S4, unofficial]. During this step, bilinear interpolation is performed on the 2D texture to sample color/opacity values for each pixel covered by the quad [S4, unofficial][S8, unofficial].
    d.  **Compositing:** The sampled values are blended into the frame buffer using the hardware's alpha-blending capabilities [S4, unofficial][S9].
6.  **Shading and Classification (Optional/Advanced):** Pre-computed gradients can be stored in RGB channels and bilinearly interpolated. The fragment shader must normalize these gradients after projection for accurate lighting [S8, unofficial]. Classification can be performed pre-interpolation or post-interpolation [S8, unofficial]. Opacities can be scaled linearly according to the distance between samples to mitigate artifacts [S8, unofficial].

**Formulas:**
*   **Axis Selection Angle:** $\theta_k = \arccos\left(\frac{\vec{v} \cdot \vec{a}_k}{\|\vec{v}\| \|\vec{a}_k\|}\right)$, where $\vec{v}$ is the view direction, $\vec{a}_k$ is the unit vector of axis $k \in \{X, Y, Z\}$, and $\theta_k$ is the angle between them [S8, unofficial].
*   **Quad Z-Position:** $z_i = 1.0 - \frac{i}{N}$, where $i$ is the slice index ($0 \le i < N$) and $N$ is the total number of slices in the stack [S7, unofficial].

**Parameters:**
*   **Projection:** Perspective projection with FOV $35.0^\circ$, aspect ratio $w/h$, near plane $1.0$, far plane $500.0$ [S7, unofficial].
*   **Camera Offset:** Translate camera forward by $7.0$ units to position it correctly relative to volume bounds [S7, unofficial].
*   **Slice Spacing:** Adjustable based on performance requirements; larger spacing decreases rendering time [S10, unofficial].
*   **Typical Dataset:** $W=256, H=256, D=109$ [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Axis Switching:** When the view direction crosses the 45-degree threshold between axes, the active texture stack changes abruptly [S8, unofficial]. This causes "popping" artifacts (sudden changes in pixel intensity) because the sampling density and direction change discontinuously [S4, unofficial][S8, unofficial].
*   **Aliasing:** Lack of interpolation between slices (only bilinear within slices) can cause aliasing if the volume or transfer function has high frequencies [S8, unofficial].
*   **Edge-On View:** If the view direction is parallel to the primary axes of the pre-computed slices, the projection distorts the slice views, degrading image quality [S9]. If parallel to the slices, no image is generated [S9].
*   **Precision:** The method is equivalent to standard ray casting only if precision is not lost due to integer arithmetic in the compositing step [S9].
*   **Implementation Bug:** When setting texture coordinates, always target texture unit 0 (e.g., `MultiTexCoord2f(0, ...)`), not the slice index, as multitexturing is not used [S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_angle(view_dir, axis):
    dot = view_dir[0]*axis[0] + view_dir[1]*axis[1] + view_dir[2]*axis[2]
    norm_v = math.sqrt(view_dir[0]**2 + view_dir[1]**2 + view_dir[2]**2)
    norm_a = math.sqrt(axis[0]**2 + axis[1]**2 + axis[2]**2)
    cos_theta = dot / (norm_v * norm_a)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.acos(cos_theta)

def init_volume(volume_data, width, height, depth):
    # volume_data is a 3D list [depth][height][width]
    # Create three stacks of textures, one for each axis
    stacks = [[], [], []]
    for i in range(depth):
        stacks[2].append(bytes(volume_data[i])) # Z-stack
    for j in range(height):
        stack_y = []
        for i in range(depth):
            stack_y.extend(volume_data[i][j])
        stacks[1].append(bytes(stack_y)) # Y-stack
    for k in range(width):
        stack_x = []
        for i in range(depth):
            for j in range(height):
                stack_x.append(volume_data[i][j][k])
        stacks[0].append(bytes(stack_x)) # X-stack
    return stacks

def render(stacks, view_direction, num_slices):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    angles = [compute_angle(view_direction, ax) for ax in axes]
    best_axis = angles.index(min(angles))
    active_stack = stacks[best_axis]
    
    # Texture parameters
    wrap_mode = "CLAMP"
    filter_mode = "LINEAR"
    
    # Setup projection and camera
    # viewFrustum.SetPerspective(35.0f, float(w)/float(h), 1.0f, 500.0f)
    # camera.translate_forward(7.0)
    
    # Render loop (back-to-front)
    for i in range(len(active_stack)):
        # Bind texture i
        # set_wrap(wrap_mode)
        # set_filter(filter_mode)
        
        # Generate quad geometry
        z_pos = 1.0 - i / num_slices
        vertices = [(-1.0, -1.0, z_pos), (1.0, -1.0, z_pos), (1.0, 1.0, z_pos), (-1.0, 1.0, z_pos)]
        normals = [(0.0, 0.0, -1.0)] * 4
        tex_coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        
        # Rasterize quad, hardware performs bilinear interpolation and alpha blending
        # Use texture unit 0 for coordinates (fixes multitexturing bug)
        rasterize_and_blend(vertices, normals, tex_coords)
```

## Subtopics

### [Distorted Video Volumes (Horseshoe Mapping)](7004-distorted-video-volumes-horseshoe-mapping.md)
Renders deformed volumetric data by distorting texture coordinates to allow standard planar slicing on non-planar data.
*   *No other children listed.*

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of slices and $P$ is the number of pixels covered by the projected volume [S3, unofficial]. The rendering speed depends only on image size, not scene complexity [S3, unofficial].
*   **Memory Complexity:** $3 \times W \times H \times D$ (in terms of texture storage), as three full copies of the volume are required [S2][S4, unofficial].
*   **Performance:** On an nVidia GeForce 7800 GT, rendering a 35x35x35 lattice with slice spacing 0.2 and ~90,000 pixels achieved 197 FPS (no noise) to 30 FPS (complex noise) [S10, unofficial]. 2D texture slicing generally outperforms 3D texture slicing for large volumes due to better cache locality and hardware optimization for 2D textures [S8, unofficial].
*   **Strengths:** Works on hardware with only 2D texture support (e.g., early GPUs, some mobile devices) [S1][S8, unofficial]. Allows real-time modification of colormaps via palette modification if using indexed colors [S5].
*   **Limitations:** High memory usage (3 copies). Visual artifacts (popping, aliasing) when view direction changes or is edge-on [S4, unofficial][S8, unofficial][S9]. Less flexible than ray-casting methods [S1, S5].
*   **When to Use:** When 3D texture hardware is unavailable, or for very large volumes where 3D texture memory limits are prohibitive and 2D paging is acceptable [S5][S8, unofficial].
*   **When Not to Use:** When high-quality, artifact-free rendering across all view angles is required, or when memory bandwidth is a bottleneck [S4, unofficial][S8, unofficial].

## Background
The method was devised by Cabral et al. [1994] and ran on SGI Reality Engine workstations [S6, unofficial]. It was one of the first texture-based volume rendering techniques, leveraging the graphics hardware's texture mapping capabilities before 3D texture mapping became standard [S6, S8, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
[S3] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S4] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
[S5] Interactive Multi-volume Visualization, https://doi.org/10.1007/3-540-46080-2_11, fetched 2026-10-26
[S6] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S7] 2D-texture based volume rendering, https://stackoverflow.com/questions/23047355/2d-texture-based-volume-rendering, fetched 2026-10-27 (unofficial)
[S8] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S9] Interactive Volume Rendering Using 3D Texture-Mapping ..., https://web.cs.ucdavis.edu/~okreylos/PhDStudies/Winter2000/TextureMapping.html, fetched 2026-10-27
[S10] PDF Real-time Procedural Volumetric Fire - UC Davis, https://web.cs.ucdavis.edu/~hamann/FullerKrishnanMahrousHamannJoyFirePaperFor_I3D2007AsSubmitted11012006.pdf, fetched 2026-10-27 (unofficial)
[S11] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S12] Interactive Volume Visualization, https://web.cs.ucdavis.edu/~okreylos/ResDev/VolVis/MainPage.html, fetched 2026-10-28
[S13] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
