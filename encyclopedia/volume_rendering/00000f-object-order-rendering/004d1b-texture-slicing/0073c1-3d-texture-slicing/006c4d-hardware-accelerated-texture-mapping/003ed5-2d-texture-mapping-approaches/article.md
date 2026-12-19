# 2D Texture Mapping Approaches

Also called: 2D Texture Mapping, TMRenderAction, Texture Mapping Render Action

## Overview
2D Texture Mapping is a hardware-accelerated volume rendering technique that maps volumetric data to texture objects and renders the volume by rasterizing geometry and compositing the results into the frame buffer using hardware-supported alpha blending [S1, book][S2]. It interfaces a data input with the graphics library's texture mapping functions, requiring texture coordinates to be defined by the actor's modeller [S1, book]. Unlike 3D texture mapping, which uses view-aligned slices and trilinear interpolation, this method relies on linear interpolation within fixed planes, trading mathematical accuracy for compatibility with older graphics hardware [G]. It is distinguished from its sibling [Palette Texture Volume Rendering](6502-palette-texture-volume-rendering.md) by storing optical properties directly in the texture RGBA channels rather than using a palette index [G], and from [Cabral Texture Mapping](7257-cabral-texture-mapping.md) by using object-aligned slices instead of view-aligned sheared slices [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset (e.g., `vtkImageData`) or equivalent texture object [S1, book]. The data is mapped to texture memory, where each texel contains 1 (Intensity), 3 (RGB), or 4 (RGBA) components [S1, book].
*   **Output:** A 2D image rendered to the frame buffer, assembled via back-to-front alpha blending [S2].

**Data Structures:**
*   **Texture Map:** A 2D array of texels. Each texel has 1–4 components: Intensity (1), RGB (3), or RGBA (4) [S1, book].
*   **Texture Coordinates:** 2D coordinates $(u, v)$ associated with each vertex of the geometry [S1, book].
*   **Render Action Instance:** An object (e.g., `vzTMRenderAction`) that maintains a list of managed shapes and a reference count for each shape [S2].

**Steps:**
1.  **Texture Initialization:** Create a texture object (e.g., `vtkTexture`) that interfaces the data input with the graphics library's texture mapping functions [S1, book]. The input type is a volume dataset [S1, book]. If the image dimensions are not powers of two, they are automatically converted to powers of two, incurring extra computation [S1, book].
2.  **Coordinate Association:** Associate 2D texture coordinates $(u, v)$ with each vertex of the geometry [S1, book].
3.  **Rasterization and Sampling:** Linearly interpolate the texture coordinates for points between vertices [S1, book]. Use the interpolated $(u, v)$ to index into the texture map [S1, book].
4.  **Texel Application:** Apply the resulting texel value (color, intensity, and/or transparency) to the pixel [S1, book].
5.  **Compositing:** Apply the resulting texel value to the pixel using hardware-supported alpha blending. The standard equation is $C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src})$ [G]. This compositing is performed in a back-to-front order relative to the view [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization phase
texture = create_texture_object()
texture.input = volume_data  # vtkImageData or equivalent

# Ensure power-of-two dimensions if required by hardware
if not is_power_of_two(texture.width) or not is_power_of_two(texture.height):
    texture = resize_to_power_of_two(texture)

# Render Action Setup (e.g., for vzTMRenderAction)
render_action = create_render_action(thread_count=1)
shape_node = create_shape_node(geometry=slice_geometry, appearance=appearance)
render_action.manage(shape_node)

# Rendering phase
render_action.begin_draw(flags=VZ_RESTORE_GL_STATE_BIT)
render_action.draw(shape_node)
render_action.end_draw()

# Cleanup
render_action.unmanage(shape_node)
del render_action
del shape_node
```

**Parameters:**
*   **Thread Count:** An integer argument passed to the render action constructor specifying the number of threads allowed. Typical value: 1 [S2].
*   **Texture Components:** 1 (Intensity), 3 (RGB), or 4 (RGBA) [S1, book].

**Edge Cases and Pitfalls:**
*   **Power of Two Requirement:** Many rendering systems require each image dimension to be an exact power of two. Non-power-of-two textures are automatically converted, which is computationally expensive [S1, book].
*   **Alpha Support:** Some renderers only support 2D textures or lack alpha texture support, limiting the ability to render semi-transparent volumes [S1, book].
*   **Interpolation Errors:** Using 2D linear interpolation for off-axis views can lead to undersampling problems and gross errors in the output image compared to 3D trilinear interpolation [S1, book][S3, book].

## Subtopics

### [2D Texture-Based Volume Rendering](916-2d-texture-based-volume-rendering.md)
An image-order direct volume rendering (DVR) method that decomposes a 3D scalar field into a stack of 2D texture slices aligned with the object's coordinate axes (X, Y, or Z). It solves the problem of rendering volumetric data on hardware lacking native 3D texture support by projecting these object-aligned slices onto the image plane and compositing them back-to-front using alpha blending. Unlike 3D texture mapping, which uses view-aligned slices and trilinear interpolation, this method relies on bilinear interpolation within fixed object-aligned planes, trading mathematical accuracy for compatibility with older graphics hardware and reduced memory footprint per frame. It is distinguished from its sibling [Palette Texture Volume Rendering](6502-palette-texture-volume-rendering.md) by storing optical properties directly in the texture RGBA channels rather than using a palette index, and from [Cabral Texture Mapping](7257-cabral-texture-mapping.md) by using object-aligned slices instead of view-aligned sheared slices.

### [Palette Texture Volume Rendering](6502-palette-texture-volume-rendering.md)
Palette Texture Volume Rendering accelerates 2D slicing volume visualization on mobile devices by combining adaptive screen-resolution rendering, compressed palette textures, and basic graphics hardware functionality. It solves the problem of slow interactive rendering on low-end hardware by embedding the transfer function directly into a compressed 8-bit indexed texture format, avoiding explicit CPU-side transfer function application. It sets itself apart from siblings by prioritizing memory efficiency and fast texture updates through compression, accepting lower visual fidelity in exchange for interactivity on constrained devices like PDAs.

### [Cabral Texture Mapping](7257-cabral-texture-mapping.md)
Cabral Texture Mapping implements the filtered back projection (FBP) algorithm for Computed Tomography (CT) reconstruction using 2D texture mapping hardware and an accumulation buffer. It differs from standard ray-casting volume rendering by treating the reconstruction as a back-projection of slice data into a frame buffer, leveraging graphics hardware for interpolation and blending. Unlike [2D Texture-Based Volume Rendering](916-2d-texture-based-volume-rendering.md) which focuses on direct visualization, this method is specifically designed for reconstructing volumetric data from projection data, though it shares the underlying texture-mapping primitives.

### [Wall Surface Projection & Texture Mapping](9883-wall-surface-projection-texture-mapping.md)
Wall Surface Projection projects 3D block faces to 2D screen coordinates, handles X/Y clipping, calculates UV mapping with perspective-correct interpolation, applies per-face shading, and draws pixels. It differs from general 2D texture mapping approaches by explicitly managing axis-aligned clipping and discrete texture indexing for block faces rather than relying on generic vertex shaders.

### [Bilinear Texture Sampling](17394-bilinear-texture-sampling.md)
Bilinear Texture Sampling retrieves texture values from a 2D texture map at local coordinates $(u, v)$ on a primitive plane using bilinear interpolation combined with border clamping to handle out-of-bounds coordinates. It solves the problem of dark edge artifacts and poor coverage found in bounded sampling approaches that use zero-padding for out-of-bounds areas. It differs from bounded strategies like BBSplat, where color decays from the Gaussian center, by allowing texture information to extend beyond the primitive boundary for smoother transitions.

### [TileTrees](17466-tiletrees.md)
TileTrees are a data structure for texture mapping surfaces that stores square texture tiles in the leaves of an octree surrounding the surface. At rendering time, the surface is projected onto the tiles, and color is retrieved by a 2D texture fetch into a tile map. This method avoids global planar parameterizations, supports implicit surfaces, and allows adaptive resolution. Unlike volume approaches that store the surface as a thick layer requiring 8 samples for tri-linear interpolation, TileTrees map 2D tiles, requiring only 4 samples and avoiding the 2x data overhead. Unlike polycube maps which require manual intervention and fixed resolution, TileTrees do not require manual intervention and support adaptive resolution.

### [Adapted Coordinate Texture (ACT) Module](19576-adapted-coordinate-texture-act-module.md)
The Adapted Coordinate Texture (ACT) module is a shader-based intermediary that transforms 3D texture coordinates provided by a Direct Volume Rendering (DVR) technique into 2D texture coordinates and color channel indices, enabling access to 3D volume data stored in a 2D texture array on hardware that only supports 2D textures. It allows volume data stored in a specific "mosaic" layout (consecutive slices distributed across multiple 2D textures and RGBA channels) to be accessed with trilinear interpolation. Unlike methods that require the DVR algorithm to be aware of the storage layout, the ACT module ensures the DVR technique remains independent of the storage method, handling all mapping logic internally.

### [Projective Texture Mapping](19668-projective-texture-mapping.md)
Projective texture mapping assigns solid textures to volume objects by connecting 3D positions to 2D projective positions on a plenoptic surface, and then to integral coordinates in a morphed texture image. It solves the problem of intermixing volumetric rendering with solid texturing without requiring explicit geometric parameterization of the volume.

### Data-Driven Texture Coordinate Generation
Generating texture coordinates procedurally as a function of local data values to threshold geometry, using a texture map with two entries (fully transparent and fully opaque) [S1, book]. The texture map consists of two entries: Entry 1 is fully transparent ($\alpha = 0$) and Entry 2 is fully opaque ($\alpha = 1$) [S1, book]. For each vertex or pixel, the local data value is evaluated [S1, book]. If the data value is less than a threshold, the texture coordinate is set to index into the transparent portion of the map; otherwise, it is set to index into the opaque portion [S1, book].

### On-the-Fly Interpolation with Register Combiners
An implementation using the stack-of-textures approach that overcomes undersampling problems at off-angles by interpolating intermediate slices on-the-fly using register combiners in the fragment shader [S3, book]. This technique addresses the gross errors in output images caused by large inter-slice distances when rendering at oblique angles with 2D texture mapping [S1, book][S3, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Proportional to the size of the 2D texture maps [G].
*   **Measured Performance:** Early implementations using register combiners for on-the-fly interpolation achieved 1-4 frames per second for $256^3$ volumes on an NVidia GeForce3 [S3, book].
*   **Strengths:** Compatibility with older graphics hardware lacking 3D texture support; leverages hardware-accelerated alpha blending and linear interpolation [S1, book][S2].
*   **Limitations:** Undersampling artifacts and gross errors at off-angles due to the use of 2D linear interpolation instead of 3D trilinear interpolation [S1, book][S3, book]; requirement for power-of-two dimensions in many systems [S1, book].
*   **When to Use:** When rendering on hardware with limited 3D texture support or when memory bandwidth is a constraint [G].
*   **When Not to Use:** When high-quality rendering at arbitrary viewing angles is required, or when the hardware supports efficient 3D texture mapping and trilinear interpolation [G].

## Background
2D Texture Mapping for volume rendering originated as a solution to render volumetric data on graphics hardware that did not support 3D textures [S1, book][S3, book]. The technique was notably used in early implementations by Rezk-Salama et al., who used the stack-of-textures approach to overcome the lack of 3D texturing support [S3, book]. The method is implemented in various graphics libraries, such as VTK (via `vtkTexture`) and SGI's Vizard (via `vzTMRenderAction`) [S1, book][S2]. It is widely used in applications requiring interactive rendering on constrained hardware, such as video games [S1, book].

## Sources
[S1] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S2] Chapter 2. Getting Started, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch02.html, fetched 2026-10-30
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
