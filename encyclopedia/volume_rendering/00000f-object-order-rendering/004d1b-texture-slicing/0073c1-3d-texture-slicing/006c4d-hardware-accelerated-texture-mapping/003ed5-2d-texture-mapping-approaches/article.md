# 2D Texture Mapping Approaches

Also called: 2D Texture Mapping, TMRenderAction, Texture Mapping Render Action

## Overview
2D Texture Mapping is a technique to add detail to an image without requiring modeling detail, performed as a table lookup for color, intensity, and/or transparency applied to an object as it is rendered [S1, book]. The Texture Mapping Render Action (TMRenderAction) variant renders geometry by slicing it using sampling planes and compositing them in a back-to-front order with alpha blending [S2]. It builds on [Hardware-Accelerated Texture Mapping](21070-hardware-accelerated-texture-mapping.md) by mapping volume data to GPU texture memory and using the graphics pipeline's sampling hardware to fetch scalar values in parallel [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field mapped to 2D texture objects where components represent intensity, RGB, or RGBA [S1, book].
*   **Output:** A 2D image (frame buffer) with composited color and alpha values [G].

**Data Structures:**
*   **Texture Map:** A 2D array of texels. Each texel has 1 to 4 components: Intensity (1), RGB (3), or RGBA (4) [S1, book].
*   **Texture Coordinates:** 2D coordinates $(u, v)$ associated with each vertex of the proxy geometry [S1, book].
*   **Render Action State:** Maintains a list of managed shapes and reference counts for shapes managed via `manage()` [S2].

**Steps:**
1.  **Initialization:** Create the render action instance with an integer argument specifying the number of threads allowed. Typical value: 1 [S2].
2.  **Management:** Add the shape node to the render action's list of managed shapes to ensure volume textures are made resident in texture memory [S2].
3.  **Coordinate Association:** Associate texture coordinates with each vertex of the proxy geometry [S1, book].
4.  **Interpolation:** Linearly interpolate texture coordinates for points between vertices during rasterization [S1, book].
5.  **Sampling:** Use the interpolated coordinates to index into the texture map; the hardware texture unit performs bilinear interpolation of surrounding texels [S1, book][G].
6.  **Compositing:** Apply the resulting texel value to the pixel using hardware-supported blending: $C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src})$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class TMRenderAction:
    def __init__(self, thread_count):
        self.thread_count = thread_count
        self.managed_shapes = []

    def manage(self, shape):
        self.managed_shapes.append(shape)

    def begin_draw(self, flags):
        pass  # Restores GL state if flags include VZ_RESTORE_GL_STATE_BIT

    def draw(self, shape):
        pass  # Rasterizes proxy geometry with texture mapping

    def end_draw(self):
        pass

    def unmanage(self, shape):
        self.managed_shapes.remove(shape)

class vzShape:
    def __init__(self, geometry, appearance):
        self.geometry = geometry
        self.appearance = appearance
        self.ref_count = 1

    def unref(self):
        self.ref_count -= 1

def render_volume_data():
    render_action = TMRenderAction(thread_count=1)
    shape = vzShape(geometry=None, appearance=None)
    render_action.manage(shape)

    render_action.begin_draw(flags="VZ_RESTORE_GL_STATE_BIT")
    render_action.draw(shape)
    render_action.end_draw()

    render_action.unmanage(shape)
    shape.unref()
    del render_action
```

**Parameters:**
*   **Thread Count:** Integer argument passed to the constructor. Typical value: 1 [S2].
*   **Texture Components:** 1 (Intensity), 3 (RGB), or 4 (RGBA) [S1, book].
*   **Power of Two:** Many rendering systems require image dimensions to be exact powers of two; non-power-of-two textures are automatically converted at the expense of extra computation [S1, book].

**Edge Cases and Pitfalls:**
*   **Hardware Limitations:** Some renderers only support 2D textures or lack alpha texture support [S1, book].
*   **Dimension Constraints:** Non-power-of-two dimensions trigger automatic conversion, increasing computation time [S1, book].
*   **Precision:** Gross errors in output images may occur if graphics hardware stores insufficient bits per component for texture and frame buffer [S1, book].

## Subtopics

### [2D Texture-Based Volume Rendering](916-2d-texture-based-volume-rendering.md)
2D Texture-Based Volume Rendering is an image-order direct volume rendering (DVR) method that decomposes a 3D scalar field into a stack of 2D texture slices aligned with the object's coordinate axes (X, Y, or Z). It solves the problem of rendering volumetric data on hardware lacking native 3D texture support by projecting these object-aligned slices onto the image plane and compositing them back-to-front using alpha blending. Unlike 3D texture mapping, which uses view-aligned slices and trilinear interpolation, this method relies on bilinear interpolation within fixed object-aligned planes, trading mathematical accuracy for compatibility with older graphics hardware and reduced memory footprint per frame. It is distinguished from its sibling [Palette Texture Volume Rendering](6502-palette-texture-volume-rendering.md) by storing optical properties directly in the texture RGBA channels rather than using a palette index, and from [Cabral Texture Mapping](7257-cabral-texture-mapping.md) by using object-aligned slices instead of view-aligned sheared slices.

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
Data-Driven Texture Coordinate Generation creates texture coordinates procedurally as a function of local data values to threshold geometry, using a texture map with two entries (fully transparent and fully opaque) [S1, book].
1. Create a texture map with two entries: transparent (alpha=0) and opaque (alpha=1) [S1, book].
2. For each vertex/pixel, evaluate local data value [S1, book].
3. If data value < threshold, set texture coordinate to index into transparent portion [S1, book].
4. If data value >= threshold, set texture coordinate to index into opaque portion [S1, book].
The special texture map consists of two entries: Entry 1: Fully transparent (alpha=0). Entry 2: Fully opaque (alpha=1) [S1, book].

### On-the-Fly Interpolation with Register Combiners
On-the-Fly Interpolation with Register Combiners is an implementation using the stack-of-textures approach that overcomes undersampling problems at off-angles by interpolating intermediate slices on-the-fly using register combiners in the fragment shader [S3, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, book]
*   **Memory Complexity:** Not given in the sources. [S1, book]
*   **Performance:** Historically performed at 1-4 frames per second for $256^3$ volumes on early hardware like NVidia GeForce3 when using related stack-of-textures techniques with on-the-fly interpolation [S3, book].
*   **Strengths:** Compatibility with older hardware lacking 3D texture support; reduced memory footprint per frame; leverages standard 2D graphics pipelines. [S1, G, book]
*   **Limitations:** Lower mathematical accuracy due to bilinear interpolation in fixed planes compared to trilinear view-aligned sampling; potential for undersampling artifacts at off-angles without on-the-fly interpolation [S3, book]; requires power-of-two dimensions on many systems [S1, book].
*   **When to Use:** Legacy hardware without 3D texture support; applications prioritizing compatibility over maximum visual fidelity; simple intensity/alpha mapping. [S1, G, book]
*   **When Not to Use:** High-accuracy scientific visualization requiring trilinear interpolation; modern hardware where 3D texture mapping is available and efficient. [S1, G, book]

## Background
2D Texture Mapping was introduced as a technique to add detail to an image without requiring modeling detail, performed as a table lookup for color, intensity, and/or transparency applied to an object as it is rendered [S1, book]. It interfaces a data input with the graphics library's texture mapping functions, requiring texture coordinates to be defined by the actor's modeller [S1, book]. The approach was widely used in video games to provide realistic scenes with low numbers of polygons for interactivity [S1, book]. The specific `TMRenderAction` implementation is part of the VZ (Volume Visualization) library, providing a structured way to manage shape nodes and rendering threads [S2]. The stack-of-textures approach, a variant of 2D texture mapping, was among the first to use commodity GPUs for volume rendering, published by Rezk-Salama et al., overcoming the lack of 3D texturing support by interpolating intermediate slices on-the-fly using register combiners [S3, book].

## Sources
[S1] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S2] Chapter 2. Getting Started, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch02.html, fetched 2026-10-30
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
