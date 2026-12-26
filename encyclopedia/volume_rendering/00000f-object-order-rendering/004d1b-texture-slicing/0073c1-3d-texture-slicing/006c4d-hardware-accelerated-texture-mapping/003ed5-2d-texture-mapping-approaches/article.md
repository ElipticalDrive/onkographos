# 2D Texture Mapping Approaches

Also called: 2D Texture Mapping, TMRenderAction, Texture Mapping Render Action

## Overview
2D Texture Mapping Approaches refer to a class of volume rendering techniques that utilize 2D texture hardware to render volumetric data, typically by slicing the volume into 2D planes and compositing them [S2]. Texture mapping is a technique to add detail to an image without requiring modeling detail, performed as a table lookup for color, intensity, and/or transparency applied to an object as it is rendered [S1, book]. In volume rendering, it is often implemented via a render action that slices geometry using sampling planes and composites them back-to-front with alpha blending [S2]. It is distinguished from [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md) by its reliance on 2D texture primitives and explicit slicing/compositing steps rather than direct 3D texture interpolation, and from [Texture-Mapped Parallel-Beam Backprojection](22636-texture-mapped-parallel-beam-backprojection.md) by its focus on direct visualization rather than reconstruction via backprojection [S2][S3, book].

## How it works
The method involves associating texture coordinates with geometry, interpolating these coordinates, and using the resulting values to index into a 2D texture map for color, intensity, or transparency lookup [S1, book]. In the context of volume rendering, this is often implemented via a render action that manages shapes and composites slices back-to-front [S2].

### Inputs and Outputs
*   **Input:** A volume dataset (e.g., `vtkImageData` or `vzBlock`) containing scalar values, and a texture map (2D or 3D) containing texels [S1, book][S2].
*   **Output:** A 2D image rendered on the screen, where pixel colors are determined by the texture map values and alpha blending [S1, book][S2].

### Data Structures
*   **Texture Map:** A 2D or 3D picture containing texels. Each texel has 1 to 4 components: Intensity (1), RGB (3), or RGBA (4) [S1, book].
*   **Texture Coordinates:** Parameters $(u,v)$ for 2D or $(u,v,t)$ for 3D, associated with each vertex of the geometry [S1, book].
*   **Render Action (e.g., `vzTMRenderAction`):** A class instance that maintains a list of managed shapes and reference counts. It handles the lifecycle of volume textures in graphics memory [S2].

### Steps
1.  **Initialization:** Create the render action instance with an integer argument specifying the number of threads allowed (typical value: 1) [S2].
2.  **Shape Management:** Create a shape node representing the geometry [S2]. Add it to the render action's list of managed shapes using the `manage()` method. This ensures volume textures are made resident in texture memory [S2].
3.  **Coordinate Association:** Associate texture coordinates with each vertex of the geometry. These coordinates must be defined by the actor's modeller [S1, book].
4.  **Interpolation:** Linearly interpolate texture coordinates for points between vertices [S1, book].
5.  **Texture Lookup:** Use the interpolated coordinates to index into the texture map. Retrieve the resulting texel value (color/intensity/alpha) [S1, book].
6.  **Compositing:** Apply the texel value to the pixel. In volume rendering, slices are composited in a back-to-front order using alpha blending [S2].
7.  **Rendering:** Begin drawing by calling `beginDraw` with the `VZ_RESTORE_GL_STATE_BIT` flag. Draw the shape node. End drawing by calling `endDraw` [S2].

### Formulas
*   **Texture Coordinate Interpolation:** $\mathbf{c} = (1-\alpha)\mathbf{c}_1 + \alpha\mathbf{c}_2$, where $\mathbf{c}_1$ and $\mathbf{c}_2$ are vertex texture coordinates and $\alpha$ is the interpolation factor [G].
*   **Texture Lookup:** $\text{texel} = \text{TextureMap}(u, v)$ for 2D or $\text{TextureMap}(u, v, t)$ for 3D [S1, book].

### Parameters
*   **Thread Count:** Integer argument passed to the constructor. Typical value: 1 [S2].
*   **Texture Map Components:** 1 (Intensity), 3 (RGB), or 4 (RGBA) [S1, book].
*   **Input Type:** `vtkImageData` dataset for VTK-based implementations [S1, book].

### Edge Cases and Pitfalls
*   **Hardware Limitations:** Some renderers only support 2D textures or lack alpha texture support [S1, book].
*   **Power of Two Requirement:** Many rendering systems require each image dimension to be an exact power of two. Non-power-of-two textures are automatically converted to power-of-two at the expense of extra computation [S1, book].
*   **Precision:** Gross errors in the output image may occur if hardware does not store sufficient bits per component (e.g., 16 or more bits) [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
VZ_RESTORE_GL_STATE_BIT = 0x01

class ShapeNode:
    def __init__(self, geometry, appearance):
        self.geometry = geometry
        self.appearance = appearance
    def unref(self):
        pass

class TMRenderAction:
    def __init__(self, thread_count):
        self.managed_shapes = []
        self.thread_count = thread_count
    def manage(self, shape):
        self.managed_shapes.append(shape)
    def begin_draw(self, flags):
        pass
    def draw(self, shape):
        # 1. Associate texture coordinates with each vertex
        # 2. Linearly interpolate texture coordinates for points between vertices
        # 3. Use interpolated coordinates to index into the texture map
        # 4. Apply the resulting texel value to the pixel
        # 5. Composite slices back-to-front with alpha blending
        pass
    def end_draw(self):
        pass
    def unmanage(self, shape):
        self.managed_shapes.remove(shape)

# Initialization
render_action = TMRenderAction(thread_count=1)
shape = ShapeNode(geometry=None, appearance=None)
render_action.manage(shape)

# Rendering Loop
def render():
    render_action.begin_draw(flags=VZ_RESTORE_GL_STATE_BIT)
    render_action.draw(shape)
    render_action.end_draw()

# Cleanup
render_action.unmanage(shape)
shape.unref()
```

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
Generating texture coordinates procedurally as a function of local data values to threshold geometry, using a texture map with two entries (fully transparent and fully opaque) [S1, book].
1. Create a texture map with two entries: transparent (alpha=0) and opaque (alpha=1) [S1, book].
2. For each vertex/pixel, evaluate local data value [S1, book].
3. If data value < threshold, set texture coordinate to index into transparent portion [S1, book].
4. If data value >= threshold, set texture coordinate to index into opaque portion [S1, book].
Special Texture Map: Two entries. Entry 1: Fully transparent (alpha=0). Entry 2: Fully opaque (alpha=1) [S1, book].

### On-the-Fly Interpolation with Register Combiners
An implementation using the stack-of-textures approach that overcomes undersampling problems at off-angles by interpolating intermediate slices on-the-fly using register combiners in the fragment shader [S3, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** The implementation using register combiners for on-the-fly interpolation can perform fully-shaded semitransparent and iso-surface volume rendering at 1-4 frames per second for $256^3$ volumes, using an NVidia GeForce3 [S3, book].
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Supports interactivity in video games with low polygon counts [S1, book].
*   **Limitations:** Requires power-of-two dimensions for many systems; potential for gross errors if hardware precision is low; undersampling problems at off-angles if not handled (e.g., via on-the-fly interpolation) [S1, book][S3, book].
*   **When to use:** When optimizing for older graphics hardware; when interactivity is prioritized over mathematical accuracy of interpolation [S1, book].
*   **When not to use:** Not given in the sources. [G]

## Background
The technique of texture mapping was introduced as a way to add detail to an image without requiring modeling detail, effectively pasting a picture onto the surface of an object [S1, book]. In the context of volume rendering, the first implementation of commodity GPUs for volume rendering using the stack-of-textures approach was published by Rezk-Salama et al., who used 2D textures because 3D texturing was not supported at that time [S3, book]. The `vzTMRenderAction` class is part of a graphics library ecosystem utilizing `vz`-prefixed nodes, as indicated by the documentation style and VRML-like structure [S2].

## Sources
[S1] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S2] Chapter 2. Getting Started, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch02.html, fetched 2026-10-30
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
