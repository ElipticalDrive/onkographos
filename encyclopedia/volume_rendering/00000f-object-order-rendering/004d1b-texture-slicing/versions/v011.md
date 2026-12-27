# Texture slicing


## Overview
Texture slicing is a hardware-accelerated direct volume rendering technique that maps volumetric data into 3D (or stacked 2D) textures and renders the volume by intersecting it with a series of parallel planes (slices) [S1, unofficial][S5, book][S8, unofficial]. These slices are rasterized as textured proxy geometry and composited back-to-front using the graphics hardware's alpha blending unit [S1, unofficial][S4, book][S6]. It solves the performance bottleneck of software-based ray casting by leveraging the GPU's hardware-accelerated texture sampling and alpha compositing capabilities [S1, unofficial][S6]. It sets itself apart from [Splatting](23-splatting.md) by using planar proxy geometry rather than point-based kernels, and from [Shear-warp](24-shear-warp.md) by typically relying on view-aligned or arbitrary slicing planes without requiring a shear transform to align with the volume axes [S4, book][S5, book].

## Shared principles
The texture slicing family shares the following mechanism, terms, and mathematical foundations:

1.  **Proxy Geometry:** The volume is intersected by a series of parallel planes. These planes are represented as geometric primitives (typically quads or clipped polygons) in screen space or object space [G]. The geometry represents the "cut" through the volume [G].
2.  **Intersection Computation:** The core algorithm involves calculating the intersection points between the slicing plane and the volume's bounding box [G]. For bounding box approaches, this involves solving line-plane intersection equations [G].
3.  **Polygon Construction:** The proxy geometry typically consists of simple quads or clipped polygons representing the intersection of slicing planes with the volume's bounding box [S1, unofficial][S5, book].
4.  **Texture Mapping:** The generated polygons are textured using the volume data [G]. Texture coordinates are specified at the polygon corners and interpolated across the plane by the graphics hardware to sample the scalar field [S1, unofficial].
5.  **Hardware Compositing:** The fragments are composited into the frame buffer using hardware-supported alpha blending [G]. The standard blending equation is:
    $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
    where $C_{src}$ and $A_{src}$ are the color and opacity from the texture sample, and $C_{dest}$ is the current frame buffer color [G]. This implements the discrete volume rendering integral when slices are processed in correct depth order [G].
6.  **Depth Ordering:** To ensure correct transparency, slices must be rendered in back-to-front (or front-to-back with appropriate blending) order relative to the viewer [S1, unofficial].

## Subtopics

### [View-Aligned Slicing with 3D Textures](870-view-aligned-slicing-with-3d-textures.md)
View-Aligned Slicing with 3D Textures is a direct volume rendering method that stores the entire dataset in a single 3D texture and rasterizes a stack of proxy polygons parallel to the image plane (view-aligned) to sample it. It solves the sampling artifacts and orientation limitations of axis-aligned 2D texture slicing by ensuring constant Euclidean distance between slices along any light ray, regardless of viewing angle. Unlike [Shear-warp](24-shear-warp.md), which aligns slices with the volume axes and applies a shear transform, this method keeps planes parallel to the projection plane, avoiding shear-warp's rotation artifacts and supporting perspective projection without performance degradation.

### [Alpha Dithering via Texture Map](888-alpha-dithering-via-texture-map.md)
Alpha dithering via texture map is a technique to overcome quantization artifacts in 8-bit color components by customizing the final quantization step of the alpha component using pseudo-random rounding. It expands the range of allowable opacity values on graphics hardware that uses only 8 bits per channel, addressing the issue where very low per-slice opacities become too small to register as slice density increases. It sets itself apart from standard alpha blending by introducing a stochastic rounding mechanism at the fragment shader level, rather than relying on fixed-function hardware quantization.

### [Half-angle slicing](1255-half-angle-slicing.md)
Half-angle slicing is a two-pass per-slice rendering technique that synchronizes the slicing axis with the illumination computation to integrate volumetric lighting, including hard shadows and indirect scattering, within interactive applications. It solves the problem of computing accurate volumetric shadows without the memory overhead of pre-computed 3D shadow maps by orienting slice planes perpendicular to the half-angle vector between the eye and light directions. This orientation allows a single slice to be rendered from both the observer's and the light source's viewpoints, decoupling light transport from data volume resolution. Unlike standard view-aligned slicing, it minimizes the number of slices required to resolve lighting details such as specular highlights and avoids attenuation leakage artifacts common in 2D shadow buffer approaches.

### [2D Volume Cross-Section Rendering](1764-2d-volume-cross-section-rendering.md)
2D Volume Cross-Section Rendering (also known as Multi-Planar Reconstruction or MPR) extracts a single 2D planar slice from a 3D volumetric dataset to visualize internal structures in arbitrary orientations, such as axial, coronal, sagittal, or oblique planes. Unlike direct volume rendering which composites depth information, this method treats the slice as a 2D image where voxels are mapped to intensity or color based on a transfer function, window/level settings, or segmentation labels. It sets itself apart from siblings like [View-Aligned Slicing with 3D Textures](870-view-aligned-slicing-with-3d-textures.md) by explicitly defining a geometric cut plane (often orthogonal to axes) and resampling the volume data onto that plane, rather than projecting the entire volume along view rays.

### [Blend Method](3390-blend-method.md)
The Blend Method is a texture-based volume rendering technique that offloads the compositing operation to graphics hardware by resampling volume slices parallel to the image plane into a frame buffer and using the hardware's blending unit (specifically the "over" operator) to composite them. It differs from the Planes method, which performs compositing in software on the CPU, by leveraging hardware acceleration for the accumulation step, making it significantly faster for fully translucent volumes where rays rarely reach full opacity.

### [Spherical Coordinate Volume Rendering](5664-spherical-coordinate-volume-rendering.md)
Spherical Coordinate Volume Rendering is a volume ray casting technique designed to render radar or atmospheric data directly in spherical coordinates, eliminating the need for preprocessing or resampling to a uniform Cartesian grid. It solves the accuracy loss and memory trade-offs associated with Cartesian resampling or the geometric gaps left by textured conic surface approximations.

### [Slice Polygon Computation (3D Texture)](5680-slice-polygon-computation-3d-texture.md)
Slice Polygon Computation (3D Texture) is a texture-based volume rendering method that generates proxy geometry by intersecting slicing planes with the volume's bounding box, then mapping the resulting polygons using 3D texture coordinates. It differs from the alternative approach of storing data as 2D texture slices, which uses pre-aligned rectangular proxy polygons, by dynamically computing arbitrary slice polygons and relying on 3D texture lookups.

### [Slice Geometry Generation](6883-slice-geometry-generation.md)
Slice Geometry Generation is the procedural step in texture-based volume rendering that converts abstract slicing planes into explicit rasterizable polygon meshes (proxy geometry). It solves the problem of mapping continuous volumetric data onto discrete graphics hardware primitives by calculating the intersection of slicing planes with the volume's bounding box and tessellating these intersections into triangles. It differs from its parent [Texture slicing](25-texture-slicing.md) by focusing specifically on the geometric construction phase rather than the compositing or sampling phases, and from [MC Slicing](15782-mc-slicing.md) by generating planar cross-sections rather than isosurfaces.

### [Alpha Texturing (Billboarding)](10768-alpha-texturing-billboarding.md)
Alpha Texturing (Billboarding) renders complex, high-frequency geometry (such as vegetation) as simple 2D primitives (rectangles) textured with RGBA maps, where the alpha channel defines visibility. It replaces explicit 3D polygonal modeling with 2D proxy geometry and static texture masks [G].

### [Vegetation-Specific Slicing](11648-vegetation-specific-slicing.md)
Vegetation-Specific Slicing is a family of texture slicing techniques optimized for rendering complex, sparse vegetation structures by exploiting geometric regularity and human perception limits. It solves the problem of high geometric complexity in traditional polygon-based rendering by replacing sparse foliage (twigs, leaves) with alpha-blended planar slices while retaining mesh-based rendering for solid parts (trunks, limbs). It sets itself apart from general texture slicing by using image-based slice representations for sparse geometry and view-dependent blending between multiple slicings.

### [Octree Rendering based on Texture-Slicing](13223-octree-rendering-based-on-texture-slicing.md)
This method renders large-scale volumetric data by combining an octree data structure with GPU-based texture slicing. It addresses the memory and performance constraints of large datasets by using levels of detail (LOD) and out-of-core texture management. It differs from standard texture slicing by explicitly managing resolution adaptation and opacity correction to maintain visual consistency across different LOD levels.

### [WebGL Volume Ray Casting (Slice Tiling)](17251-webgl-volume-ray-casting-slice-tiling.md)
WebGL Volume Ray Casting (Slice Tiling) is a direct volume rendering method adapted for web browsers that replaces native 3D volume textures with a 2D tiling map of volume slices to simulate 3D data while preserving tri-linear interpolation. It solves the problem of rendering volumetric data in environments lacking hardware support for 3D textures by running entirely on the client side, leveraging the GPU's accelerated graphics pipeline while avoiding server-side rendering overhead.

### [3D Texture Slicing](22846-3d-texture-slicing.md)
3D Texture Slicing is a family of object-order volume rendering techniques that render volumetric data by intersecting the volume with a series of parallel planes (slices) and rasterizing these slices as textured polygons [G]. It solves the problem of efficiently rendering continuous volumetric fields by leveraging the graphics hardware's native 3D texture sampling and alpha compositing capabilities, avoiding the computational overhead of per-fragment ray marching [G]. It sets itself apart from sibling methods like [View-Aligned Slicing with 3D Textures](870-view-aligned-slicing-with-3d-textures.md) by typically using fixed or view-independent slicing planes relative to the proxy geometry, and from [Half-angle slicing](1255-half-angle-slicing.md) by not explicitly optimizing slice orientation to minimize aliasing through half-angle constraints [G].

### [Slice-by-slice processing](24567-slice-by-slice-processing.md)
Slice-by-slice processing reorders ray casting computation to process volume data one horizontal slice (or slab) at a time, rather than marching along individual rays from the camera [G]. It solves the memory bottleneck of traditional ray casting by ensuring that only the necessary volume data for the current slice is loaded into memory, making it suitable for large datasets that exceed available RAM [G]. Unlike [Texture slicing](25-texture-slicing.md), which rasterizes proxy geometry to leverage hardware blending, some variants perform explicit ray marching and compositing in software, maintaining precise control over the integration order and sample values [G].

### Image-Aligned Kernel-Slicing
Image-Aligned Kernel-Slicing is a technique proposed by Mueller and Crawfis to avoid popping artifacts when slice direction changes, using image-aligned kernel-slicing and traversal order [S9, unofficial]. Slice-based compositing introduces popping artifacts when the slice direction suddenly changes [S9, unofficial]. The GPU implementation of image-aligned kernel-slicing has high computational cost and needs future investigation [S9, unofficial].

### Spherical Slicing
Spherical Slicing provides a more accurate visualization in perspective projection compared to planar slicing, especially when the observer is very close to the model [S10]. Polygonization may become the performance bottleneck in spherical slicing [S10]. Using a parallel algorithm for polygonization on multiple processors helps maintain performance levels [S10].

### Schpok et al. Slice-Based Volume Rendering
Schpok et al. Slice-Based Volume Rendering is a method achieving interactive rendering rates through slice-based volume rendering using both CPU and GPU (shaders) [S11]. It divides noise into several octaves, which are stored as GPU textures, and generates transformation matrices corresponding to each octave on the CPU [S11]. User-tunable parameters include opacity and sharpness via a UI [S11].

### Back-to-Front Slice Rendering
Back-to-Front Slice Rendering is a rendering technique that processes the volume using view-perpendicular slices ordered back-to-front to correctly incorporate transparency [S12, unofficial]. It generates view-perpendicular slices through the volume, orders them from back to front relative to the camera, uses a fragment program to evaluate the transfer function for each slice, and accumulates colors based on transparency [S12, unofficial].

### 3D Slicer Volume Rendering
3D Slicer Volume Rendering is a technique for examining volume data with distinct boundaries and structures (such as neighborhoods to bones) by slicing through the volume to acquire information at each point [S13]. It optionally extracts a tetrahedral or triangle mesh from the data to render it as a solid object to study curvature, topology, and other physical features [S13]. It is useful for examining volume data with more distinct boundaries and structures [S13].

### Per-slice Alpha Modulation via Vertex Color
Per-slice Alpha Modulation via Vertex Color is a technique to dynamically change the alpha value of volume rendering slices based on camera orientation or other events by modulating the texture's alpha channel with a vertex color, avoiding the need to re-upload texture data to the GPU [S14, unofficial]. It creates slices on the CPU, sets the current OpenGL color using `glColor4f` specifying an alpha component $\le 1.0$, sets the texture environment mode to `GL_MODULATE`, and renders the slices so the texture color value is multiplied by the current color value [S14, unofficial]. This method requires the slices to be axis-aligned and created on the CPU, and relies on fixed-function pipeline features (`glColor4f`, `glTexEnv`), which are deprecated in modern OpenGL [S14, unofficial].

## Background
Texture slicing was first described by Wilson et al. in 1994 as a method using hardware-assisted 3D texture mapping for direct volume rendering [S1, unofficial]. The method maps voxels through classification functions into RGBA values, stores them in a 3D texture map, and slices the volume with parallel planes textured and composited back-to-front [S1, unofficial]. The major advantage is that specialized texture hardware performs slice rendering and compositing very quickly, with little additional overhead for scales, translations, rotations, and perspective projections [S1, unofficial]. However, 3D texturing hardware was not widely available in 1994, nor was texture memory very large [S1, unofficial]. The prediction that 3D texture mapping in hardware would become common was fulfilled by the NVIDIA GeForce3 family released in 2001 [S1, unofficial].

In 1998, Rüdiger Westermann and Thomas Ertl marked an early shift by leveraging graphics hardware for texture-based slicing [S3, unofficial]. Early graphics boards only supported 2D textures, requiring volumetric data to be represented as stacks of 2D images and axis-aligned quadrilaterals as proxy geometry [S5, book]. To improve efficiency, data could be replicated in three axis directions, increasing memory usage but allowing quick construction of geometry for the axis most aligned with the viewpoint [S5, book]. The advent of 3D texturing capabilities allowed proxy geometry consisting of parallel polygons orthogonal to the viewing direction [S5, book].

Texture slicing is faster than software-based direct volume rendering but less flexible, as it is constrained by hardware architecture limitations [S1, unofficial]. Object-space approaches like texture slicing are fast and efficient for modern graphics processors, making them the choice for interactivity, but advanced effects like shadows are harder to achieve than with ray-casters [S5, book]. Texture slicing is trivial to implement on GPUs because each slice computation becomes a single hardware API call; GPUs handle cache coherency, trilinear interpolation, and alpha compositing natively in hardware [S6].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] khizarsiddiqui/Volume-Rendering, https://github.com/khizarsiddiqui/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] Implementing volume rendering using 3D texture slicing - OpenGL - Build ..., https://www.oreilly.com/library/view/opengl-build/9781788296724/ch07s02.html, fetched 2026-10-27 (book)
[S5] PDF Direct Volume Rendering, https://www.sci.utah.edu/~stevec/classes/cs5630/dvr.pdf, fetched 2026-10-27 (book)
[S6] Direct Volume Rendering: A 3D Plotting Technique for ..., https://www.sci.utah.edu/~cscheid/pubs/dvr.pdf, fetched 2026-10-27
[S7] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)
[S8] What is Volumetric Rendering?, https://gamedev.stackexchange.com/questions/54949, fetched 2026-10-30 (unofficial)
[S9] Hardwareaccelerated adaptive ewa volume splatting, https://core.ac.uk/works/16783031, fetched 2026-10-28 (unofficial)
[S10] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S11] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S12] Volume visualization of multiple alignment of genomic DNA, https://digital.library.unt.edu/ark:/67531/metadc780327/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S13] More on Volume Rendering, https://www.heavy.ai/technical-glossary/volume-rendering, fetched 2026-10-28
[S14] Changing Alpha value on fly for a 3D RGBA texture, https://stackoverflow.com/questions/360238/changing-alpha-value-on-fly-for-a-3d-rgba-texture, fetched 2026-10-27 (unofficial)
