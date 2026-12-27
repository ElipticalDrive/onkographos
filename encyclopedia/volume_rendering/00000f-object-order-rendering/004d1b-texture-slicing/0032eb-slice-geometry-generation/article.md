# Slice Geometry Generation
Also called: Proxy Geometry Generation, Polygon Tessellation, Slice Mesh Generation

## Overview
Slice Geometry Generation is the procedural step in texture-based volume rendering that converts abstract slicing planes into explicit rasterizable polygon meshes (proxy geometry) [S1, unofficial]. It solves the problem of mapping continuous volumetric data onto discrete graphics hardware primitives by calculating the intersection of slicing planes with the volume's bounding box and tessellating these intersections into triangles [S1, unofficial]. It differs from its parent [Texture slicing](25-texture-slicing.md) by focusing specifically on the geometric construction phase rather than the compositing or sampling phases, and from [MC Slicing](15782-mc-slicing.md) by generating planar cross-sections rather than isosurfaces.

## Shared principles
The texture slicing family shares the following mechanism, terms, and mathematical foundations:

1.  **Proxy Geometry:** The volume is intersected by a series of parallel planes. These planes are represented as geometric primitives (typically quads, triangles, or triangle strips) in screen space or object space [G]. The geometry represents the "cut" through the volume [G].
2.  **Intersection Computation:** The core algorithm involves calculating the intersection points between the slicing plane and the volume's bounding box [G]. For bounding box approaches, this involves solving line-plane intersection equations [G].
3.  **Polygon Tessellation:** The resulting intersection points are sorted and tessellated into triangles or triangle fans suitable for rasterization [S1, unofficial]. Sorting is often done by projecting points onto a 2D plane and computing a pseudo-angle to avoid trigonometric functions [G].
4.  **Texture Mapping:** The generated polygons are textured using the volume data [G]. Texture coordinates are specified at the polygon corners and interpolated across the plane by the graphics hardware to sample the scalar field [G].
5.  **Hardware Compositing:** The fragments are composited into the frame buffer using hardware-supported alpha blending [G]. The standard blending equation is:
    $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
    where $C_{src}$ and $A_{src}$ are the color and opacity from the texture sample, and $C_{dest}$ is the current frame buffer color [G]. This implements the discrete volume rendering integral when slices are processed in correct depth order [G].
6.  **Depth Ordering:** To ensure correct transparency, slices must be rendered in back-to-front (or front-to-back with appropriate blending) order relative to the viewer [S1, unofficial].

## Subtopics

### [Plane Slicing](845-plane-slicing.md)
Plane Slicing approximates a 3D scalar field by slicing volumetric cells into polygons on evenly spaced planes perpendicular to the X, Y, and Z axes, then rendering these polygons using graphics hardware. It solves the problem of rendering unstructured or curvilinear grids on standard rasterization pipelines by converting complex cell geometries into a set of planar primitives. It differs from its parent [Slice Geometry Generation](6883-slice-geometry-generation.md) by specifically generating geometry on a fixed, regular grid of axes rather than arbitrary cut-planes, and from [MC Slicing](15782-mc-slicing.md) by relying on pre-computed axis-aligned slices rather than dynamic isosurface extraction.

### [GPU-based Cut-off Slice Generation](948-gpu-based-cut-off-slice-generation.md)
GPU-based Cut-off Slice Generation is an object-order volume rendering technique that computes the intersection polygons between a series of parallel slicing planes and the volume's bounding box entirely on the GPU using vertex shaders. It solves the performance bottleneck of CPU-side geometric intersection calculations by offloading the generation of proxy geometry (polygon meshes) to the graphics pipeline. Unlike texture-based slicing which samples a 3D texture directly, this method generates explicit geometry that can be rendered using standard triangle pipelines. It sets itself apart from sibling methods by explicitly handling the vertex duplication and sorting required to output valid polygons from a fixed-vertex vertex shader.

### [Sliced Volume Rendering](3568-sliced-volume-rendering.md)
Sliced Volume Rendering is a technique that renders volumetric data by dynamically generating $N$ viewport-aligned slice geometries on the fly, which are then rendered using a user-specified GLSL program. It solves the problem of real-time volume visualization with complex lighting and transfer functions by decoupling the geometry generation from the rendering pipeline, allowing for per-pixel lighting calculations (up to 4 lights) and dynamic transfer functions. It builds on [Texture slicing](25-texture-slicing.md) [G]. It differs from standard texture slicing by explicitly generating slice geometry for an Actor rather than relying solely on fixed-function texture mapping, and it differs from [Plane Slicing](845-plane-slicing.md) by automatically aligning slices to the camera viewport to maintain consistent sampling density regardless of viewing angle.

### [Perpendicular Slice Extraction Geometry](7503-perpendicular-slice-extraction-geometry.md)
Perpendicular Slice Extraction Geometry computes the geometric properties and access mapping for a 2D slice perpendicular to one of the principal axes (x, y, or z) at a given RAS coordinate index. It calculates the plane matrix, slice dimensions, spacings, and direction vectors in IJK space, returning a `sliceAccess` function to map 2D slice coordinates to 3D volume data indices. It is distinguished from [Plane Slicing](845-plane-slicing.md) by its explicit handling of RAS-to-IJK transformations and axis-aligned constraints, and from [GPU-based Cut-off Slice Generation](948-gpu-based-cut-off-slice-generation.md) by performing the geometry calculation on the CPU to prepare data structures for rendering.

### [Radial Slice Mesh Generation](13507-radial-slice-mesh-generation.md)
Radial Slice Mesh Generation creates a mesh of quadrilaterals representing 2D screens rotating through a volumetric volume for slice-scanning display simulation. It differs from its siblings by generating geometry for a continuous rotational sweep rather than static planar cuts or arbitrary directional slices. It builds on [Texture slicing](25-texture-slicing.md) [G].

### [Arbitrary Direction Mesh Slicing](17809-arbitrary-direction-mesh-slicing.md)
Arbitrary Direction Mesh Slicing generates cross-sectional slices from a 3D surface mesh by intersecting mesh edges with a user-defined plane. It solves the problem of collecting unlimited cross-sections for machine learning training data in medical diagnosis by allowing arbitrary slice orientations. Unlike fixed-grid texture slicing, this method explicitly constructs a local coordinate system for the cutting plane by rotating the mesh, allowing for publication-quality plots of complex, misaligned structures.

#### Proxy Geometry Generation

### definition
- [S1, unofficial] The intermediate step of breaking down determined slice planes into rendering pipeline primitives (specifically triangle fans) before texturing occurs.

### comparison
- [S1, unofficial] Uses triangle fans instead of triangle strips because DirectX does not support polygons as graphic primitives, making triangle fans the common denominator between OpenGL and DirectX for this specific implementation.

#### Plane Cutting and Slicing

### step
- [S2, unofficial] If `hasCuttingPlane` is true and visualization is not `SLICE_VIS_NONE`, set `sliceParams.type` to `SLICE_PLANE_CUT` for cross-section or `SLICE_PLANE` otherwise.
- [S2, unofficial] Extract cutting plane normal. If `flipCrossSection` is true and `normal.y() < -1e-6`, negate normal. Else if `flipCrossSection` is false and `normal.y() > 1e-6`, negate normal. This ensures consistent normal orientation relative to the Y-axis.
- [S2, unofficial] Populate `sliceParams.params[0..2]` with cut point coordinates and `params[3..5]` with normal vector components. If no cutting plane, set `type = SLICE_NONE`.

### parameter
- [S2, unofficial] `flipCrossSection`: Boolean toggle for normal flipping behavior during cross-section visualization.

### layout
- [S2, unofficial] `slice_params` struct: `int type` (SLICE_NONE=-1, SLICE_PLANE=0, SLICE_PLANE_CUT=1), `float params[6]` storing plane point (x,y,z) and normal (nx,ny,nz).

### pitfall
- [S2, unofficial] The normal flipping logic uses a threshold of `1e-6` on the Y component. If the normal is nearly parallel to the Y-axis, the flip condition may trigger unexpectedly or fail to correct orientation.

## Background
The concept of proxy geometry generation in volume rendering emerged with the need to leverage standard rasterization pipelines for volumetric data [G]. Early implementations, such as those described in the thesis on real-time volumetric rendering of fire, identified that graphics pipelines (OpenGL and DirectX) operate on primitives like points, lines, and triangles [S1, unofficial]. Because DirectX did not support polygons as graphic primitives, triangle fans were selected as the common denominator for triangulating slice intersections [S1, unofficial]. This approach allowed for the conversion of continuous volume intersections into discrete, renderable meshes [G]. The technique has been implemented on GPUs for performance [S2, unofficial] and supports arbitrary direction slicing for medical visualization [S1, unofficial].

## Sources
[S1] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S2] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
