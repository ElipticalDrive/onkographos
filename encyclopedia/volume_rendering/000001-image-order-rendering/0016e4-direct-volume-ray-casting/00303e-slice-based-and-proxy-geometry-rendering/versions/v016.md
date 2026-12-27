# Slice-based and Proxy Geometry Rendering


## Overview
Slice-based and Proxy Geometry Rendering solves the problem of efficiently rendering volumetric data on standard graphics hardware by decomposing the 3D volume into a set of 2D planar slices treated as geometric primitives [G]. It sets itself apart from [Standard Ray Casting](12643-standard-ray-casting.md) by rasterizing explicit geometry rather than marching rays through 3D textures, and from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md) by rendering the entire volume interior rather than just isosurfaces [G].

## Shared principles
All slice-based and proxy geometry methods share the following core mechanism:

1.  **View-Aligned Slice Generation**: The volume is intersected by a series of parallel planes aligned with the camera view direction [S1, unofficial].
2.  **Polygon Construction**: The intersection of each slice plane with the volume bounding box defines a 2D polygonal proxy [S1, unofficial].
3.  **Texture Mapping**: Each vertex of the slice polygon is assigned fixed 3D texture coordinates that map directly to the volumetric data, which is stored as a 3D texture on the GPU [S1, unofficial].
4.  **Rasterization and Shading**: The polygons are rasterized front-to-back, and the 3D texture is sampled at the interpolated texture coordinates to retrieve the scalar value [S1, unofficial][G].
5.  **Classification and Blending**: The scalar value is mapped to color and opacity via a transfer function, and fragments are composited using standard alpha blending [G].
6.  **Sorting**: The slices must be explicitly constructed and sorted in depth order relative to the camera (typically back-to-front) to ensure correct compositing and avoid hidden surface artifacts [S1, unofficial].

## Subtopics

### [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md)
Computes the color and depth of a volumetric dataset by identifying a specific surface—typically an iso-surface where the scalar field equals a threshold value—and rendering that surface geometry. It sets itself apart by stopping at the first detected surface point, exposing the discrete nature of the volume data rather than smoothing it out. Choose it for visualizing well-defined boundaries in medical or scientific data, such as bone or skin surfaces.

### [Two-Pass Volume Rendering with Shadows](6520-two-pass-volume-rendering-with-shadows.md)
Renders volumetric shadows on the GPU by modifying proxy geometry slicing to render from both the eye and the light's point of view. It sets itself apart by computing light transmissivity in a dedicated pass, enabling interactive hard and translucent shadows without secondary raymarching. Choose it to improve depth perception and amplify surface structure.

### [Vector Icon Volume Rendering](7693-vector-icon-volume-rendering.md)
Integrates vector field visualization into scalar volume rendering by embedding small billboard images containing vector icons within the splat footprint of the volume rendering sheets. It sets itself apart by modifying the volume integral to include rendering of tiny cylinders within a small neighborhood of each sampling point, merging scalar and vector field visualization in a single compositing pass. Choose it for visualizing flow direction and magnitude within a volumetric scalar field.

### [Hybrid and Mixed Geometry](15423-hybrid-and-mixed-geometry.md)
Combines polygonal geometry with volumetric data in a single image, solving the problem of displaying scale, grids, or other polygon-defined objects over, behind, and through volume data. It sets itself apart by explicitly handling the occlusion and attenuation between discrete geometric surfaces and continuous volumetric samples. Choose it when displaying polygon-defined objects over or through volume data.

### [Proxy Geometry and Slicing](15424-proxy-geometry-and-slicing.md)
Approximates ray casting by intersecting the volume with a series of parallel planes aligned with the camera view, generating 2D polygonal proxies for each slice. It sets itself apart from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md) by rendering translucent layers rather than opaque surfaces, and from [Slicing Plane Volume Rendering](18772-slicing-plane-volume-rendering.md) by explicitly constructing and sorting proxy geometry per frame to ensure correct depth ordering for alpha blending. Choose it for efficient GPU-based volume rendering by avoiding per-ray intersection calculations.

### [Slicing Plane Volume Rendering](18772-slicing-plane-volume-rendering.md)
Decomposes a 3D density volume into a series of view-aligned 2D planes. It sets itself apart by explicitly generating geometric slice primitives rather than relying solely on ray-marching through a 3D texture, and uses planes strictly aligned to the camera view direction for every frame. Choose it for efficient hardware-accelerated volume visualization allowing complex lighting models to be applied per fragment.

### [Scanline-Based V-Buffer Algorithm](20969-scanline-based-v-buffer-algorithm.md)
Converts volumetric data into a set of polygons and uses a scanline-based approach with a V-Buffer (a linked list of polygons per pixel) to determine ray intersections and perform compositing. It sets itself apart by maintaining a linked list of all intersecting polygons for compositing rather than discarding depth-tested fragments, avoiding intensive pixel merging and strict back/front ordering constraints. Choose it for sequential volume rendering of converted volumetric triangles.

### [Perspective Viewpoint Support](23595-perspective-viewpoint-support.md)
Extends slice-based volume rendering from orthogonal to perspective projection by scaling rendered polygons according to a perspective transformation. It sets itself apart by ensuring that polygons closer to the viewpoint are rendered larger and those farther away are smaller, addressing the limitation of standard slice-based methods which typically yield an orthogonal view. Choose it when orthogonal slicing is insufficient and perspective depth is required.

### [Image-Based and Impostor Rendering](23795-image-based-and-impostor-rendering.md)
Decouples volume integration from interactive viewing by using pre-computed 2D image primitives [G]. It sets itself apart by replacing real-time ray casting with rasterized impostors, retaining full volumetric opacity rather than extracting a single isosurface [G]. Choose it when real-time ray casting is too costly and pre-computed impostors are acceptable [G].

### Template-Based Cut Plane Intersection
Use a 2D template to intersect each cut plane with the volume raster to expedite polygon production [S1, unofficial]. Compute the template once for a given view and volume raster resolution, then slide the template into the volume along the view ray [S1, unofficial]. Determine sample positions from look-up tables within the template [S1, unofficial]. Based on integer operations, it is expected to yield speed benefits over floating-point methods [S1, unofficial].

### One Polygon Per Voxel Generation
Generate one polygon for every voxel that the cut plane intersects [S1, unofficial]. Can likely be based on integer operations, potentially offering speed benefits over floating-point adaptive methods [S1, unofficial].

## Background
Not given in the sources. The approach adapts the number of polygons generated from each cut plane, allowing for adaptive sampling similar to ray-traced scenes [S1, unofficial]. It was developed to leverage the polygon rasterization capabilities of early graphics hardware for volume visualization [G].

## Sources
[S1] PDF Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
