# Hybrid and Mixed Geometry

Also called: Hybrid ray-volume rendering

## Overview
Hybrid and Mixed Geometry rendering combines polygonal geometry with volumetric data in a single image, solving the problem of displaying scale, grids, or other polygon-defined objects over, behind, and through volume data [S2]. It distinguishes itself from pure ray casting by explicitly handling the occlusion and attenuation between discrete geometric surfaces and continuous volumetric samples, often using adaptive supersampling or 3D scan-conversion to manage aliasing at polygon boundaries [S3, unofficial].

## Shared principles
The family relies on the decomposition of the 3D scene into two distinct data types: a volumetric dataset and a set of polygonal primitives [G]. The core mechanism involves:

1.  **Depth Sorting**: All contributions—volume samples (slabs) and polygon intersections—must be sorted in depth order (typically front-to-back) relative to the camera to ensure correct alpha compositing [G].
2.  **Attenuation Handling**: When a ray intersects a polygon within a volumetric slab, the volume's opacity is split into front and back portions based on the intersection depth, using exponential attenuation models [G].
3.  **Compositing**: Color and opacity from both sources are combined using the standard over operator, ensuring that opaque geometry blocks volume behind it, while translucent volume attenuates geometry behind it [G].

## Subtopics

### [Hybrid Volume Rendering](2308-hybrid-volume-rendering.md)
Hybrid volume rendering visualizes polygonal geometry and volumetric data in a single image by compositing them in depth-sorted order. It solves the problem of displaying scale, grids, or other polygon-defined objects over, behind, and through volume data [G]. It distinguishes itself from pure ray casting by explicitly handling the occlusion and attenuation between discrete geometric surfaces and continuous volumetric samples, often using adaptive supersampling or 3D scan-conversion to manage aliasing at polygon boundaries.

### [Cutter Geometry Rendering](11537-cutter-geometry-rendering.md)
Cutter Geometry Rendering restricts volume ray casting to the interior or exterior of a specified geometric object, effectively acting as a volumetric mask. It solves the problem of isolating specific regions of interest within a volume or excluding obstructing data without modifying the underlying voxel grid [G]. Builds on [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md), this method intersects viewing rays with a polygonal cutter object to determine valid sampling intervals. It differs from planar clipping by supporting arbitrary closed surfaces [G].

### [Hybrid Volume Rendering Scheme](16812-hybrid-volume-rendering-scheme.md)
The Hybrid Volume Rendering Scheme is a parallel volume rendering algorithm for unstructured grids that hybridizes object-order and image-order techniques to handle complex block boundaries, dramatic cell size variations, and camera-induced load imbalances. It solves the problem where traditional object-order or image-order techniques become highly inefficient due to uneven work distribution [G]. Unlike pure image-order or pure object-order approaches, this method manages these issues through phased processing that bounds the computation of each phase.

### [ABR Glyph-Volume Hybrid Visualization](18663-abr-glyph-volume-hybrid-visualization.md)
Artifact-Based Rendering (ABR) is a hybrid visualization technique for Diffusion-Tensor MRI (DT-MRI) data that combines volume rendering for anatomical context with sparsely sampled, texture-encoded glyphs and oriented ellipsoids to represent crossing fibers and microstructural parameters. It builds on [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md) by intermixing polygonal geometry and volumetric data in depth-sorted order. It solves the problem of occlusion in 3D representations of complex white matter by using a "magic lens" design. It differs from prior slice-based approaches by encoding fiber orientation via glyph texture variations instead of color.

### [Flow Volume Rendering](22566-flow-volume-rendering.md)
Flow Volume Rendering visualizes steady 3D vector fields by rendering a "flow volume"—the space swept by a generating polygon $P$ as it is advected by the flow velocity field. It solves the problem of efficiently visualizing phenomena like smoke or wind in steady flows without the computational cost of full-volume ray casting or the sorting overhead of standard polyhedron compositing. It is distinguished from its siblings by its specific use of the Shirley and Tuchman tetrahedron projection method to enable order-independent hardware compositing for constant-color tracers.

### [Image-order parallel volume rendering](23165-image-order-parallel-volume-rendering.md)
Image-order parallel volume rendering is a distributed rendering technique that decomposes the final image into non-overlapping spatial regions, assigning each region to a separate processor. It builds on [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md) by intermixing polygonal geometry and volumetric data, compositing them in depth-sorted order, and applying front-to-back alpha compositing [G]. Unlike object-order methods that distribute the volume dataset, this approach assigns distinct regions of screen space to each processor, allowing the resulting images to be combined without an ordered composition step.

### Image Based Rendering Assisted Volume Rendering
A technique that achieves interactive rendering by avoiding full volume rerendering per frame, instead computing arbitrary views from nearby prerendered images [S2]. It partitions the volume data using slab decomposition, volume renders each data slab to generate a set of prerendered source images, and then warps and blends images from the known prerendered views to synthesize what would be seen from an arbitrary new view [S2]. The total number of source images equals the number of data slabs created by the partitioning [S2]. This trades off the cost of prerendering slabs for interactive frame rates, eliminating the need to completely rerender the volume for every frame [S2].

### Mixing Geometry with Volume Slabs
A method to intermix opaque and translucent geometry with volumetric data by interlacing slab images [S3, unofficial]. For opaque polygons, the geometry is rendered into the framebuffer, then slab images are drawn with z-depth test to correctly occlude volume samples behind the geometry [S3, unofficial]. For translucent polygons, the polygons are drawn between each slab image in between texture mapping the individual slab images [S3, unofficial]. This ensures all contributing objects are composited in the correct order [S3, unofficial].

## Background
The concept of hybrid rendering has evolved to address the limitations of pure volume or pure geometry rendering [G]. Early implementations, such as those in PyMOL, introduced a `ray_volume` setting to blend OpenGL-rendered volumes with ray-traced non-volume objects, though this was limited to window-sized images and did not support headless mode [S1]. Parallel approaches, such as the [Hybrid Volume Rendering Scheme](16812-hybrid-volume-rendering-scheme.md), addressed memory and load-balancing issues in unstructured grid rendering by combining object-order and image-order techniques. More recent developments include [Flow Volume Rendering](22566-flow-volume-rendering.md), which uses geometric sweep volumes for order-independent compositing, and IBR-assisted methods that precompute slabs for interactive view synthesis [S2].

## Sources
[S1] Volume - PyMOL Wiki, https://pymolwiki.org/Volume, fetched 2026-10-29
[S2] Using High-Speed WANs and Network Data Caches to Enable Remote and Distributed Visualization, https://doi.org/10.5555/370049.370397, fetched 2026-10-26
[S3] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
