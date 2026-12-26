# Plane-based Clipping
## Overview
Plane-based clipping is a cropping technique that restricts volume visualization using one or more arbitrary planes, allowing for cutaway views and interior reveals that axis-aligned cropping cannot provide [G]. It sets itself apart from [Cropping](1648-cropping.md) by supporting arbitrary orientations and complex cutaways rather than just rectilinear slabs [G], and from [Variance Clipping](1970-variance-clipping.md) by operating on geometric position rather than statistical variance [G].
## Shared principles
Plane-based clipping defines a half-space or slab using a plane equation $Ax + By + Cz - D = 0$, where $(A, B, C)$ is the normal vector and $D$ is the distance from the origin [G]. Visibility is determined by the signed distance of a sample point $\mathbf{x} = (x, y, z)$ to the plane: $D_{\text{voxel}} = \text{dot}(\mathbf{x}, \mathbf{n}) - D$ [G]. If the distance is negative (or outside a defined slab), the sample is suppressed [G]. Implementation typically involves calculating this distance in the rendering pipeline (vertex, fragment, or ray-casting step) and modulating opacity or discarding samples [G].
## Subtopics

### [Clipping plane for volume suppression](887-clipping-plane-for-volume-suppression.md)
Removes specific regions to reveal interior structures or resolve occlusion using arbitrary planes, often with a smooth transition falloff. Choose this for complex cutaways or when smooth blending between visible and suppressed regions is required.

### [Dynamic Clipping in Volume Rendering](7498-dynamic-clipping-in-volume-rendering.md)
Allows interactive resizing of an axis-aligned bounding box via controller or widget manipulation. Choose this for intuitive, real-time exploration of internal structures without manual dataset editing.

### [Clipping Plane Rendering](16913-clipping-plane-rendering.md)
Restricts visualization to a single, opaque, user-specified planar cross-section. Choose this for precise inspection of internal structures at a specific depth or orientation.

### Clipping Planes Renderer
#### definition
- A feature allowing users to view different anatomical planes (sagittal, transverse, coronal) by selecting them via a virtual laser from the Oculus Touch controller and moving along provided axes [S1].
#### parameter
- Anatomical Planes: Sagittal (left-to-right), Transverse (top-to-bottom), Coronal (front-to-back) [S1].

### 3D Geometry Extension
#### definition
- Extends the 2D lens magnification to 3D space by stacking or extruding the lens geometry along the depth axis [S2].
#### step
- Extrude the 2D lens polygon into a 3D volume. Apply magnification to voxels/pixels within the extruded volume. Handle depth sorting and blending for overlapping regions [S2].
#### parameter
- extrusion_depth: depth extent of the 3D lens volume; typical value: matches the volume thickness or user-defined [S2].

## Background
Plane-based clipping has evolved to support interactive VR interfaces using controllers like the Oculus Touch [S1] and hardware-accelerated fragment shader clipping [G]. It is used in medical imaging for viewing specific anatomical planes [S1] and in scientific visualization for exploring internal structures [G].
## Sources
[S1] Real-time Volume Rendering Interaction in Virtual Reality, https://doi.org/10.14716/ijtech.v10i7.3259, fetched 2026-10-26
[S2] A magnification lens for interactive volume visualization, https://doi.org/10.1109/pccga.2001.962877, fetched 2026-10-26
