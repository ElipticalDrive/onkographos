# Interaction and Selection Techniques
## Overview
Interaction and Selection Techniques modify the rendering pipeline or auxiliary buffers based on user input to inspect, modify, or annotate volumetric data [G]. They set themselves apart from pure rendering methods by integrating user input (mouse, haptic device, gaze) to drive ray-casting logic (e.g., skipping intersections, clipping volumes) or guide auxiliary operations (e.g., painting, selection buffers) [G].

## Shared principles
All methods in this family build on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G]. The fundamental interaction relies on the accurate determination of the ray-isosurface intersection point $\mathbf{p}$ and the surface normal $\mathbf{n} = \nabla f(\mathbf{p}) / \|\nabla f(\mathbf{p})\|$ [G]. Interaction is typically mapped from screen coordinates $(u, v)$ to world space via a viewing ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G]. The system identifies the specific voxel or geometric primitive intersected by the ray to associate user actions with data elements [G].

## Subtopics

### [Interactive Concave Volume Clipping via GPU Boolean Operations](3592-interactive-concave-volume-clipping-via-gpu-boolean-operatio.md)
This method displays inner structures of volumetric datasets by performing interactive concave volume clipping using Boolean operations (intersection, subtraction, union) implemented on the GPU, thereby avoiding the need for complex transfer function specification. It sets itself apart from sibling techniques like [Surface Peeling](7679-surface-peeling.md) by operating directly on the volume data via ray casting rather than peeling layers, and differs from [Direct Haptic Rendering of Isosurface by Intermediate Representation](8620-direct-haptic-rendering-of-isosurface-by-intermediate-repres.md) by focusing on visual clipping rather than haptic feedback generation [G]. The core mechanism builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md), utilizing the computed intersection positions and normals for shading and selection [G].

### [Surface Peeling](7679-surface-peeling.md)
Surface peeling is an interaction technique that exposes internal volumetric structures by skipping the first $N$ intersection points along rays within specific image plane regions, known as peeling windows. Unlike view-independent methods such as [Brain Peeling](13890-brain-peeling.md) which rely on precomputed distance fields, surface peeling is view-dependent and operates by accumulating intersection counts against a per-pixel threshold, allowing users to interactively select which occluded layer to visualize. It builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md), utilizing the computed intersection positions and normals for shading and selection [G].

### [Direct Haptic Rendering of Isosurface by Intermediate Representation](8620-direct-haptic-rendering-of-isosurface-by-intermediate-repres.md)
This method provides direct haptic rendering of implicit isosurfaces within volumetric data using a point-based haptic device, eliminating the need to extract polygonal meshes. It employs a virtual plane as an intermediate geometric representation to decouple the visual rendering process from the high-frequency haptic control loop, thereby maintaining stability and high servo rates for complex volumetric data. Unlike methods that approximate stiffness via density fields or require expensive gradient computations per loop, this approach uses a locally approximated tangential plane to compute interaction forces, offering a balance between computational efficiency and realistic contact sensation.

### [Surface Painting Mode with Normal Map Guidance](11220-surface-painting-mode-with-normal-map-guidance.md)
Surface Painting Mode is an interaction technique that allows users to paint volumetric envelopes by automatically overriding the brush tip's depth and orientation to match the underlying isosurface of a volumetric dataset. It solves the problem of manually aligning brush geometry with complex, curved internal structures by using a pre-computed normal map derived from ray casting. It differs from standard painting by decoupling the brush position from the surface geometry, and from clipping techniques by modifying the painted object's attributes rather than the view volume.

### [Selecting Occluders](14974-selecting-occluders.md)
Selecting Occluders is a technique used in differentiable volume rendering to identify the specific object responsible for a discontinuity (silhouette) when multiple surface intersections are detected within an integrand's support. It solves the problem of determining which intersection point's motion should drive the reparameterization of the rendering integral, ensuring that gradients flow correctly through the occluding geometry. Unlike methods that explicitly search for silhouette edges, this approach relies on local geometric heuristics derived from ray intersections, making it robust for high-depth complexity scenes.

### [Transparent Surface Picking](16504-transparent-surface-picking.md)
Transparent Surface Picking is a method for picking transparent polygonal surfaces analogous to WYSIWYP for DVR, by tracing a ray, accumulating opacities of hit polygons, and selecting the intersection with the largest opacity contribution. It differs from first-hit picking by evaluating the compositing contribution of each intersection rather than stopping at the nearest surface.

### Voxel Selection
- [S1, unofficial] An interaction technique to collect voxel IDs of isosurface intersections for user selection, leveraging accurate ray-traversal that identifies the exact intersecting voxel.
- [S1, unofficial] Assign a unique sequential ID to each voxel in the volume.
- [S1, unofficial] During rendering, store the ID of the voxel containing the ray-isosurface intersection into the Voxel ID Buffer.
- [S1, unofficial] On user mouse click/drag, collect the corresponding voxel IDs from the buffer.
- [S1, unofficial] Voxel ID Buffer: A buffer storing the unique sequential ID of the voxel containing the intersection point for each ray/pixel.

### Topology-controlled Transfer Function UI
- [S2] To select a topological zone in a rendered image, project a ray through the data from the pixel.
- [S2] Select the first 'visible' topological zone by evaluating the volume rendering integral for the ray and finding the first sample with opacity above a threshold.
- [S2] Use the fully augmented contour tree to determine the topological zone to which the selected sample (from ray) or pixel (from slice) belongs.
- [S2] Display the contour tree in two representations: a TOPORRERY view (3D radial layout where height corresponds to function value) and a traditional 2D view (y-coordinate corresponds to function value).
- [S2] Include a vertical transfer function editor next to the contour tree interface.
- [S2] Link the y-coordinates of the contour tree interface and the transfer function editor to provide contextual topological information.
- [S2] For volume-rendered data with multiple layers, ray casting visibility is not straightforward.
- [S2] Provide a slice view as an alternative where the user selects the topological zone's intersection with that slice.

### Surface from circles
- [S3] A user interaction technique where users form 3D surfaces using circles with varying centers and radii, tracked via hand joints.
- [S3] Track only two joints: the left-hand tip and the right-hand tip.
- [S3] Assume the left-hand tip is always in the viewing plane.
- [S3] Project the right-hand tip to the viewing plane to define the circle geometry.

### 3D Pointer Ray Tracing
- [S4] A ray-casting interaction technique used to select specific structures in a 3D virtual reality scene by projecting a ray from the user's viewpoint to the isosurface geometry.
- [S4] 1. Use the user's eye centre point as the ray source origin.
- [S4] 2. Perform ray tracing into the scene.
- [S4] 3. Detect collision with an isosurface structure.
- [S4] 4. Render a green sphere at the exact collision point to indicate selection.
- [S4] Eye centre point: The origin coordinates for the selection ray, derived from the user's head-mounted display or camera rig.

## Background
The concept of "explicit scene exploration" through accurate ray-traversal and ray-isosurface intersection search was formalized to support intuitive interaction tools like voxel selection for segmentation [S1, unofficial]. Early implementations focused on collecting voxel IDs for seed selection in medical datasets [S1, unofficial]. Subsequent developments introduced view-dependent peeling to expose internal layers [S1, unofficial], haptic feedback loops using intermediate virtual planes for stable contact [S1, unofficial], and differentiable rendering techniques for selecting occluders in gradient-based optimization [S1, unofficial]. Topology-controlled interfaces linked contour trees with transfer functions to allow selection based on topological zones [S2]. Natural user interaction (NUI) systems incorporated hand tracking for surface formation [S3] and eye-tracking for 3D pointer selection in VR [S4].

## Sources
[S1] Efficient and Effective Volume Visualization with Enhanced Isosurface Rendering, https://doi.org/10.48550/arxiv.1202.5360, fetched 2026-10-26 (unofficial)
[S2] Topology-Controlled Volume Rendering, https://doi.org/10.1109/tvcg.2007.47, fetched 2026-10-27
[S3] A VR-based volumetric medical image segmentation and visualization system with natural human interaction, https://doi.org/10.1007/s10055-021-00577-4, fetched 2026-10-26
[S4] Immersive Isosurface Visualisation for Engineering Datasets, https://doi.org/10.1109/bdva.2017.8114624, fetched 2026-10-26
