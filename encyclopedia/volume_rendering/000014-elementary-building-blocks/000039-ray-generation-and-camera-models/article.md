# Ray generation and camera models


## Overview
Ray generation and camera models define the geometric mapping from discrete pixel coordinates or light source positions to continuous 3D rays (origin $\mathbf{o}$ and direction $\mathbf{d}$) that traverse a volume or scene [G]. This family solves the problem of translating camera parameters (intrinsics, extrinsics, projection type) into a set of rays suitable for volume integration or intersection testing [G]. It sets itself apart from downstream integration methods (like [Ray Casting](6080-ray-casting.md)) by focusing exclusively on the geometric definition and sampling distribution of the rays themselves, rather than the accumulation of radiance or density along them [G].

## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].
**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].
**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].

## Subtopics

### [Sky Gradient](1262-sky-gradient.md)
Generates a dynamic sky background for raymarched scenes by interpolating between a horizon color and a zenith color based on the ray's vertical component. It computes the sky color analytically from the view direction without requiring dome meshes or external texture assets. Unlike [SkyboxRendering](2619-skyboxrendering.md), which introduces a sun/moon arc and procedural stars, Sky Gradient relies on simple analytical interpolation. Unlike [Background Rendering](5042-background-rendering.md), which uses sampled textures, Sky Gradient evaluates the sky color directly from the ray direction.

### [Viewing Plane Distance Adjustment](2876-viewing-plane-distance-adjustment.md)
Minimizes aliasing artifacts caused by ray divergence by increasing the distance between the viewer's eye and the viewing plane, thereby reducing the angle between neighboring rays. It sets the viewing plane and data volume at a specific distance from the eye to ensure that diverging rays adequately sample adjacent pixels, addressing the geometric problem where rays may fail to sample neighboring pixels due to excessive divergence. This method builds on [Ray generation and camera models](770-ray-generation-and-camera-models.md) by explicitly controlling the perspective projection geometry to improve sampling density.

### [Camera Class Structure](3022-camera-class-structure.md)
Defines the geometric state and parameter storage required to generate rays for volume rendering. It serves as the central data container for camera position, orientation, field of view, and clipping planes, enabling the translation from screen coordinates to world-space rays. It differs from sibling methods like [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md) by focusing on raw parameter storage rather than transformation matrices.

### [Ray Angle Computation](3156-ray-angle-computation.md)
Calculates the angular relationship between a query ray and reference rays originating from different camera poses to encode viewing geometry. It solves the problem of capturing multi-view consistency by explicitly measuring the divergence between the direction from a query camera to a 3D point and the direction from training cameras to that same point. Unlike sibling methods that rely on coordinate transformation matrices or implicit feature generation, this method directly computes the dot product and Euclidean distance between normalized direction vectors.

### [Sky Radiance Model](3256-sky-radiance-model.md)
Provides background illumination by sampling a precomputed sky view texture and adding a discrete sun disk contribution based on the ray direction relative to the sun direction. It solves the problem of generating sky lighting without performing expensive real-time atmospheric scattering integrals, relying instead on a baked lookup texture.

### [Compute Shader Ray Marching Setup](3487-compute-shader-ray-marching-setup.md)
Configures the GPU compute pipeline to render volumetric effects (such as smoke) by marching rays through a voxel grid and accumulating density, which is then composited over a camera feed. It differs from standard CPU-based ray generation by mapping one thread per pixel to a tiled block structure and computing normalized UV coordinates and ray directions directly within the compute shader, rather than interpolating pre-computed corner rays.

### [Fisheye Distortion Correction](4724-fisheye-distortion-correction.md)
Rectifies the visual bowing or curving of flat surfaces (such as walls) that occurs when rendering scenes with wide fields of view using standard perspective projection. It solves the problem where rays fired at oblique angles have longer Euclidean lengths than the central ray, causing flat geometry to appear sagging or curved. It sets itself apart from standard pinhole models by explicitly compensating for the geometric projection of perpendicular distances onto a planar screen, either by adjusting ray lengths in real-time rendering or by pre-processing image data using camera intrinsics.

### [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md)
Defines the geometric mapping between world coordinates and the camera's local coordinate system, establishing the origin and direction of rays for volume rendering. It solves the problem of aligning scene geometry with the viewer's perspective, enabling correct projection onto the image plane. It differs from sibling methods like [NDC Ray Transformation](905-ndc-ray-transformation.md) by focusing on the rigid-body basis construction and general coordinate mapping rather than the specific projection to a canonical normalized cube or disparity space.

### [Depth of Field and Lens Effects](6232-depth-of-field-and-lens-effects.md)
Simulates optical phenomena to enhance depth perception and realism in volume rendering by blurring regions outside a specific focal plane or applying physical camera properties. Unlike pinhole camera models that render the entire scene in sharp focus, these methods introduce defocus blur for objects at distances other than the focal plane, leveraging the fact that human vision uses blur cues to judge depth.

### [Camera Trajectory and Path Generation](6410-camera-trajectory-and-path-generation.md)
Defines the temporal or spatial sequence of camera poses (position and orientation) used to render a volume or scene from multiple viewpoints. It solves the problem of determining where the virtual camera should be located to achieve specific visualization goals, such as smooth exploration, stereoscopic depth, or comprehensive scene coverage. It differs from [Ray Angle Computation](3156-ray-angle-computation.md) by operating at the macro-level of camera state management rather than per-pixel ray direction calculation, and from [First-Person Camera Control](2721-first-person-camera-control.md) by often generating deterministic, non-interactive paths for offline rendering or dataset creation.

### [Scene View Estimation](8548-scene-view-estimation.md)
Automatically computes the camera position, orientation, and projection parameters required to render a 3D scene (such as a set of splats or volumes) into a target 2D image resolution. It solves the problem of determining appropriate camera intrinsics and extrinsics without manual user input, ensuring the entire scene fits within the viewport. It differs from sibling methods like [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md), which handle the mathematical conversion of coordinates, by providing the high-level geometric configuration (eye position, look-at target, and frustum bounds) derived from the scene's spatial extent.

### [Stereo Rendering](10724-stereo-rendering.md)
Generates a pair of images to simulate binocular parallax, where each eye sees a slightly different picture to determine depth. It differs from standard rendering by requiring two distinct camera viewpoints separated by an inter-ocular distance. Unlike [Depth of Field and Lens Effects](6232-depth-of-field-and-lens-effects.md) which simulates focus, stereo rendering simulates disparity. The presentation method determines how these images are combined and viewed.

### [Camera Model with Radial/Tangential Distortion](11842-camera-model-with-radial-tangential-distortion.md)
Defines the geometric relationship between 2D pixel coordinates and 3D world rays, incorporating standard pinhole camera intrinsics (focal length, principal point, skew, aspect ratio) and lens distortion (radial and tangential). It is used to convert between pixel coordinates and 3D world rays or points. It distinguishes itself from simple pinhole models by including an iterative undistortion step to recover ideal normalized coordinates from distorted pixel measurements.

### [Multicam Ray Generation](14215-multicam-ray-generation.md)
Constructs ray origins and directions for a multi-camera dataset by applying per-image intrinsic and extrinsic metadata stored in a JSON file. It differs from single-camera models by iterating over distinct camera poses to synthesize views from multiple sensors.

### [Parallel Projection Ray Casting](14513-parallel-projection-ray-casting.md)
A volume rendering technique where all cast rays are parallel to each other and aligned with a single viewing direction. It is preferred for scientific visualization because it preserves accurate sizes and relative positions of structures without perspective distortion. Unlike perspective projection, which requires storing different ray parameters for each pixel, parallel projection assumes a uniform ray direction, simplifying the geometric setup.

### [Ray Sampling and Generation](15460-ray-sampling-and-generation.md)
The family of methods responsible for constructing the initial set of rays (origins $\mathbf{o}$ and directions $\mathbf{d}$) that traverse a volume or scene for rendering. It solves the problem of mapping discrete camera parameters, pixel coordinates, or light source geometries into continuous 3D geometric rays suitable for volume integration or intersection testing. It sets itself apart from downstream integration methods (like [Ray Casting](6080-ray-casting.md) or [Ray Sample Generation](12271-ray-sample-generation.md)) by focusing exclusively on the geometric definition and sampling distribution of the rays themselves, rather than the accumulation of radiance or density along them.

### [Raw Camera Measurement Model](17533-raw-camera-measurement-model.md)
Describes the physical process by which a camera sensor converts incoming photon flux into a high-bit-depth digital signal, serving as the input domain for methods like RawNeRF. It distinguishes itself from standard rendering pipelines by explicitly modeling the noise characteristics (shot and read noise) and the linear, high-dynamic-range nature of raw sensor data, rather than assuming a tone-mapped or gamma-corrected output.

### [Cylindrical Slit-Scan Rendering](18826-cylindrical-slit-scan-rendering.md)
Generates a cylindrical environment map by performing a series of narrow vertical rendering passes, each capturing a single column of the final panorama. This method eliminates horizontal perspective distortion, since the optical axis of the camera is always perpendicular to the projection plane. It maintains a consistent horizontal horizon by fixing the up-vector to $[0, 1, 0]$ for every pass.

### Camera Ray Tracing with Intermediates
A ray tracing method for a camera model composed of a lens, optional intermediate optical elements, and a sensor, handling intersections sequentially [S8, unofficial]. It intersects incident rays with the external lens, iterates through intermediate objects to filter and intersect valid rays, and finally intersects remaining rays with the sensor, enabling pixelization and quantum efficiency [S8, unofficial]. It returns `None` for reflected/refracted rays and a boolean mask indicating no rays were reflected or refracted [S8, unofficial].

## Background
The concept of simulating a pinhole camera by positioning the eye behind the image plane at a distance $f$ (focal length) to cast rays through the image plane was introduced in early raymarching tutorials to create depth illusion [S1, unofficial]. This approach contrasts with orthographic projection where rays are perpendicular to the image plane [S1, unofficial]. The mapping of pixel coordinates from Normalized Device Coordinate (NDC) space into world space using camera parameters is a standard implementation technique [S2]. The generation of primary rays per pixel, optionally clipping against bounding boxes and tracing scene acceleration structures, is a core component of modern GPU-based ray tracers [S4, unofficial]. The family has evolved to support various projection models controlled by `lens_type` parameters, including plane-parallel, perspective, stereo-perspective, fisheye, and spherical projections [S7].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S3] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S4] Visionary-Laboratory/Proxy-GS, https://github.com/Visionary-Laboratory/Proxy-GS, fetched 2026-10-27 (unofficial)
[S5] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S6] ApaarRaina/DiffTomo, https://github.com/ApaarRaina/DiffTomo, fetched 2026-10-27 (unofficial)
[S7] Volume Rendering with Points, https://yt-project.org/doc/cookbook/complex_plots.html, fetched 2026-10-29
[S8] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
