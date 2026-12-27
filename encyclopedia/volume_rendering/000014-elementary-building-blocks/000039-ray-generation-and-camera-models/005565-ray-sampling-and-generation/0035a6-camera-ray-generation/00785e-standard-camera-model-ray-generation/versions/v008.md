# Standard Camera Model Ray Generation
## Overview
This family generates primary rays for volume rendering by mapping 2D screen coordinates to 3D world-space rays using explicit camera parameters [G], solving the conversion of discrete raster indices into continuous geometric rays defined by an origin and a direction vector [G]. It distinguishes itself from parallel projection methods by producing diverging rays for perspective projection, and from simplified pinhole models by explicitly handling the camera-to-world transformation matrix and intrinsic calibration matrix $K$ for arbitrary poses and non-square pixels [G].
## Shared principles

## Subtopics

### [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md)
Constructs initial rays for volume rendering by distributing origins across a 2D grid perpendicular to the viewing direction while assigning a single, identical normalized direction vector to all rays. It solves the problem of generating camera rays for applications where perspective distortion is undesirable or unnecessary, such as biomedical imaging and scientific visualization. Unlike perspective models in this family, it produces parallel rays, effectively placing the camera eye at infinity. It serves as the geometric foundation for [Viewing Plane Ray Generation](2424-viewing-plane-ray-generation.md). See [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md).

### [Camera Matrix Ray Generation](2172-camera-matrix-ray-generation.md)
Generates a bundle of primary rays for volume rendering by mapping 2D pixel coordinates to 3D world-space rays using explicit camera intrinsic and extrinsic parameters. It solves the problem of converting discrete raster indices into continuous geometric rays defined by an origin and a direction vector. Unlike [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md), which assumes parallel rays, this method produces diverging rays characteristic of perspective projection. It differs from [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md) in its explicit handling of the camera-to-world transformation matrix and intrinsic calibration matrix $K$, allowing for arbitrary camera poses and non-square pixels. See [Camera Matrix Ray Generation](2172-camera-matrix-ray-generation.md).

### PinholeRayTracer Configuration
#### definition
- Camera orientation convention: Z-axis along optical axis (orthogonal to image plane), X-axis pointing towards bottom/ground, Y-axis according to right-hand rule [S1, unofficial].

#### parameter
- RES: Box resolution, i.e., the size of the voxel/box. Default: 0.02f [S1, unofficial].
- RANGE_MAX: Maximum range of the sensor. Default: 100000.0f [S1, unofficial].
- HFOV: Half horizontal field of view. Default: M_PI * 160.0f / 180.0f [S1, unofficial].
- VFOV: Half vertical field of view. Default: M_PI * 160.0f / 180.0f [S1, unofficial].
- HSIZE: Horizontal image size. Default: 6 [S1, unofficial].
- VSIZE: Vertical image size. Default: 4 [S1, unofficial].

## Background
Originating from the `basic_next_best_view` project, this approach is used in robotic navigation and volumetric mapping contexts where precise sensor modeling is required for next-best-view planning [S1, unofficial]. It provides a configurable pinhole camera model with specific default parameters for voxel resolution and sensor range, facilitating integration with occupancy grid maps and point cloud filters [S1, unofficial].

## Sources
[S1] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
