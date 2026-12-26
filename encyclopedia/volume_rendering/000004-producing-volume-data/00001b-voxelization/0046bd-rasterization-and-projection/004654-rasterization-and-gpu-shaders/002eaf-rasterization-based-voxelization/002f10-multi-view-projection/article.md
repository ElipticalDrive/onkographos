# Multi-view projection

Also called: Multi-view voxelization, Multi-camera voxelization

## Overview
Multi-view projection methods generate a 3D voxelized representation of a scene by rasterizing geometry or registering depth data from multiple camera viewpoints [G]. This family solves the problem of occlusion gaps and perspective distortion inherent in single-view rasterization by aggregating fragments or depth estimates from orthogonal or calibrated views [G]. It differs from single-view techniques by ensuring complete volumetric coverage through redundancy across axes, and from pure stereo methods by explicitly constructing a discrete voxel grid rather than just a surface mesh or cost volume [G].

## Shared principles
All methods in this family rely on the geometric principle that projecting 3D geometry onto 2D planes from multiple distinct viewpoints allows for the reconstruction of 3D occupancy [G]. The core mechanism involves:
1. **View Configuration:** Defining a set of cameras [G]. In rasterization-based approaches, these are typically orthographic cameras aligned with the principal axes (X, Y, Z) of the scene's bounding box [G]. In registration-based approaches, these are calibrated perspective cameras capturing the scene [G].
2. **Projection:** Transforming 3D vertices or depth maps into 2D image coordinates using view-projection matrices [G].
3. **Aggregation:** Combining the 2D information into a 3D structure [G]. This is achieved either by atomic operations on a 3D texture (Direct Method) [3892-orthographic-multi-view-voxelization.md], by synthesizing a 2D worksheet from intermediate sheet buffers (Indirect Method) [3892-orthographic-multi-view-voxelization.md], or by voting on voxel occupancy based on depth map registration [6435-volumetric-representation-via-depth-map-registration.md].
4. **Coordinate Mapping:** A consistent mapping from 3D world space to voxel indices is required, typically defined by the scene's axis-aligned bounding box (AABB) and the target resolution $R = (R_x, R_y, R_z)$ [G].

## Subtopics

### [Single 2D Projection Voxelization](3482-single-2d-projection-voxelization.md)
Produces 6-separating voxel grids from planar triangles by leveraging the geometric "thinness" property. It solves volumetric coverage with minimal computational overhead by requiring only one 2D rasterization pass along the dominant axis of the triangle's normal, rather than three orthogonal passes. Unlike [Orthographic Multi-View Voxelization](3892-orthographic-multi-view-voxelization.md), it relies on the fact that for any pixel center covered by the projection, the dominant axis projection uniquely determines the voxel in that column, handling edge cases via crosshair-segment intersection tests.

### [Orthographic Multi-View Voxelization](3892-orthographic-multi-view-voxelization.md)
Rasterizes scene geometry into a 3D texture using three orthographic cameras aligned with the scene's bounding box axes to create a voxelized representation for subsequent volume rendering. It differs from [Single 2D Projection Voxelization](3482-single-2d-projection-voxelization.md) by using three orthogonal views to ensure complete coverage and from [3-Pass Voxelization](5300-3-pass-voxelization.md) by utilizing intermediate "sheet buffers" and a final "worksheet" synthesis to handle discrete voxel encoding efficiently on GPU hardware.

### [3-Pass Voxelization](5300-3-pass-voxelization.md)
Is a rasterization-based technique that eliminates geometric cracks and missing data in the voxel grid by rendering the scene from three orthogonal directions (along the X, Y, and Z axes). Unlike single-view projection methods which suffer from occlusion gaps and perspective distortion, this method ensures complete volumetric coverage by aggregating fragments from all three principal axes. It is a simple and easy-to-implement approach that trades three draw calls per object for robust occupancy.

### [Volumetric Representation via Depth Map Registration](6435-volumetric-representation-via-depth-map-registration.md)
Constructs a 3D volumetric representation from a sparse set of calibrated multi-view images of a non-Lambertian scene by registering estimated depth maps into a voxel grid. It solves the problem of representing complex geometry with specular or non-Lambertian reflections, where global depth thresholds fail, by using individual minimum cost per view for depth estimation and aggregating voxel occupancy counts. It distinguishes itself from static voxelization methods by incorporating an iterative refinement loop that removes isolated noise voxels and smooths sharp corners based on color consistency with original reference views, ensuring the volume accurately supports virtual view synthesis.

### [Multi-View Stereo Cost Volume Construction](8657-multi-view-stereo-cost-volume-construction.md)
Aggregates features from multiple reference views into a 3D volume to perceive coarse scene structure and provide scene priors for sampling, skipping blank areas. Builds on [Multi-view projection](5937-multi-view-projection.md) by computing per-voxel feature vectors rather than binary occupancy [G].

### [Synthetic Aperture Particle Image Velocimetry (SAPIV)](19991-synthetic-aperture-particle-image-velocimetry-sapiv.md)
Is a particle volume reconstruction method inspired by synthetic aperture processing techniques used in interferometry to improve radar image resolution, utilizing multiple cameras. Unlike standard tomographic methods, SAPIV synthesizes a high-resolution "Image of Synthetic Aperture" (IOS) from multi-view measurements, enabling direct particle extraction with fewer cameras than traditional iterative algorithms like MART.

## Background
Not given in the sources.

## Sources
Not given in the sources.
