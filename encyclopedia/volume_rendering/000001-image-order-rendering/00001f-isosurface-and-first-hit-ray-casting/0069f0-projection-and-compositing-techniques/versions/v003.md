# Projection and Compositing Techniques


## Overview
This family extends first-hit ray casting by either accumulating statistical properties along the ray segment or correctly handling multiple surface intersections per pixel [G]. It solves the limitation of single-hit methods which discard volumetric context or fail to render overlapping structures [G]. It differs from [Algebraic Surface Raycasting](1601-algebraic-surface-raycasting.md) by relying on discrete voxel traversal rather than implicit function evaluation, and from [Direct Surface Rendering with Intersection Buffer](2211-direct-surface-rendering-with-intersection-buffer.md) by using image-order accumulation rather than a global depth buffer [G].

## Shared principles
Builds on [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G].

## Subtopics

### [Average Intensity Projection with IsoSurface Detection](1337-average-intensity-projection-with-isosurface-detection.md)
Average Intensity Projection with IsoSurface Detection is a hybrid volume rendering technique that computes the mean density of voxels along a ray within a valid range, rendering this average value with lighting based on the mean position. It differs from standard first-hit ray casting by accumulating statistics over the entire ray segment rather than stopping at the first surface, and from pure volume rendering by restricting accumulation to voxels that satisfy an isosurface crossing condition. This method is chosen when the goal is to visualize the average material properties of a structure while retaining surface-like shading cues derived from the centroid of the sampled volume.

### [Exact Projection First Contact](1897-exact-projection-first-contact.md)
Exact Projection First Contact is a volume rendering technique that terminates ray marching at the first voxel whose scalar value exceeds a specified threshold, rendering only the surface intersection. It discards all data behind the first hit, providing a clean isosurface visualization with local shading.

### [Isosurface Depth Sorting and Compositing](18568-isosurface-depth-sorting-and-compositing.md)
Isosurface Depth Sorting and Compositing is a compositing step where isosurfaces detected between samples along a ray are sorted by depth and composited in depth-order to ensure correct visual representation. It solves the problem of incorrect visual occlusion when isosurfaces are detected in arbitrary order during ray traversal, ensuring that the closest surface occludes those behind it.

## Background
Not given in the sources.

## Sources
