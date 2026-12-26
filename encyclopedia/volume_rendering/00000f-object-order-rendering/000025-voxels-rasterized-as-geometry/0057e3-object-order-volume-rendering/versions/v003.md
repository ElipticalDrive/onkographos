# Object-Order Volume Rendering

Also called: Object space rendering

## Overview
Object-order volume rendering is a forward mapping technique that iterates through volumetric data samples and projects them directly onto the image plane [S1, unofficial][S2, book]. It solves the problem of rendering scalar fields by processing actual data samples without intermediate geometric primitive representations, distinct from image-order methods that cast rays per pixel [S1, unofficial]. It is set apart from sibling geometry-based methods (e.g., [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md)) by operating directly on the data samples rather than converting them to cubes or quads [S1, unofficial].

## Shared principles
- **Forward Mapping**: Voxels are processed based on dataset organization and camera parameters, projecting samples directly to the image plane [S1, unofficial][S2, book].
- **Traversal Order**: For alpha compositing, voxels must be traversed in front-to-back or back-to-front order to ensure correct blending [S2, book]. Back-to-front ordering is preferred for hardware compositing to avoid alpha bit planes, while front-to-back ordering is common for software compositing to allow early termination at full opacity [S2, book].
- **Alternative Operations**: Voxel ordering is not strictly required for operations like MIP or average, which yield correct results regardless of traversal order [S2, book].
- **Grid Assumption**: The basic projection algorithm assumes uniform spacing between samples in all three spatial directions [S1, unofficial].

## Subtopics

### ClearView Vertex Shader
Offloads voxel projection logic to the vertex shader. It sets itself apart by performing per-voxel transformations on the GPU, reducing CPU overhead. Choose for high-performance rendering of large binary volumes.

### Voxel Fragment Shader Rendering
Performs compositing logic in the fragment shader. It differs by allowing complex per-fragment operations. Choose for advanced compositing effects like MIP or average.

## Background
Object-order volume rendering was introduced as a fundamental technique in volume visualization, contrasting with image-order (ray casting) methods [S1, unofficial][S2, book]. The approach relies on forward mapping, where data samples are projected directly to the image plane [S1, unofficial]. Early implementations assumed uniform grid spacing and binary voxel values [S1, unofficial].

## Sources
[S1] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
