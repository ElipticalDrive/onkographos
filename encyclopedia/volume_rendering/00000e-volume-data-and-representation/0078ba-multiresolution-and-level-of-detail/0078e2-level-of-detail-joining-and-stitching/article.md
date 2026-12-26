# Level-of-Detail Joining and Stitching

Also called: Seamless Level-of-Detail Joining

## Overview
Level-of-Detail Joining and Stitching resolves geometric discontinuities (cracks) and shading artifacts that arise when rendering adjacent volumetric or terrain blocks at different spatial resolutions [S1, unofficial]. It differs from sibling methods like [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md) by introducing explicit transition structures or geometric constraints to bridge resolution gaps, rather than merely deforming fine vertices or using complex lookup tables for scene concatenation [S1, unofficial].

## Shared principles

## Subtopics

### [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md)
Generates crack-free isosurfaces from multi-resolution volume data by geometrically constraining fine-level vertices to coarse-level edge approximations. It solves the discontinuity problem at level-of-detail boundaries by moving vertices on high-resolution cell faces to be collinear with the endpoints of corresponding edges on the shared face of the low-resolution cell. Unlike Transition Cell Stitching, which inserts new geometry to bridge gaps, this method deforms existing fine geometry to match the coarse topology. Choose it when preserving exact isosurface topology across resolution boundaries is required without introducing transition cells. See [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md).

### [Transition Cell Stitching](23916-transition-cell-stitching.md)
Fills cracks between adjacent terrain blocks of differing resolutions (e.g., half-resolution and full-resolution) in voxel-based terrain. It solves the general crack-filling problem for multiresolution voxel-based surface meshes by reducing the topological complexity from ~1.2 million cases to 512 cases per transition cell, avoiding large lookup tables and cache misses. Unlike [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md) which adjusts vertices, and [Scene Stitching](24079-scene-stitching.md) which may handle scene objects, this method specifically addresses the volumetric topological freedom (e.g., holes tangent to boundaries) that makes voxel stitching vastly more complicated than height-based terrain. Choose it for voxel-based terrain rendering where topological complexity must be managed without massive lookup tables. See [Transition Cell Stitching](23916-transition-cell-stitching.md).

### [Scene Stitching](24079-scene-stitching.md)
Concatenates multiple large-scale scenes by locally updating boundary blocks. It enables the creation of diverse driving environments by allowing object movement and dynamic object removal. Unlike sibling methods that adjust geometry or use transition cells, this approach aligns boundary point clouds and stitches learned feature descriptors to preserve texture and high-frequency details. Choose it for neural rendering or point-cloud-based scene assembly where feature preservation is critical. See [Scene Stitching](24079-scene-stitching.md).

### Seamless Level-of-Detail Joining
A method for seamlessly joining voxel-based terrain meshes of different levels of detail, establishing a transition structure that simplifies triangulation and eliminates shading artifacts [S1, unofficial]. It follows design concepts similar to those behind Marching Cubes but operates on a different arrangement of voxel data to create the transition structure [S1, unofficial]. Vertex positions and triangle arrangements in terrain meshes generated for lower resolutions are adjusted to match corresponding geometric features in terrain meshes generated for higher resolutions [S1, unofficial].

## Background
The method originates from work on voxel-based terrain for real-time virtual simulations, specifically addressing the need for robust joining of meshes generated at different resolutions [S1, unofficial]. The approach was developed to enable fast, hardware-compatible rendering of large-scale voxel environments without the visual artifacts associated with naive level-of-detail transitions [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
