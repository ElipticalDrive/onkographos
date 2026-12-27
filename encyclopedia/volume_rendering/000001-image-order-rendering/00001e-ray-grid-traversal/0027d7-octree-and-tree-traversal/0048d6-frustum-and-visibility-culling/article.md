# Frustum and Visibility Culling

## Overview
Frustum and Visibility Culling is a family of optimization techniques used during the hierarchical traversal of volumetric or point-cloud data structures to discard geometry that lies outside the camera's view volume [G]. It solves the problem of processing millions of invisible nodes or primitives by performing coarse-grained geometric tests before detailed ray casting or rasterization begins [G]. This family is distinguished from its siblings by focusing on the pre-traversal or early-traversal filtering of the scene hierarchy based on spatial containment, whereas methods like [Ray-Guided Volume Rendering](14114-ray-guided-volume-rendering.md) determine visibility implicitly through the ray-casting process itself, and [Bounding-Sphere Tree Traversal with Frame-Rate Control](7227-bounding-sphere-tree-traversal-with-frame-rate-control.md) couples visibility with dynamic frame-rate feedback loops [G].

## Shared principles

## Subtopics

### [Bounding-Sphere Tree Traversal with Frame-Rate Control](7227-bounding-sphere-tree-traversal-with-frame-rate-control.md)
This method is a traversal strategy for hierarchical partition trees (specifically Shell and Solid bounding-sphere trees) that uses heuristics to adaptively render images based on viewpoint-dependent criteria (minimizing time while retaining quality) and framerate-dependent criteria (sacrificing quality for speed). It sets itself apart from its siblings by combining explicit view-frustum, back-face, and occlusion culling tests with a dynamic feedback loop that adjusts minimum splat sizes ($\delta_r, \delta_b$) or traversal depth to maintain a target frame rate. When to choose it: Use when dynamic frame-rate stability and viewpoint-dependent quality adjustments are required for bounding-sphere trees.

### [Frustum Culling Integration](8798-frustum-culling-integration.md)
Frustum Culling Integration is a visibility optimization technique applied during the progressive loading of 3D Gaussian Splatting (3DGS) representations. It filters splats based on their projection into the viewing frustum to prioritize data transmission and rendering for visible regions. It differs from its sibling [Bounding-Sphere Tree Traversal with Frame-Rate Control](7227-bounding-sphere-tree-traversal-with-frame-rate-control.md) by focusing on geometric visibility rather than frame-rate stability, and from [Frustum-Occlusion Culling for Octree Traversal](12324-frustum-occlusion-culling-for-octree-traversal.md) by not accounting for depth-based occlusions within the current frame. When to choose it: Use for progressive loading of 3D Gaussian Splatting where geometric visibility prioritization is needed without depth-based occlusion checks.

### [Frustum-Occlusion Culling for Octree Traversal](12324-frustum-occlusion-culling-for-octree-traversal.md)
This method identifies a set of visible voxels from an octree by traversing the hierarchy against the camera's view frustum, automatically selecting the Level of Detail (LOD) based on screen projection size. It differs from sibling methods by explicitly coupling frustum intersection with a projected-area termination criterion to drive LOD, and by outputting a buffer of voxel instances for subsequent hardware instancing rasterization rather than rendering directly during traversal. When to choose it: Use when hardware instancing rasterization and LOD selection based on screen projection size are desired for octree traversal.

### [Ray-Guided Volume Rendering](14114-ray-guided-volume-rendering.md)
Ray-guided volume rendering is a category of volume renderers that incorporate a feedback loop between the ray-caster and the culling mechanism, where the ray-caster itself writes out accurate information on missing bricks and brick usage to determine an accurate working set directly on the GPU. Unlike traditional approaches where the working set is computed on the CPU prior to rendering, ray-guided renderers build up the current working set during ray traversal on the GPU. This method sets itself apart from its siblings, such as [Bounding-Sphere Tree Traversal with Frame-Rate Control](7227-bounding-sphere-tree-traversal-with-frame-rate-control.md) and [Frustum and Visibility Culling](12355-frustum-and-visibility-culling.md), by eliminating explicit CPU-side culling steps and instead using the ray traversal process itself to implicitly determine visibility and data requirements. When to choose it: Use when implicit visibility and working-set determination on the GPU is preferred over explicit CPU-side culling.

### [Frustum Culling for Octree Nodes](17935-frustum-culling-for-octree-nodes.md)
Frustum culling for octree nodes is a hierarchical visibility test that discards entire octree subtrees if their axis-aligned bounding box (AABB) lies completely outside the view frustum. It solves the problem of efficiently determining which parts of a sparse volumetric or point-cloud structure are visible, avoiding per-element processing for millions of points with a single bounding box test. Unlike sibling methods that may integrate occlusion or frame-rate control, this method focuses purely on geometric containment within the six clipping planes, serving as the primary "existence" decision before traversal begins. When to choose it: Use for pure geometric containment tests on sparse volumetric or point-cloud structures before traversal begins.

## Background
Not given in the sources.

## Sources
