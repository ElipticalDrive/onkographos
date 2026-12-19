# Tetrahedral Primitive Representation
## Overview
Tetrahedral Primitive Representation is a family of volume rendering techniques that use tetrahedra as the fundamental geometric primitives for projection and compositing [G]. It addresses the rendering of unstructured grids, point clouds, and differentiable scenes by decomposing the volume into tetrahedral cells [S1, S2, S3]. It sets itself apart from sibling methods by focusing on primitive-level data structures (such as strips, fans, or specific basis vectors) and the explicit projection of these tetrahedra to screen space [S1, S2][S4, unofficial].
## Shared principles
This family builds on the shared principles of [Cell projection](26-cell-projection.md).
## Subtopics

### [Tetrahedral Strips and Fans](1389-tetrahedral-strips-and-fans.md)
Specialized graphics primitives that group tetrahedra into sequences sharing geometric elements to enable hardware vertex reuse. Sets itself apart by reducing bandwidth bottlenecks compared to rendering individual triangles. Choose it when rendering unstructured tetrahedral meshes on GPUs to minimize data transmission overhead.

### Point Representation via Tetrahedra
Representing data points as small tetrahedra to fit them into the triangular mesh framework for rendering [S1]. The `size` parameter specifies the size of the point tetrahedra relative to the data ranges [S1].

### LinPrim Tetrahedron Representation
A scene representation using transparent tetrahedra bounded by triangular faces with homogeneous density [S2]. It defines four basis vectors describing directions from the center on which corners are located, equally spaced to represent regular tetrahedra, and optimizes the distance between the center and each corner independently [S2]. Each primitive requires 12 floats per primitive (omitting color) due to the absence of symmetry in the formulation [S2]. Unlike octahedra, the optimized position (center) can differ from the geometric center of the primitive due to lack of symmetry [S2].

### Tetrahedral Slicing
A rendering algorithm used by TMRenderAction that represents volumetric geometry using tetrahedra as the basic unit [S3]. It tessellates the given volumetric geometry into a tetrahedral mesh, sorts the mesh in a back-to-front visibility order, sets the OpenGL state for a given shader, and starts with the rearmost element to slice the tetrahedra one-by-one and render the generated polygonal geometry [S3].

### Triangle Fan Optimization
Using triangle fans instead of individual triangles or strips to reduce the number of vertices transmitted and OpenGL procedure calls, leveraging the fact that split cases in projected tetrahedra can directly create triangle fans [S4, unofficial]. Each new vertex specified with `glVertex` specifies a new triangle [S4, unofficial]. On the NASA Langley fighter dataset with 70,125 tetrahedra, there is an average of 3.4 triangles per tetrahedron (Class 1: 60% 3 triangles, Class 2: 40% 4 triangles) [S4, unofficial]. For $n$ tetrahedra, there are $10 \times 8n$ procedure calls with fans versus $20 \times 4n$ procedure calls without fans, a factor of 2 reduction [S4, unofficial].

## Background
The method is applied to render point clouds by representing data points as small tetrahedra [S1], to enable differentiable volumetric rendering with linear primitives [S2], and for real-time volume visualization via TMRenderAction [S3]. Triangle fan optimizations for projected tetrahedra reduce OpenGL procedure calls by a factor of 2 [S4, unofficial].
## Sources
[S1] Computing and Displaying Isosurfaces inR, https://doi.org/10.18637/jss.v028.i01, fetched 2026-10-27
[S2] LinPrim: Linear Primitives for Differentiable Volumetric Rendering, https://arxiv.org/abs/2501.16312, fetched 2026-10-26
[S3] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S4] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
