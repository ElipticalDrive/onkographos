# Garrity Ray Casting

Also called: Garrity, Garrity's Ray Casting

## Overview
Garrity Ray Casting is a method for rendering unstructured meshes by exploiting intrinsic mesh connectivity to optimize ray traversal [S1, unofficial][S2, unofficial][S3, unofficial]. It solves the problem of efficiently traversing non-convex meshes where rays may exit and re-enter the domain multiple times, avoiding expensive global search operations during re-entry by using a hierarchical spatial data structure for boundary cells [S1, unofficial][S2, unofficial][S3, unofficial]. It differs from [Span-Buffer Ray-Casting](23259-span-buffer-ray-casting.md) by using a spatial index for re-entry rather than pre-computing boundary fragments per pixel [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
**Inputs:**
* Unstructured mesh defined by cells and their connectivity [S1, unofficial][S2, unofficial][S3, unofficial].
* Ray parameters (origin $\mathbf{o}$, direction $\mathbf{d}$) [G].
* Hierarchical spatial data structure containing boundary cells [S1, unofficial][S2, unofficial][S3, unofficial].

**Outputs:**
* Sampled values along the ray path within the mesh [G].

**Data Structures:**
* **Mesh Connectivity:** Adjacency information linking cells to their shared faces [S1, unofficial][S2, unofficial][S3, unofficial].
* **Boundary Cell Index:** A hierarchical spatial data structure storing only the cells on the exterior boundary of the mesh [S1, unofficial][S2, unofficial][S3, unofficial]. The exact layout is not specified in the sources [G].

**Steps:**
1. **Initial Intersection:** Determine the first intersection of the ray with the mesh boundary using the hierarchical spatial data structure [S1, unofficial][S2, unofficial][S3, unofficial].
2. **Cell Traversal:** Enter the first interior cell and track the entrance and exit points of the ray as it traverses from cell to cell using the mesh connectivity [S1, unofficial][S2, unofficial][S3, unofficial].
3. **Exit Detection:** When the ray exits a cell, determine if it has exited the entire mesh domain [S1, unofficial][S2, unofficial][S3, unofficial].
4. **Re-entry Handling:** If the ray exits the mesh, query the hierarchical spatial data structure to find the next boundary cell the ray intersects, allowing it to re-enter [S1, unofficial][S2, unofficial][S3, unofficial].
5. **Iteration:** Repeat steps 2–4 until the ray no longer intersects the mesh [S1, unofficial][S2, unofficial][S3, unofficial].

**Pitfalls:**
* **Non-Convexity:** Meshes are not necessarily convex, so a ray may enter and exit the mesh multiple times [S1, unofficial][S2, unofficial][S3, unofficial].
* **Performance:** Without the hierarchical spatial data structure, re-entry would require expensive search operations [S1, unofficial][S2, unofficial][S3, unofficial].

## Subtopics

### [Irregular Data Ray Traversal](10329-irregular-data-ray-traversal.md)
Renders curvilinear or unstructured data by determining an initial cell and iteratively traversing subsequent cells along a ray. It differs by relying on explicit mesh connectivity and acceleration structures over boundary faces rather than implicit coordinate mapping. Choose it for general unstructured meshes.

## Operating characteristics
* **Time Complexity:** Not given in the sources [G].
* **Memory Complexity:** Not given in the sources [G].
* **Strengths:** Exploits intrinsic mesh connectivity for efficient traversal; handles non-convex meshes with multiple re-entries efficiently [S1, unofficial][S2, unofficial][S3, unofficial].
* **Limitations:** Requires construction and maintenance of a hierarchical spatial data structure for boundary cells [S1, unofficial][S2, unofficial][S3, unofficial].
* **When to use:** Rendering unstructured meshes where rays may traverse multiple disconnected or non-convex regions [S1, unofficial][S2, unofficial][S3, unofficial].
* **When not to use:** Regular grids where simpler traversal methods are sufficient [G].

## Background
Garrity [28] pioneered the use of ray casting for rendering unstructured meshes [S1, unofficial][S2, unofficial][S3, unofficial]. The technique was developed to address the challenges of traversing irregular grids by leveraging the connectivity inherent in the mesh structure [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
