# Hidden Line Removal

Also called: Wireframe Occlusion Culling

## Overview
Hidden Line Removal is an advanced display property that hides line segments occluded by solid objects when rendering wireframe representations [S1, S2]. It distinguishes itself from sibling methods by operating directly on wireframe primitives to resolve visibility, rather than extracting contours from volumetric data or image-space depth buffers [G].

## How it works
**Inputs and Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.
**Steps:** Not given in the sources.
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Not given in the sources.
**Pseudocode:** Not given in the sources.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Hidden Line Removal is a standard display property in 3D visualization software, notably documented in ParaView [S1, S2]. It is enabled alongside other advanced properties such as camera parallel projection [S1, S2].

## Subtopics

### [Object Contour NPR](787-object-contour-npr.md)
Extracts contours based on object boundaries; choose when you need stylized edges from volumetric data.

### [Image Space Outline Generation](788-image-space-outline-generation.md)
Uses depth/normal discontinuities; choose for fast, resolution-independent outlines.

### [Silhouette Rendering](7959-silhouette-rendering.md)
Renders only the outer boundary; choose for clear object separation.

### [Suggestive Contour Extraction](13101-suggestive-contour-extraction.md)
Highlights concavities; choose for enhanced shape perception.

## Sources
[S1] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
