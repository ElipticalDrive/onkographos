# Perspective Viewpoint Support

Also called: Perspective Slicing

## Overview
Perspective Viewpoint Support extends slice-based volume rendering from orthogonal to perspective projection by scaling rendered polygons according to a perspective transformation [S1, unofficial]. Unlike orthogonal slicing where slice depth is uniform, this method ensures that polygons closer to the viewpoint are rendered larger and those farther away are smaller [S1, unofficial]. It addresses the limitation of standard slice-based methods which typically yield an orthogonal view [S1, unofficial]. The approach builds on the shared principles of [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md).

## How it works
**Inputs and Outputs:**
The method requires 3D volume data, perspective camera parameters, and slice spacing as inputs [G]. It outputs a set of 2D polygons with perspective-correct texture coordinates ready for rasterization [G].

**Data Structures:**
The algorithm maintains a Polygon List containing vertices that define the intersection of slicing planes with the volume bounding box [G]. Each vertex stores a 3D position and 3D texture coordinates $(u, v, w)$ [G].

**Steps:**
1. Define Slicing Planes: Determine the positions of parallel planes intersecting the volume [G].
2. Generate Polygon Geometry: For each slicing plane, compute the intersection polygon with the volume bounding box [G].
3. Apply Perspective Transformation: Scale the polygons according to a perspective transformation so that those close to the viewpoint are larger and those far away are smaller [S1, unofficial].
4. Assign Texture Coordinates: Map the 3D position of each vertex to the 3D texture coordinates [G].
5. Rasterize and Shade: Render the polygons using standard GPU rasterization and fragment shading [G].

**Formulas:**
The method scales polygon vertices based on their distance from the viewpoint to achieve perspective projection [S1, unofficial]. Let $d$ be the distance from a vertex to the camera center. The scaling factor $s$ is proportional to $1/d$ [G]. The transformed vertex position $V'$ is computed as $V' = V \times s$ [G].

**Parameters:**
Slice Spacing is not given in the sources and is typically chosen to match or exceed the volume resolution to avoid aliasing [G]. Perspective FOV is defined by the camera setup [G].

**Edge Cases:**
Clipping occurs when polygons intersect the near and far clipping planes, requiring vertices outside these bounds to be discarded or clipped [G]. Degenerate input occurs if a slicing plane is tangent to the volume, causing the polygon to degenerate to a line or point, which should be skipped [G]. Precision handling relies on integer operations, which is expected to yield speed benefits compared to floating-point alternatives [S1, unofficial].

## Subtopics

### Optimal Ray Splitting and Merging
This variant improves upon basic ray splitting by splitting and merging rays in an optimal way to maintain proper sampling rates under perspective viewing [S2, book]. It adapts the sampling density dynamically based on distance to ensure consistent quality without excessive computation [S2, book].

## Operating characteristics
Time complexity is not given in the sources [G]. Memory complexity is not given in the sources [G]. Performance relies on standard GPU rasterization, and the underlying algorithm is based on integer operations, which is expected to yield speed benefits [S1, unofficial]. Strengths include supporting true perspective views for interactive exploration and realistic visualization [G]. Limitations involve repeating the whole sliced-based algorithm when the viewpoint changes and discarding the old polygon list, though reusing old polygons by rotating and scaling them for quick yet lower-quality updates is possible [S1, unofficial].

## Background
The concept of supporting perspective viewpoints in slice-based rendering was described in early works on sliced-based volume rendering [S1, unofficial]. The method is analogous to the approach used by Drebin et al. [Drebin88], which uses perspective transformation to resample the volume raster [S1, unofficial]. The idea of reusing old polygon lists by rotating and scaling them for quick, lower-quality updates was also proposed [S1, unofficial].

## Sources
[S1] Slice-Based Volume Rendering, https://ed-swan.github.io/publications/papers/1993_Swan-Yagel_Sliced-Based-Volume-Rendering_TR-ACCAD.pdf, fetched 2026-10-29 (unofficial)
[S2] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
