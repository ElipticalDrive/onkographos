# Debug and Visualization

Also called: Debug Rendering, Voxel Debugging, Wireframe Visualization

## Overview
Debug and Visualization methods render explicit geometric primitives (cubes, lines, points) or diagnostic overlays to inspect the internal structure, spatial extent, and rendering state of voxel data, rather than performing volume integration [G]. Unlike [Binary Volume Rendering (Opacity Thresholding)](1015-binary-volume-rendering-opacity-thresholding.md) which produces a continuous semi-transparent surface, these methods prioritize clarity of individual elements or boundaries for development and analysis [G].

## Shared principles
Builds on the parent family's [Shared principles](27-voxels-rasterized-as-geometry.md).

## Subtopics

### [Axis-Aligned Bounding Box Geometry](1317-axis-aligned-bounding-box-geometry.md)
This method renders the clipped bounding box geometry to the framebuffer, optionally including texture coordinates. It defines the geometric primitives for the volume extent using 36 vertices forming 12 triangles. It is distinct from [Bounding Box Drawing](2733-bounding-box-drawing.md) which may use simpler line primitives, and [Debug Voxel Visualization](7095-debug-voxel-visualization.md) which visualizes individual voxels rather than the aggregate extent [G].

### [Bounding Box Drawing](2733-bounding-box-drawing.md)
Bounding Box Drawing renders the geometric boundaries of a volume or selected voxel as wireframe lines to provide spatial context, define regions of interest (ROI), or highlight specific elements during volume rendering. It solves the problem of visual ambiguity in 3D scalar field data by explicitly marking extents and selection targets. Unlike [Axis-Aligned Bounding Box Geometry](1317-axis-aligned-bounding-box-geometry.md), which may generate static mesh primitives for collision or culling, this method focuses on real-time visualization overlays, often using line primitives (`GL_LINES`) and depth offsets to ensure visibility over the volume surface. It differs from [Debug Voxel Visualization](7095-debug-voxel-visualization.md) by rendering the container boundaries or selection frames rather than individual voxel cells.

### [Debug Voxel Visualization](7095-debug-voxel-visualization.md)
Debug Voxel Visualization renders a 3D voxel grid as individual geometric primitives (typically cubes or spheres) for each active voxel by iterating through the voxel data array and drawing a pre-loaded model at each non-transparent position. It solves the problem of visualizing the internal structure and collision state of dense voxel grids by converting scalar field data into explicit geometry [G]. It differs from [Axis-Aligned Bounding Box Geometry](1317-axis-aligned-bounding-box-geometry.md) by rendering the full volume of occupied cells rather than just their boundaries, and from [Diagonal Voxel Peek Rendering](16667-diagonal-voxel-peek-rendering.md) by providing a complete, non-occluded view of the voxel distribution rather than a perspective-based peek.

### [Diagonal Voxel Peek Rendering](16667-diagonal-voxel-peek-rendering.md)
Diagonal Voxel Peek Rendering is a debug and visualization method for rendering 3D voxel grids from a diagonal (isometric-like) perspective. It maps pixel columns to diagonals in the X-Y plane at fixed Z heights, drawing visible top, left, and right faces of voxels. It sets itself apart from standard axis-aligned debug renderers by providing a "peek" capability: it draws the top face of a voxel if it is on the top boundary or if there is empty space above it, revealing the internal structure of the volume.

### Voxel Visualization
#### definition
- [S1, unofficial] Debug rendering technique that visualizes the 3D voxel texture by slicing it through a cube and displaying the resulting cross-sections on screen.
#### step
- [S1, unofficial] Create two framebuffers (`vvfbo1`, `vvfbo2`) with dimensions `viewportHeight` x `viewportWidth`.
- [S1, unofficial] Render the cube to `vvfbo1` with front-face culling enabled.
- [S1, unofficial] Render the cube to `vvfbo2` with back-face culling enabled.
- [S1, unofficial] Bind the default framebuffer, use the `voxel_visualization` shader, and upload camera matrices.
- [S1, unofficial] Activate `vvfbo1` as `textureBack` at unit 0, `vvfbo2` as `textureFront` at unit 1, and the 3D voxel texture as `texture3D` at unit 2.
- [S1, unofficial] Set viewport to `viewportWidth` x `viewportHeight`, clear buffers, and render the quad.

### Debug Edge Vertex Rendering
#### definition
- [S2, unofficial] A shader for rendering debug edge vertices as points, similar to DebugPointCloud but with different default color and alpha.
#### parameter
- [S2, unofficial] color: Vec3 uniform for the point color. Default value: vec3(1.0, 0.0, 0.0) (red) [S2, unofficial].
- [S2, unofficial] alpha: Float uniform for the point transparency. Default value: 0.25 [S2, unofficial].
#### code
- [S2, unofficial] void vertex() {
	POINT_SIZE = point_size;
}

void fragment() {
	ALBEDO = color;
	ALPHA = alpha;
}

### Overdraw Debug Visualization
#### definition
- [S3, unofficial] A debug view interpreting the attribute buffer's point count as color to visualize overdraw (pixels written to more than once).
#### parameter
- [S3, unofficial] Color mapping: Green indicates a pixel was written to once; Red indicates a pixel was written to 128 times or more; Yellow/Orange indicates values in between [S3, unofficial].

### Rendering Weight Visualization
#### definition
- [S4] A diagnostic tool that enables observation of scene geometry representation at the rendering weight level.

## Background
Debug and visualization techniques for voxel data have evolved alongside real-time rendering capabilities [G]. Modern pipelines integrate diagnostic overlays such as [Overdraw Debug Visualization](#overdraw-debug-visualization) to monitor performance bottlenecks in point cloud rendering [S3, unofficial], and [Rendering Weight Visualization](#rendering-weight-visualization) to analyze geometry representation in neural rendering contexts [S4].

## Sources
[S1] Friduric/voxel-cone-tracing, https://github.com/Friduric/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
[S2] dsvalerian/better-procedural-terrain, https://github.com/dsvalerian/better-procedural-terrain, fetched 2026-10-27 (unofficial)
[S3] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
[S4] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
