# Opaque Render Source

Also called: Annotation Rendering, LineSource, OpaqueSource, OpaqueSource Rendering

## Overview
Opaque Render Sources are a class of `RenderSource` objects used to render fully opaque geometric structures—such as lines, points, boxes, grids, and vectors—onto a volume rendering scene [S1, S2]. Unlike `VolumeSource` objects which render semi-transparent volumetric data via transfer functions, Opaque Sources provide high-contrast annotations for locations, particles, regions, or simulation boundaries [S1]. They are integrated into the scene and processed during the ray-tracing pass alongside other sources to produce the final image [S1].

## How it works
### Inputs and Outputs
The input consists of a `Scene` object containing one or more `RenderSource` instances and a `Camera` object defining the view [S1, S2]. The output is a 2D image array representing the composite of all sources, where opaque sources overlay semi-transparent volume data based on depth [S1].

### Data Structures
The `OpaqueSource` class inherits from `RenderSource` [S2]. Specific implementations like `PointSource` store geometric data in the following structures: `positions` is an `array_like` of shape $(N, 3)$ storing $(x, y, z)$ coordinates, assumed to be in code units if no units are specified [S2]. `colors` is an optional `array_like` of shape $(N, 4)$ storing RGBA values in the floating-point range $[0.0, 1.0]$ [S2]. `radii` is an optional `array_like` of shape $(N)$ storing point radii in pixels [S2]. `color_stride` is an optional `int` specifying the stride for accessing color data [S2].

### Algorithm Steps
1. Initialize a specific Opaque Source instance with geometric parameters [S2].
2. Add the Opaque Source object to the `Scene` using `scene.add_source(source)` [S1, S2].
3. Optionally set a z-buffer via `set_zbuffer(zbuffer)` to manage depth sorting [S2].
4. Call `scene.render()` or `scene.volume_render()` to trigger the rendering process [S1].
5. The renderer casts rays through all `RenderSources` in the scene and composites the results into the final image [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# 1. Define point data
npoints = 1000
positions = np.random.random([npoints, 3]) * 1000  # Code units
colors = np.random.random([npoints, 4])
colors[:, 3] = 1.0  # Full opacity
radii = np.ones(npoints) * 5  # Pixels

# 2. Create the Opaque Source
points_source = PointSource(
    positions=positions,
    colors=colors,
    radii=radii
)

# 3. Initialize scene and add source
scene = Scene()
scene.add_source(points_source)

# 4. Render triggers ray tracing through all sources
image = scene.render()
```

### Edge Cases and Pitfalls
Units mismatch between `VolumeSource` (physical units) and `OpaqueSource` (code units) causes misalignment [S2]. The `colors` array includes an alpha channel that must be set to $1.0$ to ensure full opacity [S2].

## Subtopics

### PointSource
A rendering source for opaque points in the scene [S2]. It allows adding $N$ points with specified positions, colors (RGBA), and radii (in pixels) [S2]. It is chosen when the goal is to annotate specific particle locations or discrete data points within the volume [S1]. It inherits from `OpaqueSource` and supports `color_stride` for memory-efficient color array access [S2].

### LineSource
A rendering source for opaque lines [S1]. It is used to draw lines connecting different regions or vertices, such as outlining regions or continents [S1]. It inherits from `OpaqueSource` [S2].

### BoxSource
An annotation source that draws bounding boxes in data space [S1]. It is used to highlight specific regions or simulation boundaries [S1]. It inherits from `OpaqueSource` [S2].

### GridSource
An annotation source that draws grid information in data space [S1]. It is used to visualize the underlying mesh or grid structure of the simulation [S1]. It inherits from `OpaqueSource` [S2].

### CoordinateVectorSource
An annotation source that provides vector orientation within the image [S1]. It is used to display vector fields or directional indicators at specific locations [S1]. It inherits from `OpaqueSource` [S2].

## Operating characteristics
*Time Complexity:* Not given in the sources.
*Memory Complexity:* Not given in the sources.
*Strengths:* Provides high-contrast, unambiguous annotations that are not affected by transfer function opacity settings [S1]. Useful for debugging and highlighting specific features like grid cells or particle locations [S1].
*Limitations:* Only supports fully opaque structures [S1].
*When to use:* When annotating specific locations, particles, regions, or grid structures in a volume rendering [S1].

## Background
Opaque Render Sources were introduced as part of the `yt` visualization library's volume rendering framework [S1, S2]. They extend the `RenderSource` base class to support geometric annotations alongside volumetric data [S2]. The framework allows users to combine semi-transparent volume rendering with fully opaque geometric overlays to create annotated scientific visualizations [S1].

## Sources
[S1] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S2] RenderSource yt.visualization.volume_rendering.render_source.RenderSource, https://yt-project.org/doc/reference/api/yt.visualization.volume_rendering.render_source.html, fetched 2026-10-29
