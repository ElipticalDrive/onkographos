# Streamline Rendering (Lines)
Also called: Streamline Tube Rendering
## Overview
Streamline Rendering (Lines) visualizes vector fields by rendering streamlines as fully modeled cylindrical tubes to represent 3-D structure [S1, unofficial]. It distinguishes itself from basic line rendering by providing volumetric appearance and depth cues, though it incurs higher rendering costs compared to simpler line representations [S1, unofficial].
## How it works
### Inputs and outputs
- **Inputs**: Streamline path data (vertices), associated flow properties (e.g., velocity magnitude), and rendering parameters [G].
- **Outputs**: Rasterized image with cylindrical tube geometry [G].

### Data structures
The implementation utilizes OpenGL Vertex Buffer Objects (VBOs) to store geometry and attributes [S2, unofficial].
- `m_verticesVbo`: Stores line vertices.
  - Type: `GL_ARRAY_BUFFER`
  - Size: `m_linesCount * m_maxGeometrySamples * sizeof(float3)`
- `m_colorsVbo`: Stores line colors.
  - Type: `GL_ARRAY_BUFFER`
  - Size: `m_linesCount * m_maxGeometrySamples * sizeof(float3)`

### Steps
1. **Generate Geometry**: Construct fully modeled cylindrical tubes along the streamline paths [S1, unofficial].
2. **Buffer Data**: Upload vertex positions and colors to `m_verticesVbo` and `m_colorsVbo` respectively [S2, unofficial].
3. **Render**: Draw the tube geometry [S1, unofficial].
   - Rendering fully modeled tubes takes more time than simpler line representations [S1, unofficial].
   - Shading options include:
     - Rendering a wide dark line followed by a narrower brighter line in front of it, using depth buffer visibility testing to produce an outlined or haloed line effect [S1, unofficial].
     - Simulating cylindrical shading using a texture map [S1, unofficial].
     - Computing the average color integrated across the width of the projected cylinder using an analytic formula based on viewing and lighting directions [S1, unofficial].

### Parameters
- **Tube Radius**: Not given in the sources.
- **Shading Mode**: Not given in the sources.

### Edge cases and pitfalls
- **Performance**: Fully modeled cylindrical tubes require more rendering time compared to simpler line representations [S1, unofficial].
- **Clutter**: Dense streamlines can cause visual clutter [S1, unofficial]. Techniques such as rendering a wide dark line followed by a narrower brighter line (halo effect) or selectively placing lines near significant features (vortices, high velocity) can mitigate this [S1, unofficial].

## Subtopics

### [Analytic Cylinder Shading](22498-analytic-cylinder-shading.md)
Analytic Cylinder Shading renders streamlines by computing the average color integrated across the width of the projected cylinder. It provides a volumetric appearance without the cost of fully modeled 3D tubes, distinguishing it from basic line rendering, by evaluating a closed-form analytic formula based on viewing and lighting directions rather than sampling a texture.

### Stroke Based Rendering
#### Definition
An automatic non-photorealistic rendering (NPR) approach for illustrating vector fields by placing discrete elements called strokes, rather than drawing lines, tubes, or ribbons [S3].

#### Steps
1. Render strokes as opaque untextured geometry with z-buffer on, prior to rendering the volume as textured polygons, OR render them in an additional third pass [S3].
2. Indicate direction of the streamline using a fading tail [S3].
3. Color streamlines according to a property of the flow field (e.g., velocity magnitude) to provide additional information [S3].

#### Parameters
- **Stroke Length**: Shorter strokes show direction information better; longer strokes reveal structural information better [S3].
- **Saturation and Brightness Levels**: Must be chosen carefully because dense, intertwined color lines generally do not present structural information well [S3].

#### Pitfalls
- Volume Line Integral Convolution (LIC) has a preprocessing cost that is too costly for interactive exploration; therefore, traditional streamline tracing is chosen instead [S3].

## Operating characteristics
- **Time Complexity**: Rendering fully modeled cylindrical tubes takes more time compared to simpler line representations [S1, unofficial].
- **Memory Complexity**: Requires storage for vertices and colors in VBOs, sized by `m_linesCount * m_maxGeometrySamples` [S2, unofficial].
- **Strengths**: Provides 3-D structure and volumetric appearance [S1, unofficial].
- **Limitations**: Higher rendering cost than lines; dense streamlines can clutter the view [S1, unofficial].
- **When to use**: When 3-D structure of the vector field is critical and performance allows for tube rendering [S1, unofficial].
- **When not to use**: When interactive performance is required and lines or strokes are sufficient [S3].

## Background
Streamline rendering as cylindrical tubes is discussed in the context of scientific visualization and vector field representation [S1, unofficial]. The technique is attributed to Schussman [S1, unofficial]. Stroke-based rendering for vector fields is an NPR approach that avoids the high preprocessing cost of Volume Line Integral Convolution (LIC) [S3].

## Sources
[S1] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S2] NightElfik/Vector-field-visualization-using-cuda NightElfik/Vector-field-visualization-using-cuda on GitHub, https://github.com/NightElfik/Vector-field-visualization-using-cuda, fetched 2026-10-29 (unofficial)
[S3] PDF Visualization of Multidimensional, Multivariate Volume Data Using ..., https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/pg-086_stompel_a_NEW.pdf, fetched 2026-10-28
