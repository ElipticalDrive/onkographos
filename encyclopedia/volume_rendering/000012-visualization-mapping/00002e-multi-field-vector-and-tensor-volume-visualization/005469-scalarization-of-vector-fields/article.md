# Scalarization of Vector Fields
## Overview
Scalarization of Vector Fields converts multi-component vector data into single-value scalar fields to enable standard scalar rendering techniques like volume raymarching or isosurface extraction [G], as detailed in [Metric Scalar Field Rendering from Vector Fields](14065-metric-scalar-field-rendering-from-vector-fields.md). It sets itself apart from direct vector visualization methods (e.g., arrow glyphs or particle advection) by projecting vector data into metrics such as velocity magnitude, divergence, or curl, thereby discarding directional information to simplify the visual mapping [G].
## Shared principles
See [Multi-field, vector and tensor volume visualization](39-multi-field-vector-and-tensor-volume-visualization.md) for shared principles [G].
## Subtopics

### [Helicity Visualization](8393-helicity-visualization.md)
Maps the scalar helicity field to color and opacity to identify vortices and their rotation direction in fluid flows. It sets itself apart from siblings by explicitly utilizing the directional relationship between velocity and vorticity via a dot product, allowing distinction of vortex chirality through signed color mapping. Choose it when analyzing vortex chirality in fluid dynamics.

### [Metric Scalar Field Rendering from Vector Fields](14065-metric-scalar-field-rendering-from-vector-fields.md)
Converts multi-component vector field data into single-value scalar fields to enable standard scalar rendering techniques like volume rendering or isosurface extraction. It differs from direct vector visualization methods by projecting vector data into metrics such as velocity magnitude, divergence, or curl. Choose it when standard scalar rendering pipelines are required.

### [Derived Field Computation](19553-derived-field-computation.md)
Constructs new data fields by applying mathematical functions to base simulation fields or other previously computed derived fields. It solves the problem of accessing complex, non-native physical quantities without requiring the underlying simulation code to pre-calculate them. Unlike sibling methods that focus on specific visual scalarizations, this method provides the general computational framework for generating arbitrary point-wise or object-level quantities. Choose it for on-the-fly analysis and visualization of arbitrary derived quantities.

### Velocity Component Visualization
Visualizing specific components of the velocity field (e.g., x-component) to identify flow separation and reversal [S1, unofficial]. Map the smallest x velocity values (including negative values) to cyan and high opacity, and map the largest x velocity components to yellow and near transparency [S1, unofficial].

## Background
The specific color mapping of velocity components (cyan for low/negative, yellow for high) was demonstrated in "Volume Rendering for Computational Fluid Dynamics: Initial Results" by NASA in 1991 [S1, unofficial]. This work highlighted the utility of scalarizing vector components to reveal flow separation and vortex structures near aerodynamic surfaces [S1, unofficial].
## Sources
[S1] [PDF] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
