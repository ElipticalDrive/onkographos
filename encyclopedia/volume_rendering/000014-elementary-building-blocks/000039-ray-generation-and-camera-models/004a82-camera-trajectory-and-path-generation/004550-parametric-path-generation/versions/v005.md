# Parametric Path Generation
## Overview
Parametric Path Generation constructs camera trajectories by mapping a scalar parameter to a sequence of camera poses, enabling smooth, continuous evaluation paths for novel view synthesis and visualization [S1, unofficial]. It differs from data-driven or optimization-based methods by relying on closed-form geometric functions to define position and orientation, ensuring deterministic path construction [G]. This family serves as the foundation for specific trajectory shapes like spirals, ellipses, and orbits, which are detailed in the child articles [G].
## Shared principles
Builds on the shared principles of [Camera Trajectory and Path Generation](6410-camera-trajectory-and-path-generation.md) [G].
## Subtopics

### [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md)
Generates a helical path with varying radius and height, suitable for scenes with significant depth variation [G]. Choose when the camera must traverse from near to far fields continuously [G].

### [Elliptical Camera Path Generation](7627-elliptical-camera-path-generation.md)
Generates an elliptical camera render path based on input poses, interpolating positions and orientations from a set of training views [G]. It differs from [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md) by allowing asymmetric scaling in the horizontal plane and optional vertical oscillation, and from [Spiral Camera Path Generation](1635-spiral-camera-path-generation.md) by maintaining a bounded trajectory rather than a continuously expanding helix [G].

### [Orbit Camera Path Generation](7811-orbit-camera-path-generation.md)
Creates a sequence of camera poses by rotating the camera position around a fixed focal point along a circular or spherical trajectory, maintaining a constant look-at direction toward the center [G]. It is distinguished by its constant radius and lack of vertical translation (unless explicitly varied), suitable for symmetric scenes [G].

### Composite Parametric Path Generation
Generates a composite render path consisting of axis-aligned and spiral paths based on the input poses and bounds [S1, unofficial]. The method evaluates a boolean configuration `comps` to determine which components to include: Y-axis path, X-axis path, Z-axis path, and spiral path [S1, unofficial]. It calculates scene statistics (`rads`) from the 90th percentile of input pose centers in the average camera's coordinate system [S1, unofficial]. The focal depth is computed using a harmonic mean of near and far bounds with a weight `dt=0.75` [S1, unofficial]. If `comps[0]` is true, a Y-axis path is added with radius `shrink_factor * rads[1]`; if `comps[1]` is true, an X-axis path with radius `shrink_factor * rads[0]`; if `comps[2]` is true, a Z-axis path with radius `shrink_factor * zdelta`; and if `comps[3]` is true, a standard spiral path is appended using `rads[2]=zdelta` [S1, unofficial].

## Background
The approach is used in neural rendering pipelines for generating evaluation trajectories from sparse input poses [S1, unofficial]. The specific historical origin and development timeline are not given in the sources [G].
## Sources
[S1] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
