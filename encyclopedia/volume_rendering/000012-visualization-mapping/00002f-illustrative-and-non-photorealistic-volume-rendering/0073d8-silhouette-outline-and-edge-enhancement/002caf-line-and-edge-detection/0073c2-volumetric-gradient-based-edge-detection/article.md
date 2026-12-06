# Volumetric Gradient-Based Edge Detection


## Overview
Volumetric Gradient-Based Edge Detection is a family of non-photorealistic rendering techniques that identify and emphasize object boundaries by analyzing the spatial derivatives of the scalar volume field [G]. Unlike methods that rely on geometric primitives or image-space depth discontinuities, this family operates directly on the volumetric gradient field to highlight internal structures and surface topology [G]. It sets itself apart from siblings like [Line Illustration Detection](772-line-illustration-detection.md) by focusing on density and gradient magnitude rather than flow advection, and from [Hough Space Silhouette Detection](7957-hough-space-silhouette-detection.md) by using local differential properties instead of global parameter space voting [G].

## Shared principles
See [Line and Edge Detection](5341-line-and-edge-detection.md) for shared family principles [G].

## Subtopics

### [LOG-based Silhouette Detection](6322-log-based-silhouette-detection.md)
Identifies silhouette voxels using a precomputed Laplacian of Gaussian filter and thresholding, solving the performance bottleneck of exhaustive spatial searches. Chosen when sketch-like curves are needed without complex iso-surface extraction.

### [Contour Rendering](8471-contour-rendering.md)
Visualizes boundaries by leveraging gradient magnitude and viewing angle rather than direct data values or transfer functions. Produces sparse images containing only significant contours, avoiding visual clutter. Chosen when internal structures need highlighting without transfer function tuning.

### [Silhouette Edges](13930-silhouette-edges.md)
Emphasizes features within a density volume by rendering samples where the gradient is perpendicular to the view direction as opaque black lines. Limits edge visibility to a specific density range to prevent "thick line" artifacts. Chosen when perceptually relevant silhouette edges need to be overlaid on standard volume rendering.

## Background
Not given in the sources.

## Sources
Not given in the sources.
