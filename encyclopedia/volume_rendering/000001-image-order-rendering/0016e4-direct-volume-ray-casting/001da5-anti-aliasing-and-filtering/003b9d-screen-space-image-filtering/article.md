# Screen-Space Image Filtering


## Overview
Screen-Space Image Filtering refers to methods that modify an original image rendered in a vacuum by adding effects caused by participating media, using only information currently on the screen [S1, unofficial]. They operate on the final 2D image buffer rather than 3D scene geometry or volume data, distinguishing them from volume-order or ray-marching approaches [S1, unofficial]. This family is suited for real-time rendering on GPUs because operations can often be executed in parallel for each output pixel [S1, unofficial].

## Shared principles
The family treats images as discrete two-dimensional functions mapping pixel coordinates to color values [S1, unofficial]:
$$ L: \mathbb{N}^2 \rightarrow \mathbb{R}^3 $$
For each pixel position $\mathbf{x} \in \mathbb{N}^2$, the function yields the pixel color $L(\mathbf{x}) \in \mathbb{R}^3$ [S1, unofficial]. The color components (red, green, blue) are non-negative real numbers [S1, unofficial].
For High Dynamic Range (HDR) images, the ratio between the darkest and lightest pixel colors can be very high, so each color channel is assumed to have values in the range $[0, +\infty)$ [S1, unofficial].
These methods are constrained to information currently present on the screen and cannot utilize data for objects behind the camera or occluded geometry not visible in the current frame [S1, unofficial].

## Background
The authors refer to these techniques as "screen-space" because they rely exclusively on information currently on the screen [S1, unofficial]. The approach assumes the scene can already be rendered without media effects, after which the original image is modified [S1, unofficial]. These methods are popular in real-time GPU rendering due to their parallelizability per output pixel [S1, unofficial]. The notation and basic concepts for these approaches were detailed in Chapters 3, 4, and 5 of the source thesis [S1, unofficial].

## Sources
[S1] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
