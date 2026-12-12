# Line Illustration Detection

Also called: Analytical and pixel-based line detection, Line detection in NPR

## Overview
Line Illustration Detection encompasses techniques for detecting and rendering lines in non-photorealistic rendering, generally optimized for different circumstances [S1, unofficial]. It distinguishes itself from sibling methods by categorizing detection into two fundamental paradigms: analytical approaches, which are vector-oriented and resolution-independent, and pixel-based methods, which are faster and simpler to implement [S1, unofficial].

## Shared principles
Shared principles for this family are defined in [Line and Edge Detection](5341-line-and-edge-detection.md).

## Subtopics

### [Principal Direction Line Texture](783-principal-direction-line-texture.md)
Principal Direction Line Texture is a non-photorealistic volume rendering technique that visualizes isosurfaces by advecting particles along the principal curvature directions of the volume data. It addresses the challenge of communicating surface shape in volumetric datasets by generating line textures that follow principal curvature directions. Unlike pixel-based edge detection methods, this approach is viewpoint-independent and can visualize multiple isosurfaces simultaneously by treating particle paths as a 3D line texture.

### Copper Plate Etching Simulation
A technique simulating copper plate etching by intersecting a scene with closely-spaced, equidistant, parallel planes to detect surface curves [S1, unofficial]. The process involves intersecting the scene with a set of closely-spaced, equidistant, parallel planes, using a modified ray tracer to detect the surface curves resulting from these intersections, and using G-buffers containing geometric properties such as colour and depth to modulate the final line style [S1, unofficial].

## Background
Line illustration techniques have been proposed for various circumstances, with practical issues in properly detecting and rendering lines being a necessary consideration for many NPR systems [S1, unofficial]. Approaches generally fall into two categories: analytical and pixel-based [S1, unofficial]. Analytic approaches are more general and flexible; being vector-oriented, these techniques are resolution-independent and can easily be transformed without creating artifacts [S1, unofficial]. In instances where explicit analytical representations of models are not readily available, pixel-based methods (such as Saito and Takahashi's G-buffers) provide an alternative [S1, unofficial]. In general, pixel-based methods are faster and simpler to implement than analytical methods [S1, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
