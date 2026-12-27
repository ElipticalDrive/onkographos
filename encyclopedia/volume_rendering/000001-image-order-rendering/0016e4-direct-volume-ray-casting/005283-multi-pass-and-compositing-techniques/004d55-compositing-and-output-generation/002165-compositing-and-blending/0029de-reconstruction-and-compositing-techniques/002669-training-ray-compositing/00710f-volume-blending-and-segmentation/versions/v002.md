# Volume Blending and Segmentation

Also called: BlendedVolumeData, ImageTexture3D segmentation

## Overview
Volume Blending and Segmentation combines multiple rendering styles or separate volume datasets to create composite, customizable presentations [S1]. It distinguishes itself from sibling methods by focusing on the high-level composition of distinct visual styles or independent data sources, rather than refining the compositing of a single ray's samples (as in [Training Ray Compositing](3785-training-ray-compositing.md)), sigma-based compositing ([Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md)), multi-view merging ([Multi-View Color Blending](12853-multi-view-color-blending.md)), segment coalescing ([Segment Coalescing Compositing](15558-segment-coalescing-compositing.md)), or Taichi-based rendering ([Volume Rendering (Taichi Forward Array)](20774-volume-rendering-taichi-forward-array.md)) [G].

## Shared principles
The family operates on compositional flexibility, allowing users to apply different visual enhancements to specific segments of a volume or to blend entirely separate volume datasets [S1]. This requires a mechanism to define segmentation boundaries or blending weights that map spatial regions or data attributes to specific rendering styles [G].

## Subtopics

### [Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md)
What it is: Focuses on sigma-based compositing. What sets it apart: Not given in the sources. When to choose it: Not given in the sources.

### [Multi-View Color Blending](12853-multi-view-color-blending.md)
What it is: Merges colors from multiple viewpoints. What sets it apart: Not given in the sources. When to choose it: Not given in the sources.

### [Segment Coalescing Compositing](15558-segment-coalescing-compositing.md)
What it is: Coalesces segment data. What sets it apart: Not given in the sources. When to choose it: Not given in the sources.

### [Volume Rendering (Taichi Forward Array)](20774-volume-rendering-taichi-forward-array.md)
What it is: Uses Taichi arrays for rendering. What sets it apart: Not given in the sources. When to choose it: Not given in the sources.

## Background
Documented in Volume 13, Issue 1, pp. 40-50, 2012, within the X3D framework for health hypermedia platforms [S1]. It provides methods to visually compose volume renderings by composing styles on individual volumes, selectively choosing styles for segments, and combining separate volumes [S1].

## Sources
[S1] NEW PLATFORMS FOR HEALTH HYPERMEDIA, https://doi.org/10.48009/1_iis_2012_40-50, fetched 2026-10-29
