# Image-Based and Impostor Rendering

## Overview
Image-Based and Impostor Rendering is a family of techniques that decouple the computationally expensive volume integration from the interactive viewing phase by precomputing 2D images (ray slices or key views) and compositing them as opacity light fields or textured impostors during interaction [G]. It solves the performance bottleneck of direct ray casting on large datasets by allowing unrestricted external viewpoints and arbitrary clipping surfaces to reveal interior details without re-rendering the volume [G]. Unlike direct ray casting or slice-based rendering, this family treats the volume as a set of 2D primitives, enabling interactive frame rates on standard graphics hardware by trading memory for speed [G]. It differs from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md), [Two-Pass Volume Rendering with Shadows](6520-two-pass-volume-rendering-with-shadows.md), and [Proxy Geometry and Slicing](15424-proxy-geometry-and-slicing.md) by avoiding explicit 3D mesh extraction or multi-pass shadow calculations, instead relying on 2D image compositing [G].

## Shared principles
The method relies on the decomposition of the 3D volume into a set of 2D planar images, referred to as **Ray Slices** or **Key Views** [G]. These images are treated as geometric primitives (typically quads) that are rasterized by the GPU [G]. The core mechanism involves:

1. **Precomputation**: The volume is rendered from a set of predefined viewpoints using a standard volume rendering algorithm (e.g., back-to-front compositing) [G].
2. **Ray Slice Generation**: For each viewpoint, a series of image-aligned clipping planes are defined. The volume is clipped between the plane and the viewpoint, and the remaining volume is rendered to produce a 2D RGBA image [G].
3. **Proxy Surface**: A geometric proxy surface (e.g., bounding sphere or isosurface) bounds the volume, defining the boundary between pre-rendered interior and interactive exterior [G].
4. **Key View Generation**: Ray slices are interpolated or composited based on the proxy surface depth to generate Key Views for interactive viewpoints [G].
5. **Interactive Rendering**: The proxy surface and Key Views are rendered as textured quads. The proxy surface is rendered first, and Key Views are composited behind it, allowing dynamic clipping to reveal interior structure without re-rendering [G].

## Subtopics

### [Image-based rendering integration](6969-image-based-rendering-integration.md)
Integrates volume rendering into a polygonal virtual environment by treating rendered volume images as impostors on quads, decoupling computation from display geometry via network distribution. Choose when interactive polygonal environments must coexist with high-fidelity volume visualization on limited client hardware.

### [Image-Based Volume Rendering](11273-image-based-volume-rendering.md)
Precomputes ray slices from multiple viewpoints and composites them as opacity light fields during interaction, allowing unrestricted external viewpoints and arbitrary clipping surfaces. Choose when interactive exploration of large datasets with dynamic clipping is required.

### [Key View Generation](11291-key-view-generation.md)
Synthesizes intermediate images from pre-computed ray slices and a geometric proxy surface, using depth-based interpolation to generate key views. Choose when smooth interpolation between pre-computed viewpoints is needed to reduce memory usage.

## Background
Not given in the sources.

## Sources
Not given in the sources.
