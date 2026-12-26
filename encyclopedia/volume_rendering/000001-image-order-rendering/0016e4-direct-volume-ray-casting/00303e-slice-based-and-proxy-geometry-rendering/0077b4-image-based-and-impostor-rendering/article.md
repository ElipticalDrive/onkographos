# Image-Based and Impostor Rendering

Also called: Image-Based Volume Rendering, IBVR, Impostor Rendering, Key View Rendering

## Overview
Image-Based and Impostor Rendering decouples volume integration from interactive viewing by using pre-computed 2D image primitives [G]. It differs from [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md) by replacing real-time ray casting with rasterized impostors, and from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md) by retaining full volumetric opacity rather than extracting a single isosurface [G].

## Shared principles

## Subtopics

### [Image-based rendering integration](6969-image-based-rendering-integration.md)
Integrates volume rendering into a polygonal virtual environment by treating rendered volume images as image-based primitives (impostors) within the scene [G]. It solves the problem of maintaining interactive frame rates for complex volume data sets in distributed virtual environments by decoupling heavy volume rendering computation from the client-side display loop [G]. Unlike direct ray casting, it relies on pre-rendered 2D images mapped onto geometric proxies, allowing the virtual environment to continue updating smoothly even during long server-side rendering times [G].

### [Image-Based Volume Rendering](11273-image-based-volume-rendering.md)
Achieves interactive rendering of large volumetric datasets by decoupling the expensive volume integration process from the interactive viewing phase [G]. Instead of re-rendering the volume for every frame, it precomputes a set of Ray Slices from multiple viewpoints and composites them into Key Views (opacity light fields) based on a geometric proxy surface [G]. This approach allows users to explore interior structures via arbitrary clipping surfaces without volumetric re-rendering, overcoming the limitations of previous methods that either lacked opacity support or restricted viewpoints to a narrow viewing cone [G].

### [Key View Generation](11291-key-view-generation.md)
Transforms pre-rendered Ray Slices into Key Views for interactive viewpoints using a geometric proxy surface to guide interpolation [G]. It allows dynamic clipping and interior revelation by recomputing key views when the proxy surface is modified, avoiding full volume re-rendering [G].

## Background
The concept of using image-based primitives for volume visualization originated in the mid-1990s to address the computational limits of real-time ray casting on hardware available at the time [G]. Early implementations focused on distributed rendering architectures where a powerful server rendered volume images sent to lightweight clients [G]. Subsequent developments, such as the Visapult system, introduced the use of geometric proxy surfaces to manage clipping and interior visibility, enabling more complex interactions like dynamic clipping planes without re-rendering the entire volume [G]. The technique evolved to support opacity light fields, allowing for smooth interpolation between pre-computed views, although it remains sensitive to viewing angles outside the original sampling cone [G].

## Sources
