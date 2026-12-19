# Illustrative and Non-Photorealistic Rendering Styles
## Overview
This family applies non-photorealistic rendering (NPR) techniques to volumetric data to enhance the perception of internal structure, shape, orientation, and depth [G]. Unlike standard direct volume rendering (DVR), it decouples illumination from physical light transport, using mathematical functions of view direction, light direction, and local volumetric properties to modulate color and opacity [G]. It distinguishes itself from surface-based NPR by determining features through the analysis of continuous local volumetric properties rather than explicit mesh extraction [G]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) and [Volume Painting](19398-volume-painting.md) by providing a general framework for stylized lighting and feature abstraction [G].
## Shared principles
The shared principles for this family are defined in the parent article [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md) [G].
## Subtopics

### [Volume Illustration](810-volume-illustration.md)
Volume illustration is a non-photorealistic rendering (NPR) framework that augments physics-based direct volume rendering (DVR) with stylized techniques to enhance the perception of structure, shape, orientation, and depth in volumetric data. It solves the problem of ambiguous internal structure in traditional DVR by modulating opacity and color based on local volumetric properties rather than relying solely on scalar value classification. Unlike surface-based NPR, which operates on well-defined geometric surfaces, volume illustration determines feature areas through the analysis of continuous local volumetric properties, such as gradients, to detect silhouettes and boundaries without explicit mesh extraction. It distinguishes itself from classification-based methods by defining features on the basis of local volume characteristics rather than volume sample value.

### [Illustrative Rendering](14479-illustrative-rendering.md)
Illustrative rendering is a post-processing pipeline that combines Phong shading, half-tone hatching shadows, and silhouette outlines to create an illustrative visualization of streamtapes, enhancing depth and structural perception. It differs from procedural texture maps like Hummel et al. [HGH*10] by avoiding complex line stripe patterns on narrow streamtape objects, which would increase visual complexity.

### [Volume Painting](19398-volume-painting.md)
Volume Painting is a non-photorealistic volume rendering technique that visualizes 3D datasets with artistic brush-strokes controlled by user-defined directional texture maps. Unlike general volume rendering which produces photorealistic results, it simulates the brush-stroke of traditional painting in 3D space by combining volumetric rendering with vector fields derived from texture maps. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) by explicitly using user-defined directional textures to control stroke orientation and Perlin noise to modulate stroke width and texture, rather than relying solely on geometric features or fixed artistic styles.

### [Illustrative Style Selection and Attribute Tuning](19705-illustrative-style-selection-and-attribute-tuning.md)
This method classifies anatomical objects into focus, context, and container categories to select appropriate rendering styles, shading, transparency, color, and silhouettes for expressive combined illustrations. It establishes a visual hierarchy by mapping specific stylistic attributes to each category rather than relying on uniform rendering.

## Background
Not given in the sources.
## Sources
