# Illustrative and Non-Photorealistic Rendering Styles


## Overview
This family encompasses methods that apply non-photorealistic rendering (NPR) techniques to volumetric data to enhance the perception of structure, shape, orientation, and depth [G]. Unlike traditional physics-based volume rendering, which often results in ambiguous structural interpretation due to the continuous nature of volumetric data, these methods decouple illumination from physical light transport to modulate color and opacity based on local volumetric properties [G]. They are distinguished from surface-based NPR by deriving features from continuous 3D scalar or vector field properties rather than well-defined geometric surfaces [G]. This family sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) and [Illustrative Rendering](14479-illustrative-rendering.md) by providing a general framework for scalar fields, whereas others target vector fields or artistic strokes [G].

## Shared principles
See [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md) for the family's shared principles [G].

## Subtopics

### [Volume Illustration](810-volume-illustration.md)
A unified framework that augments physics-based rendering with NPR techniques like boundary detection and tone shading. It sets itself apart from siblings by focusing on general scalar field enhancement without specific artistic constraints. It is chosen when a general enhancement of structural perception in volumetric data is needed.

### [Illustrative Rendering](14479-illustrative-rendering.md)
Combines Phong shading, half-tone hatching, and silhouette outlines specifically for 3D vector fields (streamtapes). It sets itself apart by targeting flow visualization and avoiding complex line patterns on narrow objects. It is chosen for visualizing 3D vector fields where structural clarity is critical.

### [Volume Painting](19398-volume-painting.md)
Simulates artistic brush-strokes using user-defined directional texture maps and Perlin noise. It sets itself apart by generating painterly effects through stroke direction and width simulation. It is chosen when an artistic, brush-stroke aesthetic is desired.

### [Illustrative Style Selection and Attribute Tuning](19705-illustrative-style-selection-and-attribute-tuning.md)
A strategy for classifying anatomical objects into focus, context, and container categories to apply specific styles (silhouettes, shading, transparency). It sets itself apart by explicitly defining a tripartite classification system to manage visual hierarchy. It is chosen to reduce visual clutter and guide viewer attention in complex medical scenes.

## Background
The concept of decoupling illumination from physical light transport in volume rendering was introduced to address the limitations of photorealistic rendering in conveying structural information [G]. Volume Illustration, a foundational method in this family, was developed to enhance the perception of shape and depth in volumetric data by applying stylized enhancements such as silhouettes and tone shading [810-volume-illustration.md]. Subsequent methods like Illustrative Rendering and Volume Painting extended these principles to specific data types (vector fields) and artistic styles (brush strokes) [14479-illustrative-rendering.md, 19398-volume-painting.md]. The classification-based approach (Focus/Context/Container) was developed to manage visual hierarchy in complex anatomical visualizations [19705-illustrative-style-selection-and-attribute-tuning.md].

## Sources
Not given in the sources.
