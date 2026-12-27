# Ray Tracer

A ray tracer written from scratch in C++, rendering a scene with reflections, refraction, shadows and textured objects.

![Rendered scene](images/scene.png)

## Features

- **Custom geometry:** spheres, planes, capped cylinders and cones, with ray–object intersection for each
- **Lighting:** Phong shading with multiple light sources, shadows and specular highlights
- **Reflection and refraction:** mirror surfaces, transparent objects and refraction using Snell's law
- **Texturing and transforms:** image-mapped and procedural textures, plus object-space transformations
- **Stochastic sampling:** anti-aliasing and depth of field via supersampling

## Build & Run

**Requirements:** CMake, GLM, FreeGLUT and a C++ compiler

Build and run with CMake and the scene will render.

- Base render takes about 8 seconds
- Anti-aliasing and depth of field are toggled with booleans at the top of `RayTracer.cpp` (only one can be enabled at a time), and take about 20 seconds

## About

Individual university project in computer graphics, 2025. See [Report.pdf](Report.pdf) for the original report.
