# 3D Ray Tracer

A ray tracer built from scratch in C++ using SDL2 for real-time display.

It supports reflections, refractions, shadows, texturing, anti-aliasing, and multithreaded rendering across multiple CPU cores.

## How to build

You need SDL2 and a C++17 compiler.

```bash
# macOS
brew install sdl2

# Linux
sudo apt install libsdl2-dev
```

Then:

```bash
make
./qbRay
```

The render will show up in an SDL window and automatically save to `output.bmp` when it's done. You can also press S to save at any time.

## What it does

- Traces rays recursively to handle reflection and refraction (with Snell's law and Fresnel effects)
- Blinn-Phong shading with ambient, diffuse, and specular lighting
- Shadow rays for hard shadows
- 2x2 supersampled anti-aliasing
- Checkerboard procedural texture with UV mapping
- Supports spheres, planes, and cylinders, all with full 3D transforms (translate, rotate, scale)
- Multiple point lights
- Multithreaded — splits work across all available cores using std::thread
- Exports to BMP

## Credit

The base ray tracer code was built following [QuantitativeBytes](https://www.youtube.com/c/QuantitativeBytes) on YouTube. I expanded on it by adding refraction with Fresnel blending, additional geometry types (planes, cylinders), a material/texture system, shadow rays, anti-aliasing, multithreaded rendering, and BMP export.

## The default scene

The scene that comes with the project has a checkerboard floor, a mirror sphere, a glass sphere with refraction, some colored matte/glossy spheres, a couple of cylinders, and three-point lighting.
