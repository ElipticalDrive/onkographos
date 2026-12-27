# Ray Tracer — CPU & GPU Implementations

A from-scratch ray tracer in two flavors: an offline **C++ CPU renderer** and a real-time **WebGL2 GPU renderer**. Implements the Phong reflection model, hard shadows, mirror reflections, and glass-like refraction through spheres.

<p align="center">
  <img src="images/scene_basic.png" width="240" alt="Basic scene" />
  <img src="images/scene_reflection.png" width="240" alt="Reflection" />
  <img src="images/scene_transparency.png" width="240" alt="Transparency" />
</p>

## Features

- Phong shading (ambient + diffuse + specular), hard shadows, recursive reflection and refraction
- Spheres, infinite planes with checkerboard, directional lights, spotlights
- Text-based scene file format with a simple parser
- 800 x 800 PNG output (Part 1) and real-time interactive rendering in the browser (Part 2)

## Scene File Format

Scenes are plain-text files where each line starts with a type character:

| Line | Parameters | Description |
|------|-----------|-------------|
| `e` | `x y z [screenDist]` | Eye position |
| `u` | `x y z [screenHeight]` | Up vector |
| `f` | `x y z` | Forward direction |
| `a` | `r g b` | Ambient light color |
| `d` | `x y z w` | Light — `w=0`: directional, `w!=0`: spotlight |
| `p` | `x y z angle` | Spotlight position and cutoff angle |
| `i` | `r g b` | Light intensity |
| `o` | `x y z w` | Opaque object — `w>0`: sphere, `w<=0`: plane |
| `r` | `x y z w` | Reflective object |
| `t` | `x y z w` | Transparent object (refraction on spheres only) |
| `c` | `r g b n` | Object color and shininess |

## Build and Run

**Part 1** — requires C++17 and `make`:

```bash
cd Part1
make
.\bin\main.exe   # Windows (run from Part1 directory)
./bin/main        # Linux / macOS
```

**Part 2** — open `Part2/WebGL-Raytracer-main/index.html` in a browser. Click to lock the pointer, then WASD + mouse to navigate.

## Project Structure

```
Part1/                        C++ CPU Raytracer
  src/
    main.cpp                  Ray tracing loop, Phong shading
    Sphere / Plane            Geometric primitives
    Light / SpotLight /       Light sources
      DirectionalLight
    Ray, Intersection,        Core ray tracing types
      Object, Ambient
    res/scenes/               Scene files
  include/
    glm/                      GLM math library
    stb/                      stb_image_write

Part2/                        WebGL GPU Raytracer
  WebGL-Raytracer-main/
    index.html, main.js       Entry point and render loop
    camera.js                 First-person camera
    sphere.js, plane.js       Scene objects
    light.js                  Light class
    shaders/                  GLSL vertex + fragment shaders
```
