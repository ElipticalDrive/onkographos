# Brick Map Geometric Primitive Shading

Also called: Shaded brick map geometric primitive

## Overview
Brick Map Geometric Primitive Shading applies surface shaders to the coarse, voxel-based approximation of a surface defined by a brick map [S1]. It solves the problem of rendering complex geometry stored in brick maps with standard surface materials or procedural patterns, distinct from the raw unshaded appearance [S1]. Unlike [Custom Shading Models](3660-custom-shading-models.md) which may rely on precise analytical normals, this method operates on a discrete voxel structure where the surface is an approximation, requiring specific handling for ray-tracing biases and baked parameters [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A brick map file containing geometric primitives, and a surface shader definition (e.g., `paintedplastic` or `matte`) [S1].
*   **Output:** A rendered image where the brick map geometry is colored and shaded according to the applied shader [S1].

**Data Structures:**
The brick map data structure stores geometric primitives as voxels [S1]. Surface parameters required by the shader, such as $(s,t)$, $(u,v)$, or $P_{\text{ref}}$, must be pre-computed and baked into the brick map data during creation, similar to how position ($P$), normal ($N$), color ($C_s$), and opacity ($O_s$) are baked [S1].

**Steps:**
1.  Define a surface shader compatible with the renderer [S1].
2.  Apply the shader to the `Geometry "brickmap"` primitive in the scene description file [S1].
3.  Bake any shader-dependent parameters into the brick map file if the shader does not compute them from global position $P$ [S1].
4.  Set the ray tracing bias attribute to a high value to mitigate self-intersection artifacts caused by the coarse voxel approximation [S1].
5.  The renderer evaluates the shader at shading points on the brick map surface [S1].

**Formulas and Logic:**
For a procedural checkerboard shader based on position $P$:
$$ x = \text{frequency} \times \text{xcomp}(P) $$
$$ x = x - \lfloor x \rfloor $$
$$ y = \text{frequency} \times \text{ycomp}(P) $$
$$ y = y - \lfloor y \rfloor $$
$$ c_x = \begin{cases} 1 & \text{if } x > 0.5 \\ 0 & \text{otherwise} \end{cases} $$
$$ c_y = \begin{cases} 1 & \text{if } y > 0.5 \\ 0 & \text{otherwise} \end{cases} $$
$$ C_i = \begin{cases} 1 & \text{if } c_x == c_y \\ \text{white} & \text{otherwise} \end{cases} $$
$$ O_i = 1 $$
Where $C_i$ is the output color, $O_i$ is the output opacity, and $\lfloor \cdot \rfloor$ denotes the floor function [S1].

**Parameters:**
*   **Ray Tracing Bias:** Must be set high (e.g., `0.1`) to avoid "surface acne" (false self-intersections) [S1].
*   **Frequency:** Controls the density of procedural patterns [S1].

**Pitfalls:**
*   **Surface Acne:** Because brick voxels are a coarse approximation of the true surface, ray tracing bias must be high to prevent false self-intersections, and finding the proper value is a general problem for this primitive [S1].
*   **Performance:** Ray-traced ambient occlusion and indirect diffuse illumination are slow because no information is shared between shading points (the `maxvariation` attribute is ignored) [S1].
*   **Overhead:** Running a constant shader on a brick map produces the same visual result as no shader but takes longer due to shader setup overhead [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shader_checkerxy(P, frequency=1.0):
    x = frequency * P[0]
    y = frequency * P[1]
    x = x - math.floor(x)
    y = y - math.floor(y)
    cx = 1 if x > 0.5 else 0
    cy = 1 if y > 0.5 else 0
    if cx == cy:
        Ci = (1.0, 1.0, 1.0)
    else:
        Ci = (1.0, 0.0, 0.0)
    Oi = 1.0
    return Ci, Oi
```

## Subtopics

### Brick Map Displacement Shading
This variant applies procedural displacement to the brick map geometry using a displacement shader specified via the `Displacement` attribute with `scale` and `freq` parameters, typically paired with `Surface "null"` [S1]. It sets itself apart by modifying vertex positions and recalculating normals procedurally rather than relying on baked geometry [S1]. Choose it when procedural surface deformation is required for brick maps, noting that ray-traced shadows and reflections will ignore the displacement [S1].

### Brick Map Opacity/Transparency Shading
This variant defines transparency patterns (e.g., checkered) based on position $P$ to control voxel alpha compositing directly from shader logic [S1]. It sets itself apart by allowing per-voxel opacity modulation without external texture lookups [S1]. Choose it when procedural transparency is needed, but be aware that semitransparent voxels may appear too opaque due to data storage redundancy across multiple voxels [S1].

## Operating characteristics
*   **Time Complexity:** Shading is slower than unshaded rendering due to shader setup overhead [S1]. Ray-traced ambient occlusion and indirect diffuse illumination are particularly slow because information is not shared between shading points [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** A constant shader yields identical visuals to no shader but incurs additional setup time [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Enables standard surface shaders to be applied to brick map geometry [S1].
*   **Limitations:** Coarse voxel approximation requires high ray tracing bias to avoid artifacts [S1]. Displacement shading does not support ray tracing [S1]. Transparency can suffer from over-accumulation due to voxel storage redundancy [S1].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The brick map geometric primitive is a technique for representing complex geometry as a collection of voxels, originally described in the context of the RenderMan Shading Language and RIB file format [S1]. It is used for rendering complex geometry approximated by brick voxels with standard surface materials [S1].

## Sources
[S1] The Brick Map Geometric Primitive - smartcg.com, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
