# Brick Map Geometric Primitive Shading

Also called: Shaded brick map geometric primitive

## Overview
Brick Map Geometric Primitive Shading applies surface shaders to the coarse voxel-based surface representation of a brick map primitive [S1]. It solves the problem of rendering complex, implicit-like surfaces defined by brick maps with standard surface materials or procedural patterns [S1]. Unlike its siblings, this method operates on a discrete voxel grid approximation, requiring parameters to be baked into the brick map data during creation and necessitating high ray-tracing bias to prevent self-intersection artifacts [S1].

## How it works
The method involves defining a surface shader and applying it to a `brickmap` geometry primitive [S1]. The shading process relies on the geometric parameters (position $P$, normal $N$) and potentially baked parameters (texture coordinates $(s,t)$ or $(u,v)$, point references $Pref$) stored within the brick map data structure [S1].

### Inputs and Outputs
*   **Input:** Brick map file (`.bkm`), surface shader code, and transformation matrices [S1].
*   **Output:** Final color $C_i$ and opacity $O_i$ for each visible surface point [S1].

### Data Structures
The brick map primitive stores voxel data [S1]. Key baked attributes include surface position $P$, surface normal $N$, shading color $C_s$, and shading opacity $O_s$ [S1]. Optional baked parameters include texture coordinates $(s,t)$ or $(u,v)$, and point references $Pref$ [S1]. Exact field sizes and bit packing are Not given in the sources.

### Steps
1.  **Shader Definition:** Define a surface shader (e.g., `paintedplastic`, `matte`, or a custom procedural) [S1].
2.  **Geometry Application:** In the rendering description file, associate the surface shader with the `brickmap` geometry using `Surface` and `Geometry` statements [S1].
3.  **Ray Tracing Setup:** Enable ray tracing visibility and set the `trace` attribute `bias` to a high value to prevent false self-intersections [S1].
4.  **Shading Computation:** Evaluate the shader at intersection points, computing patterns or occlusion based on position or baked data [S1].
5.  **Output Assembly:** Combine computed color and opacity for compositing [S1].

### Formulas
*   Checkerboard pattern coordinates: $x_{frac} = \text{frequency} \cdot x - \lfloor \text{frequency} \cdot x \rfloor$, $y_{frac} = \text{frequency} \cdot y - \lfloor \text{frequency} \cdot y \rfloor$ [S1].
*   Cell indices: $c_x = 1$ if $x_{frac} > 0.5$ else $0$, $c_y = 1$ if $y_{frac} > 0.5$ else $0$ [S1].
*   Displacement magnitude: $d = \text{scale} \cdot \sin(\text{freq} \cdot y_{obj})$ [S1].
*   Displaced position: $P_{new} = P + d \cdot (1, 0, 0)$ [S1].

### Parameters
*   Ray tracing bias is typically set to 0.1 [S1].
*   Checkerboard frequency, displacement scale, and displacement frequency are user-defined [S1].

### Edge Cases and Pitfalls
Brick voxels are a coarse approximation of the true surface, requiring high ray-tracing bias to avoid "surface acne" (false self-intersections) [S1]. Finding the proper bias value is a general problem for this primitive [S1]. Ray-traced ambient occlusion and indirect diffuse illumination are slow because no information is shared between shading points (`maxvariation` is ignored) [S1]. Running a constant shader produces the same visual result as no shader but incurs shader setup overhead [S1]. Discontinuous displacement shaders cause "torn" geometry with holes [S1]. Ray tracing of brick maps with displacement shading is not implemented; displacement is ignored for ray tracing but works for directly visible surfaces [S1]. Semitransparent voxels appear too opaque because each surface point is stored in up to eight voxels (data stored two voxels deep), causing excessive opacity during alpha compositing [S1].

### Pseudocode
The following Python-like pseudocode illustrates the procedural checkerboard and displacement shaders applied to a brick map, as described in the source [S1]. It assumes access to position $P$ and standard math functions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def surface_checkerxy(P, frequency=1.0):
    """Procedural checkerboard shader for Brick Map Geometric Primitive."""
    x = frequency * P.x
    y = frequency * P.y
    x_frac = x - math.floor(x)
    y_frac = y - math.floor(y)
    cx = 1 if x_frac > 0.5 else 0
    cy = 1 if y_frac > 0.5 else 0
    if cx == cy:
        Ci = (1.0, 1.0, 1.0)  # White
    else:
        Ci = (1.0, 0.0, 0.0)  # Red
    Oi = 1.0
    return Ci, Oi

def surface_checkerxyopacity(P, Cs, frequency=1.0):
    """Checkerboard shader with transparency."""
    x = frequency * P.x
    y = frequency * P.y
    x_frac = x - math.floor(x)
    y_frac = y - math.floor(y)
    cx = 1 if x_frac > 0.5 else 0
    cy = 1 if y_frac > 0.5 else 0
    if cx == cy:
        Ci = (0.0, 0.0, 0.0)  # Black
        Oi = 0.0               # Transparent
    else:
        Ci = Cs                # Use baked color
        Oi = 1.0               # Opaque
    return Ci, Oi

def displacement_xydisp(P, N, scale=1.0, freq=1.0):
    """Displacement shader displacing surface along the x-axis."""
    P_obj = apply_transform("object", P)  # Position in object space [S1]
    y = P_obj.y
    disp = scale * math.sin(freq * y)     # Displacement magnitude [S1]
    P_new = (P.x + disp, P.y, P.z)        # Displace along x-axis [S1]
    N_new = compute_normal(P_new)         # Compute new normal [S1]
    return P_new, N_new
```

## Subtopics

### Brick Map Displacement Shading
Applies displacement shaders to the brick map geometry using the `Displacement` attribute in the RIB file [S1]. It allows for geometric modification of the voxel surface [S1]. Implementation requires specifying parameters like `scale` and `freq` [S1]. Use `Surface "null"` if only displacement is desired [S1]. The shader transforms $P$ to object space, calculates displacement magnitude using the sine of $y$, displaces $P$ along the x-axis, and recalculates the normal $N$ [S1]. Discontinuous (non-smooth) displacements result in "torn" geometry with holes [S1]. Ray tracing of brick maps with displacement shading is not implemented; displacement is ignored for ray tracing but works for directly visible surfaces [S1].

### Brick Map Opacity/Transparency Shading
Uses surface shaders to define transparency patterns on the brick map [S1]. Shaders like `checkerxyopacity` set $C_i$ and $O_i$ based on position [S1]. Transparent voxels ($O_i=0$) and opaque voxels ($O_i=1$) are rendered correctly [S1]. Semitransparent voxels can appear too opaque because each surface point is stored in up to eight voxels (data stored two voxels deep) [S1]. When rendered, these are alpha-composited using their opacities, resulting in excessive opacity [S1].

## Operating characteristics
*   **Performance:** Ray-traced ambient occlusion and indirect diffuse illumination are computationally expensive because no information is shared between shading points (`maxvariation` is ignored) [S1].
*   **Visual Quality:** The coarse voxel approximation requires high ray tracing bias to avoid self-intersection artifacts ("surface acne") [S1].
*   **Transparency Artifacts:** Alpha compositing of redundant voxel data can lead to overly opaque semitransparent regions [S1].
*   **Displacement Limitations:** Displacement shading does not support ray tracing; it only affects directly visible surfaces [S1].
*   **Scaling:** Not given in the sources.
*   **When to use:** Use when applying standard surface materials or procedural patterns to voxel-based implicit surfaces [S1].
*   **When not to use:** Avoid when ray-traced displacement or high-performance ambient occlusion is required [S1].

## Background
The brick map geometric primitive is a technique for representing complex surfaces using a voxel-based structure [S1]. Shading these primitives allows for the application of standard surface shaders (like `paintedplastic` or `matte`) to these voxel representations [S1]. The method is documented in the PRMan Technical Rendering documentation, specifically in the context of brick map geometric primitives [S1].

## Sources
[S1] The Brick Map Geometric Primitive - smartcg.com, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
