# Brick Map Geometric Primitive Shading

Also called: Shaded brick map geometric primitive

## Overview
Brick Map Geometric Primitive Shading applies surface shaders to the coarse voxel-based surface representation of a brick map primitive [S1]. It solves the problem of rendering complex, implicit-like surfaces defined by brick maps with standard surface materials (e.g., `paintedplastic`, `matte`) or procedural patterns [S1]. Unlike standard polygonal shading, this method operates on a discrete voxel grid approximation, which introduces specific artifacts like "surface acne" due to self-intersection and opacity accumulation issues due to data redundancy across voxels [S1]. It differs from [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md) and [Light Evaluation for SDF Faces](3751-light-evaluation-for-sdf-faces.md) by relying on a pre-baked or procedural voxel structure rather than continuous distance fields or explicit mesh topology, requiring specific bias adjustments for ray tracing [S1].

## How it works
The method involves defining a surface shader and applying it to a `brickmap` geometry primitive [S1]. The shading process relies on the geometric parameters (position $P$, normal $N$) and potentially baked parameters (texture coordinates $s,t$ or $u,v$, point references $Pref$) stored within the brick map data structure [S1].

### Inputs and Outputs
*   **Input:** Brick map file (`.bkm`), surface shader code, transformation matrices (Model to World) [S1].
*   **Output:** Final color $C_i$ and opacity $O_i$ for each visible surface point [S1].

### Data Structures
The brick map primitive stores voxel data [S1]. Key baked attributes include:
*   $P$: Surface position [S1].
*   $N$: Surface normal [S1].
*   $C_s$: Shading color [S1].
*   $O_s$: Shading opacity [S1].
*   Optional: Texture coordinates $(s,t)$ or $(u,v)$, and point references $Pref$ [S1].

### Steps
1.  **Shader Definition:** Define a surface shader (e.g., `paintedplastic`, `matte`, or custom procedural) [S1]. The shader must handle the coordinate space of the brick map [S1]. If texture coordinates are required, they must be baked into the brick map during creation [S1].
2.  **Geometry Application:** In the rendering description (e.g., RIB file), associate the surface shader with the `brickmap` geometry using `AttributeBegin`, `Surface`, and `Geometry` statements [S1].
3.  **Ray Tracing Setup:** Enable ray tracing visibility [S1]. Set the `trace` attribute `bias` to a high value (e.g., 0.1) to prevent false self-intersections ("surface acne") caused by the coarse voxel approximation [S1].
4.  **Shading Computation:** Evaluate the shader at the intersection point [S1]. If using procedural patterns (e.g., checkerboard), compute values based on position components ($x, y$) [S1]. For ambient occlusion, use functions like `occlusion()` [S1]. Note that information is not shared between shading points, and `maxvariation` is ignored, leading to performance costs [S1].
5.  **Output Assembly:** Combine computed color and opacity [S1]. If using transparency, alpha-composite the results [S1].

### Pseudocode
The following Python-like pseudocode illustrates a procedural checkerboard shader applied to a brick map, as described in the source [S1]. It assumes access to position $P$ and standard math functions [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def color(r, g, b):
    """Helper to return an RGB tuple."""
    return (r, g, b)

def surface_checkerxy(P, frequency=1.0):
    """
    Procedural checkerboard shader for Brick Map Geometric Primitive.
    P: Point object with x and y components.
    frequency: Scaling factor for the pattern.
    Returns: Ci (color tuple), Oi (opacity float).
    """
    x = frequency * P.x
    y = frequency * P.y
    
    # Compute fractional part to create periodic pattern
    x_frac = x - math.floor(x)
    y_frac = y - math.floor(y)
    
    # Determine checkerboard cell indices (0 or 1)
    cx = 1 if x_frac > 0.5 else 0
    cy = 1 if y_frac > 0.5 else 0
    
    # Assign color based on cell parity
    if cx == cy:
        Ci = color(1, 1, 1)  # White
    else:
        Ci = color(1, 0, 0)  # Red
        
    Oi = 1.0  # Opaque
    return Ci, Oi

def surface_checkerxyopacity(P, Cs, frequency=1.0):
    """
    Checkerboard shader with transparency.
    Cs: Base shading color from baked data or Color attribute.
    """
    x = frequency * P.x
    y = frequency * P.y
    
    x_frac = x - math.floor(x)
    y_frac = y - math.floor(y)
    
    cx = 1 if x_frac > 0.5 else 0
    cy = 1 if y_frac > 0.5 else 0
    
    if cx == cy:
        Ci = color(0, 0, 0)  # Black
        Oi = 0.0             # Transparent
    else:
        Ci = Cs              # Use baked color
        Oi = 1.0             # Opaque
        
    return Ci, Oi
```

### Parameters and Edge Cases
*   **Ray Tracing Bias:** Must be set high (e.g., 0.1) to avoid "surface acne" (false self-intersections) because brick voxels are a coarse approximation of the true surface [S1]. Finding the proper value is a general problem for this primitive [S1].
*   **Baked Data:** If $(s,t)$, $(u,v)$, or $Pref$ are needed, they must be baked into the brick map data during creation [S1].
*   **Performance:** Running a constant shader on a brick map produces the same visual result as no shader but takes longer due to shader setup overhead [S1].
*   **Ambient Occlusion:** Ray-traced ambient occlusion and indirect diffuse illumination are slow because no information is shared between shading points (`maxvariation` is ignored) [S1].

## Subtopics

### Brick Map Displacement Shading
Applies displacement shaders to the brick map geometry using the `Displacement` attribute in the RIB file [S1]. It allows for geometric modification of the voxel surface [S1].
*   **Implementation:** Specify parameters like `scale` and `freq` [S1]. Use `Surface "null"` if only displacement is desired [S1].
*   **Mechanism:** The shader transforms $P$ to object space, calculates displacement magnitude (e.g., using sine of $y$), displaces $P$ along an axis, and recalculates the normal $N$ using `calculatenormal(P)` [S1].
*   **Pitfalls:** Discontinuous (non-smooth) displacements result in "torn" geometry (surface with holes) [S1]. Ray tracing of brick maps with displacement shading is not implemented; displacement is ignored for ray tracing (though it works for directly visible surfaces) [S1].

### Brick Map Opacity/Transparency Shading
Uses surface shaders to define transparency patterns on the brick map [S1].
*   **Mechanism:** Shaders like `checkerxyopacity` set $C_i$ and $O_i$ based on position [S1]. Transparent voxels ($O_i=0$) and opaque voxels ($O_i=1$) are rendered correctly [S1].
*   **Pitfalls:** Semitransparent voxels can appear too opaque [S1]. This is because each surface point can be stored in up to eight voxels (data stored two voxels deep) [S1]. When rendered, these are alpha-composited using their opacities, resulting in excessive opacity [S1].

## Operating characteristics
*   **Performance:** Ray-traced ambient occlusion and indirect diffuse illumination are computationally expensive because no information is shared between shading points (`maxvariation` is ignored) [S1].
*   **Visual Quality:** The coarse voxel approximation requires high ray tracing bias to avoid self-intersection artifacts ("surface acne") [S1].
*   **Transparency Artifacts:** Alpha compositing of redundant voxel data can lead to overly opaque semitransparent regions [S1].
*   **Displacement Limitations:** Displacement shading does not support ray tracing; it only affects directly visible surfaces [S1].

## Background
The brick map geometric primitive is a technique for representing complex surfaces using a voxel-based structure [S1]. Shading these primitives allows for the application of standard surface shaders (like `paintedplastic` or `matte`) to these voxel representations [S1]. The method is documented in the PRMan Technical Rendering documentation, specifically in the context of brick map geometric primitives [S1].

## Sources
[S1] The Brick Map Geometric Primitive - smartcg.com, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
